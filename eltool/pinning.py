"""Connect a self-service call only to an address that was checked.

Checking a host name and then letting the HTTP library look it up again leaves
a gap: the second lookup can answer with a private address (DNS rebinding).
Here every new connection looks the name up once (``resolve_checked``), needs
every address in that answer to be public, and then dials those addresses
itself, in order, without another lookup. Nothing else changes: the URL, the
``Host`` header, TLS SNI and certificate and host-name verification all keep
the original host name, and certificate verification stays on (the system CA
bundle that ``requests`` and httpx use by default, i.e. certifi).

Two clients use this, for self-service (strict) sessions only:

* ``pinned_requests_session`` for the KB (``requests``/urllib3): its pools use
  connection classes whose ``_new_conn`` dials a checked address.
* ``pinned_httpx_client`` / ``PinnedHTTPTransport`` for the OpenAI-compatible
  LLM (httpx/httpcore): the transport's pool uses a network backend whose
  ``connect_tcp`` dials a checked address.

Neither follows redirects, and neither reads the server's environment (proxy
settings, ``.netrc``, CA-bundle variables). Admin calls do not come here.
"""
from __future__ import annotations

import socket
from typing import Iterable
from urllib.parse import urlsplit

import httpcore
import httpx
import requests
from httpcore._backends.sync import SyncStream  # the stream SyncBackend returns
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from . import hosting
from .hosting import UnsafeURLError

_DEFAULT_PORTS = {"http": 80, "https": 443}


def resolve_checked(host: str, port: int, *, strict: bool) -> list[str]:
    """The addresses to connect to for ``host``, from one lookup.

    ``strict``: every address in the answer must be public (the rule of
    ``hosting._require_public``, including IPv4-mapped and NAT64 IPv6), or
    ``UnsafeURLError`` is raised and nothing may be connected to. Not strict:
    the answer as it is."""
    host = (host or "").strip("[]").rstrip(".").lower()
    if not host:
        raise UnsafeURLError("URL has no host")
    if strict:
        return hosting.public_addresses(host, port)
    return hosting.resolve(host, port)


def _dial(host: str, port: int, timeout: float | None,
          source_address: tuple[str, int] | None = None,
          socket_options: Iterable[tuple] | None = None) -> socket.socket:
    """A socket connected to one checked address of ``host``.

    The addresses are tried in the order of the answer; the next is tried only
    if a connect fails. No address outside the checked answer is ever tried,
    and no second lookup is made (the socket is given an address, not a name).
    """
    last: OSError | None = None
    for ip in resolve_checked(host, port, strict=True):
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            for opt in socket_options or ():
                sock.setsockopt(*opt)
            if timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect((ip, port))
            return sock
        except OSError as e:
            last = e
            sock.close()
    raise last or OSError(f"No address to connect to for '{host}'")


# ── requests / urllib3 ───────────────────────────────────────────────────────

class _PinnedConnectionMixin:
    """urllib3 connection that dials a checked address of ``self.host``.

    ``self.host`` is left as the original name, so the Host header, SNI
    (``server_hostname``) and the certificate's host-name match use it."""

    def _new_conn(self) -> socket.socket:
        timeout = self.timeout if isinstance(self.timeout, (int, float)) else None
        try:
            return _dial(self.host, self.port, timeout,
                         source_address=self.source_address,
                         socket_options=self.socket_options)
        except UnsafeURLError:
            raise
        except socket.timeout as e:
            raise ConnectTimeoutError(
                self, f"Connection to {self.host} timed out. (connect timeout={timeout})"
            ) from e
        except OSError as e:
            raise NewConnectionError(
                self, f"Failed to establish a new connection: {e}") from e


class _PinnedHTTPConnection(_PinnedConnectionMixin, HTTPConnection):
    pass


class _PinnedHTTPSConnection(_PinnedConnectionMixin, HTTPSConnection):
    pass


class _PinnedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PinnedHTTPConnection


class _PinnedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PinnedHTTPSConnection


def _origin(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").rstrip(".").lower()
    if scheme not in _DEFAULT_PORTS or not host:
        raise UnsafeURLError(f"Cannot connect to '{url}'")
    return host, parts.port or _DEFAULT_PORTS[scheme]


class _PinnedAdapter(HTTPAdapter):
    """Sends only to ``origin``, over connections to checked addresses."""

    def __init__(self, origin: tuple[str, int]):
        self._allowed = origin
        super().__init__(max_retries=0)

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _PinnedHTTPPool, "https": _PinnedHTTPSPool}

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        raise UnsafeURLError("A pinned connection does not go through a proxy")

    def send(self, request, **kwargs):
        if _origin(request.url) != self._allowed:
            raise UnsafeURLError("A pinned session only sends to the address it was made for")
        return super().send(request, **kwargs)


class _PinnedSession(requests.Session):
    def request(self, method, url, *args, **kwargs):
        kwargs["allow_redirects"] = False       # never follow a redirect
        return super().request(method, url, *args, **kwargs)


def pinned_requests_session(url: str) -> requests.Session:
    """A ``requests`` session for ``url``'s host that connects only to checked
    addresses of it, verifies its certificate against that host name, follows
    no redirect, and ignores the environment (``trust_env=False``: no proxy
    variables, no ``.netrc`` credentials, no ``REQUESTS_CA_BUNDLE``)."""
    origin = _origin(url)
    s = _PinnedSession()
    s.trust_env = False
    s.max_redirects = 0
    s.verify = True
    adapter = _PinnedAdapter(origin)
    for prefix in list(s.adapters):
        s.adapters.pop(prefix)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


# ── httpx / httpcore ─────────────────────────────────────────────────────────

class _PinnedBackend(httpcore.NetworkBackend):
    """httpcore backend whose TCP connects go to a checked address. httpcore
    then starts TLS with ``server_hostname`` set to the original host."""

    def connect_tcp(self, host, port, timeout=None, local_address=None,
                    socket_options=None):
        source = None if local_address is None else (local_address, 0)
        options = list(socket_options or []) + [
            (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
        try:
            sock = _dial(host, port, timeout, source_address=source,
                         socket_options=options)
        except UnsafeURLError:
            raise
        except socket.timeout as e:
            raise httpcore.ConnectTimeout(str(e)) from e
        except OSError as e:
            raise httpcore.ConnectError(str(e)) from e
        return SyncStream(sock)

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise UnsafeURLError("A pinned connection does not use a Unix socket")

    def sleep(self, seconds: float) -> None:
        httpcore.SyncBackend().sleep(seconds)


class PinnedHTTPTransport(httpx.HTTPTransport):
    """``httpx.HTTPTransport`` (certificate verification on, no proxy, no
    environment) whose connections go only to checked addresses."""

    def __init__(self) -> None:
        super().__init__(verify=True, trust_env=False, retries=0)
        ssl_context = self._pool._ssl_context   # the verifying context built above
        self._pool.close()
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_context,
            max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0,
            http1=True, http2=False, retries=0,
            network_backend=_PinnedBackend(),
        )


class _NoRedirectClient(httpx.Client):
    def send(self, request, **kwargs):
        kwargs["follow_redirects"] = False      # whatever the caller asks
        return super().send(request, **kwargs)


def pinned_httpx_client(base_url: str | None, timeout: float, *,
                        transport: httpx.BaseTransport | None = None,
                        event_hooks: dict | None = None) -> httpx.Client:
    """An httpx client that connects only to checked addresses (through a
    ``PinnedHTTPTransport``), follows no redirect and ignores the environment.

    ``transport``: one that wraps a ``PinnedHTTPTransport`` (for example to cap
    reply sizes); the caller is responsible for the wrapping."""
    return _NoRedirectClient(
        base_url=base_url or "", timeout=timeout, follow_redirects=False,
        trust_env=False, transport=transport or PinnedHTTPTransport(),
        event_hooks=event_hooks or {},
    )
