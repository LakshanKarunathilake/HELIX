"""Connect a self-service call only to an address that was checked.

Checking a host name and then letting the HTTP library look it up again leaves
a gap: the second lookup can answer with a private address (DNS rebinding).
Here every new connection looks the name up once (``resolve_checked``), needs
every address in that answer to be public, and then dials those addresses
itself, in order, without another lookup. Nothing else changes: the URL, the
``Host`` header, TLS SNI and certificate and host-name verification all keep
the original host name, and certificate verification stays on (the system CA
bundle that ``requests`` and httpx use by default, i.e. certifi).

Three clients use this, for self-service (strict) sessions only:

* ``pinned_requests_session`` for the KB (``requests``/urllib3): its pools use
  connection classes whose ``_new_conn`` dials a checked address.
* ``pinned_httpx_client`` / ``PinnedHTTPTransport`` for the OpenAI-compatible
  LLM (httpx/httpcore): the transport's pool uses a network backend whose
  ``connect_tcp`` dials a checked address.
* ``neo4j_driver_pinned`` for the graph (the ``neo4j`` driver): its
  ``resolver`` option answers every connection's host with checked addresses
  that keep the original host name, which the driver uses for TLS.

Neither follows redirects, and neither reads the server's environment (proxy
settings, ``.netrc``, CA-bundle variables). Admin calls do not come here.
"""
from __future__ import annotations

import socket
import ssl
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator
from urllib.parse import urlsplit

import httpx
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from . import hosting
from .hosting import UnsafeURLError

_DEFAULT_PORTS = {"http": 80, "https": 443}

# The refusal when the libraries no longer let a connection be pinned (for
# example after an upgrade changed an internal this module relies on): the
# call is not made rather than made unpinned.
CANNOT_VERIFY = "Could not verify this connection, so it was not made."


# ── the wall-clock deadline of one self-service call ─────────────────────────
#
# Socket timeouts bound each read, not a whole call: a server that sends one
# byte just inside the timeout could hold a worker thread for ever. A strict
# call therefore runs inside ``deadline(seconds)``. Every socket ``_dial``
# opens in that call (and the TLS socket made from it) is watched: when the
# time is up a timer shuts them down, which wakes any read blocked on them,
# and the readers check ``passed()`` between chunks. A caller that sees an
# error after ``passed()`` reports the call as too slow.

# The clock deadlines count with; tests replace it to move time.
_clock = time.monotonic
_current = threading.local()


def _shutdown(sock) -> None:
    try:
        # the plain socket method: wakes a blocked read without touching the
        # TLS object another thread may be reading through
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except (OSError, ValueError, TypeError):
        pass


class CallDeadline:
    """The time left for one outbound call, and what to cut when it is over."""

    def __init__(self, seconds: float):
        self.seconds = max(0.0, float(seconds))
        self._end = _clock() + self.seconds
        self._lock = threading.Lock()
        self._socks: list = []
        self._callbacks: list[Callable[[], None]] = []
        self._expired = False
        self._finished = False
        self._timer = threading.Timer(self.seconds, self.expire)
        self._timer.daemon = True

    def remaining(self) -> float:
        return 0.0 if self._expired else max(0.0, self._end - _clock())

    def passed(self) -> bool:
        return self._expired or self._end - _clock() <= 0

    def watch(self, sock) -> None:
        """Shut ``sock`` down if the deadline passes while the call runs."""
        with self._lock:
            if self._finished:
                return
            if self._expired:
                _shutdown(sock)
                return
            self._socks.append(sock)

    def on_expire(self, fn: Callable[[], None]) -> None:
        """Call ``fn`` (best effort) if the deadline passes while the call runs."""
        with self._lock:
            if not self._finished:
                self._callbacks.append(fn)

    def expire(self) -> None:
        # under the lock, so finish() (after which the call's sockets may be
        # closed and their numbers reused) never runs alongside it
        with self._lock:
            if self._finished or self._expired:
                return
            self._expired = True
            for sock in self._socks:
                _shutdown(sock)
            for fn in self._callbacks:
                try:
                    fn()
                except Exception:   # best effort: the sockets are already cut
                    pass

    def start(self) -> None:
        self._timer.start()

    def finish(self) -> None:
        with self._lock:
            self._finished = True
            self._socks.clear()
            self._callbacks.clear()
        self._timer.cancel()


def current_deadline() -> CallDeadline | None:
    """The deadline of the call running on this thread, if any."""
    return getattr(_current, "deadline", None)


@contextmanager
def deadline(seconds: float) -> Iterator[CallDeadline]:
    """Run the block as one outbound call of at most ``seconds`` (wall clock)."""
    dl = CallDeadline(seconds)
    previous = current_deadline()
    _current.deadline = dl
    dl.start()
    try:
        yield dl
    finally:
        dl.finish()
        _current.deadline = previous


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
    ``timeout`` is one budget for all the addresses together (not one each),
    and never more than the time left in the call's ``deadline``; the socket
    is watched by that deadline.
    """
    last: OSError | None = None
    dl = current_deadline()
    end = None if timeout is None else _clock() + timeout
    for ip in resolve_checked(host, port, strict=True):
        left = None if end is None else end - _clock()
        if dl is not None:
            left = dl.remaining() if left is None else min(left, dl.remaining())
        if left is not None and left <= 0:
            last = socket.timeout(f"Connection to {host} timed out")
            break
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            for opt in socket_options or ():
                sock.setsockopt(*opt)
            if left is not None:
                sock.settimeout(left)
            if source_address:
                sock.bind(source_address)
            if dl is not None:
                dl.watch(sock)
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

    _pinned_dialled = False

    def connect(self):
        # Fail closed if urllib3 ever opens the socket some other way than
        # through _new_conn below: close it before anything is sent.
        self._pinned_dialled = False
        super().connect()
        if not self._pinned_dialled:
            self.close()
            raise UnsafeURLError(CANNOT_VERIFY)
        dl = current_deadline()
        if dl is not None and self.sock is not None:
            dl.watch(self.sock)     # the TLS socket made from the dialled one

    def _new_conn(self) -> socket.socket:
        self._pinned_dialled = True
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


_PINNED_POOLS = (_PinnedHTTPPool, _PinnedHTTPSPool)
_PINNED_CONNS = (_PinnedHTTPConnection, _PinnedHTTPSConnection)


def _require_pinned(adapter: _PinnedAdapter, origin: tuple[str, int]) -> None:
    """Refuse (``CANNOT_VERIFY``) unless urllib3 will use the pinned classes for
    this origin and its ``connect`` still opens the socket via ``_new_conn``.
    Opens no socket and makes no lookup."""
    host, port = origin
    try:
        for scheme in ("https", "http"):
            pool = adapter.poolmanager.connection_from_host(host, port, scheme)
            cls = pool.ConnectionCls
            if (not isinstance(pool, _PINNED_POOLS) or cls not in _PINNED_CONNS
                    or cls._new_conn is not _PinnedConnectionMixin._new_conn
                    or cls.connect is not _PinnedConnectionMixin.connect):
                raise UnsafeURLError(CANNOT_VERIFY)
            base = HTTPSConnection if scheme == "https" else HTTPConnection
            if "_new_conn" not in getattr(base.connect, "__code__", None).co_names:
                raise UnsafeURLError(CANNOT_VERIFY)
        adapter.poolmanager.clear()
    except UnsafeURLError:
        raise
    except Exception as e:      # an internal moved: refuse, do not go unpinned
        raise UnsafeURLError(CANNOT_VERIFY) from e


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
    try:
        _require_pinned(adapter, origin)
    except UnsafeURLError:
        s.close()
        raise
    return s


# ── httpx / httpcore ─────────────────────────────────────────────────────────

_BACKEND_CLASS = None


def _pinned_backend_class():
    """The httpcore network backend class, built on first strict use.

    httpcore and its private ``SyncStream`` are imported here, not at module
    import, so a change in them can only stop strict calls (which then fail
    closed), never admin calls or the import of the KB and LLM clients."""
    global _BACKEND_CLASS
    if _BACKEND_CLASS is not None:
        return _BACKEND_CLASS
    import httpcore
    from httpcore._backends.sync import SyncStream  # the stream SyncBackend returns

    class _WatchedStream(SyncStream):
        """A stream whose TLS socket is watched by the call's deadline too."""

        def start_tls(self, *args, **kwargs):
            stream = super().start_tls(*args, **kwargs)
            dl = current_deadline()
            if dl is not None:
                sock = getattr(stream, "_sock", None)
                if not isinstance(sock, socket.socket):
                    stream.close()      # cannot be cut off in time: refuse
                    raise UnsafeURLError(CANNOT_VERIFY)
                dl.watch(sock)
            return stream

    class _PinnedBackend(httpcore.NetworkBackend):
        """httpcore backend whose TCP connects go to a checked address.
        httpcore then starts TLS with ``server_hostname`` set to the original
        host."""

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
            return _WatchedStream(sock)

        def connect_unix_socket(self, path, timeout=None, socket_options=None):
            raise UnsafeURLError("A pinned connection does not use a Unix socket")

        def sleep(self, seconds: float) -> None:
            httpcore.SyncBackend().sleep(seconds)

    _BACKEND_CLASS = (httpcore, _PinnedBackend)
    return _BACKEND_CLASS


class PinnedHTTPTransport(httpx.HTTPTransport):
    """``httpx.HTTPTransport`` (certificate verification on, no proxy, no
    environment) whose connections go only to checked addresses.

    Raises ``UnsafeURLError(CANNOT_VERIFY)`` if the httpx/httpcore internals it
    relies on are missing or changed, so a strict call fails closed."""

    def __init__(self) -> None:
        super().__init__(verify=True, trust_env=False, retries=0)
        try:
            httpcore, backend_cls = _pinned_backend_class()
            ssl_context = self._pool._ssl_context   # the verifying context built above
            if (not isinstance(ssl_context, ssl.SSLContext)
                    or ssl_context.verify_mode != ssl.CERT_REQUIRED
                    or not ssl_context.check_hostname):
                raise UnsafeURLError(CANNOT_VERIFY)
            backend = backend_cls()
            pool = httpcore.ConnectionPool(
                ssl_context=ssl_context,
                max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0,
                http1=True, http2=False, retries=0,
                network_backend=backend,
            )
            if getattr(pool, "_network_backend", None) is not backend:
                raise UnsafeURLError(CANNOT_VERIFY)
        except UnsafeURLError:
            self._pool.close()
            raise
        except Exception as e:      # an internal moved: refuse, do not go unpinned
            self._pool.close()
            raise UnsafeURLError(CANNOT_VERIFY) from e
        self._pool.close()
        self._pool = pool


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


# ── Neo4j driver ─────────────────────────────────────────────────────────────
#
# The driver's own ``resolver`` option is the hook: before every new
# connection (to the URI's host, and to each router, reader and writer a
# routing table names) the driver calls it with the unresolved address, and
# dials what it returns. ``_checked_neo4j_resolver`` looks the host up once,
# needs every address in the answer to be public, and returns those addresses
# as ``ResolvedAddress`` objects that carry the ORIGINAL host name. The driver
# then passes them through its own ``getaddrinfo`` (an IP literal answers as
# itself, no DNS) and keeps that host name, which it uses as ``server_hostname``
# for TLS: SNI and the certificate's host-name check stay on the original name,
# and the driver's verifying context (system CAs, ``check_hostname``) is used
# as is. ``+ssc`` keeps the driver's own no-verification context.
#
# The driver internals this relies on are checked before each driver is made
# (and the driver's settings after), so a driver upgrade that changed them
# makes strict connections refuse (``CANNOT_VERIFY``), never go unpinned.

_NEO4J_PINNED_SCHEMES = {"neo4j+s", "bolt+s", "neo4j+ssc", "bolt+ssc"}
_NEO4J_VERIFIED_SCHEMES = {"neo4j+s", "bolt+s"}
# Options that would replace the resolver or the TLS settings the scheme picks.
_NEO4J_RESERVED_OPTIONS = {"resolver", "ssl_context", "trusted_certificates", "encrypted"}
# The self-test name: reserved (RFC 2606), so it never resolves if the driver
# ever looked up the name instead of the resolver's answer.
_NEO4J_PROBE = ("pin-check.invalid", 7687, "192.0.2.1")
# The driver's deadline for getting a connection, opening it included (connect,
# TLS, hello): a server that answers slowly cannot hold the caller longer.
# Reads after that are bounded by the caller's ``deadline``.
NEO4J_ACQUISITION_TIMEOUT = 30.0


def _checked_neo4j_resolver(resolved_cls):
    def resolve(address):
        host, port = address.host, address.port
        out = []
        for ip in resolve_checked(str(host or ""), int(port or 0), strict=True):
            parts = (ip, port, 0, 0) if ":" in ip else (ip, port)
            out.append(resolved_cls(parts, host_name=host))
        return out
    return resolve


def _neo4j_internals():
    """``ResolvedAddress``, after checking that the installed driver dials
    what the resolver answers and keeps the original host name for TLS.
    Opens no socket and makes no DNS query (``getaddrinfo`` of an IP literal).
    Raises ``UnsafeURLError(CANNOT_VERIFY)`` otherwise."""
    import inspect

    from neo4j._addressing import Address, ResolvedAddress
    from neo4j._sync.io import Bolt

    def code(obj, name):
        f = inspect.getattr_static(obj, name)
        return getattr(f, "__func__", f).__code__

    open_code = code(Bolt, "open")
    bolt_socket = getattr(Bolt, "open").__globals__["BoltSocket"]
    connect = getattr(bolt_socket, "connect")
    secure = code(bolt_socket, "_connect_secure")
    if ("resolver" not in open_code.co_names
            or not {"resolve_address", "_connect_secure"} <= set(code(bolt_socket, "connect").co_names)
            or not {"_host_name", "wrap_socket"} <= set(secure.co_names)):
        raise UnsafeURLError(CANNOT_VERIFY)

    # The driver's own resolution chain, with a resolver answering one address.
    name, port, ip = _NEO4J_PROBE
    asked = []

    def probe(address):
        asked.append(tuple(address))
        return [ResolvedAddress((ip, port), host_name=name)]

    util = connect.__globals__["NetworkUtil"]
    got = list(util.resolve_address(Address((name, port)), resolver=probe))
    # What the system answers for the literal itself (no DNS for a literal).
    literal = {i[4][0] for i in socket.getaddrinfo(ip, port, 0, socket.SOCK_STREAM)}
    if (asked != [(name, port)] or not got
            or any(not isinstance(a, ResolvedAddress) or a._host_name != name
                   or a[0] not in literal or a[1] != port for a in got)):
        raise UnsafeURLError(CANNOT_VERIFY)
    return ResolvedAddress


def _require_neo4j_pinned(driver, resolver, verified: bool) -> None:
    """Refuse unless the driver will call ``resolver`` for every connection and
    its TLS settings are the scheme's own (verifying ones for ``+s``)."""
    cfg = driver._pool.pool_config
    if cfg.resolver is not resolver or cfg.ssl_context is not None or not cfg.encrypted:
        raise UnsafeURLError(CANNOT_VERIFY)
    ctx = cfg.get_ssl_context()
    if not isinstance(ctx, ssl.SSLContext):
        raise UnsafeURLError(CANNOT_VERIFY)
    if verified and (ctx.verify_mode != ssl.CERT_REQUIRED or not ctx.check_hostname):
        raise UnsafeURLError(CANNOT_VERIFY)


def neo4j_driver_pinned(uri: str, auth: tuple[str, str], **kwargs):
    """A Neo4j driver whose connections go only to checked addresses.

    Each new connection looks its host up once (``resolve_checked``, strict),
    and is made only to an address in that answer, in order. For ``neo4j+s`` /
    ``bolt+s`` the certificate is verified against the original host name (the
    driver's system-CA context with ``check_hostname``); ``+ssc`` keeps the
    driver's self-signed behaviour (encrypted, not verified) but is pinned the
    same way. Only those four schemes are accepted.

    Raises ``UnsafeURLError(CANNOT_VERIFY)`` if the installed driver cannot be
    pinned this way; no connection is then made."""
    scheme = urlsplit(uri or "").scheme.lower()
    if scheme not in _NEO4J_PINNED_SCHEMES:
        raise UnsafeURLError(f"URL scheme '{scheme}' is not allowed for your session")
    if _NEO4J_RESERVED_OPTIONS & set(kwargs):
        raise UnsafeURLError(CANNOT_VERIFY)
    try:
        resolver = _checked_neo4j_resolver(_neo4j_internals())
        from neo4j import GraphDatabase
    except UnsafeURLError:
        raise
    except Exception as e:      # an internal moved: refuse, do not go unpinned
        raise UnsafeURLError(CANNOT_VERIFY) from e
    kwargs["connection_acquisition_timeout"] = min(
        float(kwargs.get("connection_acquisition_timeout") or NEO4J_ACQUISITION_TIMEOUT),
        NEO4J_ACQUISITION_TIMEOUT)
    driver = GraphDatabase.driver(uri, auth=auth, resolver=resolver, **kwargs)
    try:
        _require_neo4j_pinned(driver, resolver, scheme in _NEO4J_VERIFIED_SCHEMES)
    except Exception as e:
        driver.close()
        if isinstance(e, UnsafeURLError):
            raise
        raise UnsafeURLError(CANNOT_VERIFY) from e
    return driver
