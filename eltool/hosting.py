"""Hosted-mode switch and outbound URL guard.

Everything reads the environment on each call so tests (and operators) can
change it without re-importing.
"""
from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlsplit

from urllib3.exceptions import LocationParseError
from urllib3.util import Url, parse_url

_HTTP_SCHEMES = {"http", "https"}
_NEO4J_ALL = {"bolt", "bolt+s", "bolt+ssc", "neo4j", "neo4j+s", "neo4j+ssc"}
_NEO4J_ENCRYPTED = {"bolt+s", "bolt+ssc", "neo4j+s", "neo4j+ssc"}
_DEFAULT_PORTS = {"https": 443, "http": 80, **{s: 7687 for s in _NEO4J_ALL}}


class UnsafeURLError(ValueError):
    """An outbound URL that this deployment refuses to contact."""


def hosted_mode() -> bool:
    return os.environ.get("HELIX_HOSTED", "") == "1"


def auth_enabled() -> bool:
    return os.environ.get("HELIX_AUTH", "") == "1"


def _csv_env(name: str) -> list[str]:
    return [p.strip() for p in os.environ.get(name, "").split(",") if p.strip()]


def url_allowlist() -> set[str]:
    return {e.lower() for e in _csv_env("HELIX_URL_ALLOWLIST")}


def cors_origins() -> list[str]:
    origins = _csv_env("HELIX_CORS_ORIGINS")
    if origins:
        return origins
    return [] if hosted_mode() else ["*"]


def _reject_ambiguous(url: str) -> None:
    """Refuse characters that URL parsers read differently from one another."""
    if "\\" in url:
        raise UnsafeURLError("URL must not contain a backslash")
    if any(c.isspace() or not c.isprintable() for c in url):
        raise UnsafeURLError("URL must not contain spaces or control characters")
    if "@" in url:
        raise UnsafeURLError("URL must not contain '@' (user names in URLs are not allowed)")


def _parse(url: str, allowed_schemes: set[str]):
    """``(scheme, host, port, rebuilt URL)``, only when ``urlsplit`` and urllib3
    (which sends the request) read the same scheme, host and port."""
    _reject_ambiguous(url)
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        port = parts.port
        sent = parse_url(url)
    except (ValueError, LocationParseError) as e:
        raise UnsafeURLError(f"Invalid URL: {e}") from e
    scheme = parts.scheme.lower()
    if scheme not in allowed_schemes:
        raise UnsafeURLError(f"URL scheme '{scheme}' is not allowed")
    if not host:
        raise UnsafeURLError("URL has no host")
    sent_host = (sent.host or "").lower()
    if ((sent.scheme or "").lower() != scheme or sent.auth is not None
            or sent_host.strip("[]") != host or sent.port != port):
        raise UnsafeURLError("URL is ambiguous: it can be read as more than one address")
    rebuilt = Url(scheme=scheme, host=sent_host, port=sent.port,
                  path=sent.path, query=sent.query).url
    return scheme, host, port or _DEFAULT_PORTS[scheme], rebuilt


_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def _is_public(a: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if a.version == 6 and a.is_site_local:
        return False        # fec0::/10: deprecated, but routed inside some sites
    if a.version == 6 and a.ipv4_mapped is not None:
        a = a.ipv4_mapped
    elif a.version == 6 and a in _NAT64:
        # the well-known NAT64 prefix reaches the IPv4 address it embeds
        a = ipaddress.IPv4Address(int(a) & 0xFFFFFFFF)
    elif a.version == 6 and a.sixtofour is not None:
        # 6to4 (2002::/16) reaches the IPv4 address it embeds, whatever this
        # Python's patch level says about the prefix itself
        a = a.sixtofour
    # is_global excludes private, loopback, link-local, reserved, CGNAT
    # (100.64.0.0/10) and the other IANA special-purpose ranges.
    return a.is_global and not a.is_multicast


def resolve(host: str, port: int | None = None) -> list[str]:
    """Every address ``host`` resolves to, in order, without duplicates (one
    lookup; a literal address is returned as is)."""
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise UnsafeURLError(f"Cannot resolve host '{host}'") from e
    out: list[str] = []
    try:
        for i in infos:
            ip = str(ipaddress.ip_address(i[4][0].split("%")[0]))
            if ip not in out:
                out.append(ip)
    except ValueError as e:
        raise UnsafeURLError(f"Host '{host}' resolved to an invalid address") from e
    return out


def public_addresses(host: str, port: int | None = None) -> list[str]:
    """``resolve(host, port)``, only when every address in it is public."""
    addrs = resolve(host, port)
    if not addrs:
        raise UnsafeURLError(f"Host '{host}' did not resolve")
    for a in addrs:
        if not _is_public(ipaddress.ip_address(a)):
            raise UnsafeURLError(f"Host '{host}' resolves to a non-public address")
    return addrs


def _require_public(host: str) -> None:
    public_addresses(host)


def _check(url: str, schemes: set[str], hosted_schemes: set[str], strict: bool = False) -> str:
    scheme, host, port, rebuilt = _parse(url, schemes)
    if strict:
        # A self-service session: the operator's allow-list is for the
        # operator's own sessions, and the rules apply in local mode too.
        if scheme not in hosted_schemes:
            raise UnsafeURLError(f"URL scheme '{scheme}' is not allowed for your session; "
                                 f"use {' or '.join(sorted(hosted_schemes))}")
        _require_public(host)
        return rebuilt
    if not hosted_mode():
        return rebuilt
    if f"{host}:{port}" in url_allowlist():
        return rebuilt
    if scheme not in hosted_schemes:
        raise UnsafeURLError(f"URL scheme '{scheme}' is not allowed on a hosted server")
    _require_public(host)
    return rebuilt


def check_outbound_url(url: str, *, strict: bool = False) -> str:
    """Validate a KB or model URL (http/https). Returns the URL to send to,
    rebuilt from the parsed parts; callers must use it instead of ``url``.

    ``strict`` (self-service sessions): public https only, whether or not
    hosted mode is on, and ``HELIX_URL_ALLOWLIST`` is not consulted."""
    return _check(url, _HTTP_SCHEMES, {"https"}, strict)


def check_neo4j_uri(uri: str, *, strict: bool = False) -> str:
    """Validate a Neo4j connection URI. Returns the URI to connect to.

    ``strict``: encrypted schemes to a public address only, as above."""
    return _check(uri, _NEO4J_ALL, _NEO4J_ENCRYPTED, strict)
