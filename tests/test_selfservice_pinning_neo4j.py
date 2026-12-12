"""Self-service Neo4j connections go only to an address that was checked.

These tests drive the real ``neo4j`` driver code (URI parsing, the pool, the
resolver chain, ``BoltSocket.connect`` and its TLS wrap). Only the socket layer
is faked: ``socket.getaddrinfo`` answers from a script (an IP literal is
answered as itself, as the system does, and is not counted as a lookup),
``socket.socket.connect`` records where it would go, and
``ssl.SSLContext.wrap_socket`` records the server name and the verification
settings and then stops the call. No network.
"""
from __future__ import annotations

import ipaddress
import socket
import ssl

import pytest

from eltool import pinning
from eltool.config import GraphConnection
from eltool.graph_client import GraphError, Neo4jGraphClient
from eltool.hosting import UnsafeURLError
from eltool.limits import reset_for_tests
from eltool.outbound import OutboundPolicy

neo4j = pytest.importorskip("neo4j")

STRICT = OutboundPolicy(strict=True, owner_id=1)
PUBLIC = "93.184.216.34"
PUBLIC2 = "93.184.216.35"
PUBLIC6 = "2606:2800:220:1:248:1893:25c8:1946"
PRIVATE = "10.0.0.5"
HOST = "graph.example.org"
AUTH = ("neo4j", "s3cret-pw")


class _Stop(ssl.SSLError):
    """Raised by the fake TLS wrap: the test has seen what it needs."""


class Net:
    def __init__(self):
        self.answers: list[list[str]] = [[PUBLIC]]   # one list per name lookup; the last repeats
        self.lookups: list[tuple] = []               # name lookups only
        self.connects: list[tuple] = []              # (family, address)
        self.refuse: set[str] = set()
        self.tls: list[dict] = []

    def getaddrinfo(self, host, port, family=0, type=0, proto=0, flags=0):
        try:
            ans = [str(ipaddress.ip_address(str(host).strip("[]")))]   # a literal: itself
        except ValueError:
            self.lookups.append((host, port))
            ans = self.answers[min(len(self.lookups) - 1, len(self.answers) - 1)]
        out = []
        for ip in ans:
            if ":" in ip:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, port or 0, 0, 0)))
            else:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0)))
        return out


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST"):
        monkeypatch.delenv(k, raising=False)
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def net(monkeypatch):
    n = Net()
    monkeypatch.setattr(socket, "getaddrinfo", n.getaddrinfo)

    def connect(sock, address):
        n.connects.append((sock.family, address))
        if address[0] in n.refuse:
            raise ConnectionRefusedError(f"refused {address[0]}")

    def wrap_socket(ctx, sock, *a, server_hostname=None, **k):
        n.tls.append({"server_hostname": server_hostname,
                      "verify_mode": ctx.verify_mode,
                      "check_hostname": ctx.check_hostname})
        raise _Stop("stopped by the test")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap_socket)
    return n


def _addrs(n: Net) -> list[str]:
    return [a[0] for _, a in n.connects]


def _try(driver) -> None:
    """One connection attempt through the real driver; the fake TLS stops it."""
    with pytest.raises(Exception):
        driver.verify_connectivity()


def _pinned(uri: str):
    return pinning.neo4j_driver_pinned(uri, AUTH, connection_timeout=10)


def _client(uri: str = f"neo4j+s://{HOST}:7687") -> Neo4jGraphClient:
    conn = GraphConnection(uri=uri, user=AUTH[0], password=AUTH[1])
    return Neo4jGraphClient.from_connection(conn, policy=STRICT)


# ── the DNS rebinding gap ────────────────────────────────────────────────────

def test_second_private_answer_is_never_connected_to(net):
    # Straight to the driver: each new connection looks the name up once,
    # checks the answer and dials only that.
    net.answers = [[PUBLIC], [PRIVATE]]
    driver = _pinned(f"bolt+s://{HOST}:7687")
    try:
        _try(driver)
        assert _addrs(net) == [PUBLIC] and len(net.lookups) == 1
        _try(driver)                                  # the next answer is private
    finally:
        driver.close()
    assert _addrs(net) == [PUBLIC]
    assert all(h == HOST for h, _ in net.lookups)

    # Through the graph client: the URI check sees the public answer, the
    # connect's own lookup gets the private one and nothing is connected to.
    net.answers, net.lookups, net.connects, net.tls = [[PUBLIC], [PRIVATE]], [], [], []
    with pytest.raises(GraphError) as e:
        _client().ping()
    assert net.connects == []
    assert AUTH[1] not in str(e.value)


def test_tls_name_check_uses_the_original_host(net):
    for scheme in ("bolt+s", "neo4j+s"):
        net.connects, net.tls, net.lookups = [], [], []
        driver = _pinned(f"{scheme}://{HOST}:7687")
        try:
            _try(driver)
        finally:
            driver.close()
        assert _addrs(net) and set(_addrs(net)) == {PUBLIC}
        assert net.tls
        for t in net.tls:
            assert t["server_hostname"] == HOST
            assert t["verify_mode"] == ssl.CERT_REQUIRED and t["check_hostname"] is True


def test_tls_name_check_through_the_graph_client(net):
    with pytest.raises(GraphError) as e:
        _client(f"bolt+s://{HOST}:7687").ping()
    assert _addrs(net) == [PUBLIC]
    assert [t["server_hostname"] for t in net.tls] == [HOST]
    assert net.tls[0]["verify_mode"] == ssl.CERT_REQUIRED and net.tls[0]["check_hostname"]
    assert AUTH[1] not in str(e.value)


def test_plus_ssc_keeps_its_existing_behaviour(net):
    # The unpinned driver's TLS settings for +ssc (self-signed by design) ...
    plain = neo4j.GraphDatabase.driver(f"bolt+ssc://{HOST}:7687", auth=AUTH)
    try:
        ctx = plain._pool.pool_config.get_ssl_context()
        want = {"verify_mode": ctx.verify_mode, "check_hostname": ctx.check_hostname}
    finally:
        plain.close()
    assert want == {"verify_mode": ssl.CERT_NONE, "check_hostname": False}
    # ... are what the pinned driver uses, and it still dials only a checked address.
    for scheme in ("bolt+ssc", "neo4j+ssc"):
        net.connects, net.tls, net.lookups = [], [], []
        net.answers = [[PUBLIC], [PRIVATE]]
        driver = _pinned(f"{scheme}://{HOST}:7687")
        try:
            _try(driver)
            _try(driver)
        finally:
            driver.close()
        assert _addrs(net) == [PUBLIC]
        assert net.tls == [{"server_hostname": HOST, **want}]


def test_a_name_that_resolves_to_any_private_address_is_refused(net):
    net.answers = [[PUBLIC, PRIVATE]]
    driver = _pinned(f"bolt+s://{HOST}:7687")
    try:
        with pytest.raises(Exception, match="non-public"):
            driver.verify_connectivity()
    finally:
        driver.close()
    assert net.connects == [] and net.tls == []


def test_multiple_addresses_fall_back_only_within_the_checked_list(net):
    net.answers = [[PUBLIC, PUBLIC6, PUBLIC2], [PRIVATE]]
    net.refuse = {PUBLIC, PUBLIC6}
    driver = _pinned(f"bolt+s://{HOST}:7687")
    try:
        _try(driver)
    finally:
        driver.close()
    assert _addrs(net) == [PUBLIC, PUBLIC6, PUBLIC2]
    assert net.connects[1] == (socket.AF_INET6, (PUBLIC6, 7687, 0, 0))
    assert len(net.lookups) == 1
    assert [t["server_hostname"] for t in net.tls] == [HOST]


def test_a_literal_ip_uri_is_still_checked(net):
    driver = _pinned(f"bolt+s://{PUBLIC}:7687")
    try:
        _try(driver)
    finally:
        driver.close()
    assert _addrs(net) == [PUBLIC] and net.lookups == []
    assert net.tls[0]["server_hostname"] == PUBLIC

    net.connects, net.tls = [], []
    driver = _pinned(f"bolt+s://{PRIVATE}:7687")
    try:
        with pytest.raises(Exception, match="non-public"):
            driver.verify_connectivity()
    finally:
        driver.close()
    assert net.connects == []


def test_only_encrypted_schemes_are_pinned(net):
    for uri in (f"bolt://{HOST}:7687", f"neo4j://{HOST}:7687", f"https://{HOST}:7473"):
        with pytest.raises(UnsafeURLError):
            _pinned(uri)
    with pytest.raises(UnsafeURLError):
        pinning.neo4j_driver_pinned(f"bolt+s://{HOST}", AUTH, resolver=lambda a: [a])
    assert net.connects == []


# ── who uses it ──────────────────────────────────────────────────────────────

class _FakeDriver:
    def __init__(self):
        self.verified = 0

    def verify_connectivity(self):
        self.verified += 1

    def close(self):
        pass


def test_strict_graph_client_uses_the_pinned_driver(net, monkeypatch):
    calls = []

    def pinned(uri, auth, **kw):
        calls.append((uri, auth, kw))
        return _FakeDriver()

    def plain(*a, **k):
        raise AssertionError("a strict client must not use the plain driver")

    monkeypatch.setattr(pinning, "neo4j_driver_pinned", pinned)
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", plain)
    client = _client()
    d = client._driver_lazy()
    assert d.verified == 1
    assert calls == [(f"neo4j+s://{HOST}:7687", AUTH, {"connection_timeout": 10})]


def test_admin_driver_is_unchanged(net, monkeypatch):
    calls = []

    def plain(*a, **k):
        calls.append((a, k))
        return _FakeDriver()

    def pinned(*a, **k):
        raise AssertionError("an admin client must not be pinned")

    monkeypatch.setattr(pinning, "neo4j_driver_pinned", pinned)
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", plain)
    conn = GraphConnection(uri="bolt://localhost:7687", user="neo4j", password="pw")
    d = Neo4jGraphClient.from_connection(conn)._driver_lazy()
    assert d.verified == 1
    assert calls == [(("bolt://localhost:7687",), {"auth": ("neo4j", "pw"),
                                                   "connection_timeout": 10})]


def test_admin_driver_has_no_resolver(net):
    # Real driver, admin path: no resolver is set, the driver looks the name up itself.
    client = Neo4jGraphClient.from_connection(
        GraphConnection(uri=f"bolt+s://{HOST}:7687", password="pw"))
    with pytest.raises(GraphError):
        client.ping()
    assert client._driver is None
    assert _addrs(net) == [PUBLIC] and net.lookups == [(HOST, 7687)]


# ── failing closed when the driver cannot be pinned ──────────────────────────

def _driver_ignores_the_resolver(monkeypatch):
    import neo4j._sync.io as io
    bolt_socket = io.Bolt.open.__globals__["BoltSocket"]
    util = bolt_socket.connect.__globals__["NetworkUtil"]
    orig = util.resolve_address

    def ignoring(address, family=0, resolver=None):
        return orig(address, family=family)

    monkeypatch.setattr(util, "resolve_address", staticmethod(ignoring))


def test_a_driver_that_ignores_the_resolver_is_refused(net, monkeypatch):
    _driver_ignores_the_resolver(monkeypatch)
    with pytest.raises(UnsafeURLError, match="Could not verify this connection"):
        _pinned(f"bolt+s://{HOST}:7687")
    with pytest.raises(GraphError, match="Could not verify this connection") as e:
        _client().ping()
    assert AUTH[1] not in str(e.value)
    assert net.connects == [] and net.tls == []


def test_a_driver_that_drops_the_resolver_option_is_refused(net, monkeypatch):
    real = neo4j.GraphDatabase.driver

    def dropping(uri, **kw):
        kw.pop("resolver", None)
        return real(uri, **kw)

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", dropping)
    with pytest.raises(UnsafeURLError, match="Could not verify this connection"):
        _pinned(f"bolt+s://{HOST}:7687")
    with pytest.raises(GraphError, match="Could not verify this connection"):
        _client().ping()
    assert net.connects == []


def test_a_driver_that_loses_the_host_name_is_refused(net, monkeypatch):
    # A resolver output that came back without the original host name would
    # make TLS check the IP address instead: refuse.
    from neo4j._async_compat.network import _util

    real = _util._resolved_addresses_from_info

    def losing(info, host_name):
        return real(info, None)

    monkeypatch.setattr(_util, "_resolved_addresses_from_info", losing)
    with pytest.raises(UnsafeURLError, match="Could not verify this connection"):
        _pinned(f"bolt+s://{HOST}:7687")
    assert net.connects == []


def test_a_plus_s_context_without_name_check_is_refused(net, monkeypatch):
    from neo4j._sync.config import PoolConfig

    real = PoolConfig.get_ssl_context

    def lax(self):
        ctx = real(self)
        ctx.check_hostname = False
        return ctx

    monkeypatch.setattr(PoolConfig, "get_ssl_context", lax)
    with pytest.raises(UnsafeURLError, match="Could not verify this connection"):
        _pinned(f"bolt+s://{HOST}:7687")
    assert net.connects == []
