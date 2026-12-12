"""Self-service KB and LLM calls connect only to an address that was checked.

No network: ``socket.getaddrinfo`` is replaced by a counting resolver, the
socket connect records where it would go, and the TLS wrap records the server
name (and that verification is on) and then stops the call.
"""
from __future__ import annotations

import json
import socket
import ssl

import httpx
import pytest
import requests

from eltool import kb_client, llm_reranker, pinning
from eltool.config import GraphConnection, KBConfig
from eltool.graph_client import Neo4jGraphClient
from eltool.hosting import UnsafeURLError
from eltool.kb_client import KBClient, fetch_entity
from eltool.limits import reset_for_tests
from eltool.llm_reranker import LLMRerankError, LLMReranker, _candidate_dict
from eltool.outbound import OutboundPolicy

STRICT = OutboundPolicy(strict=True, owner_id=1)
PUBLIC = "93.184.216.34"
PUBLIC2 = "93.184.216.35"
PUBLIC6 = "2606:2800:220:1:248:1893:25c8:1946"
PRIVATE = "10.0.0.5"
KB = "https://kb.example.org/query"
LLM = "https://llm.example.org/v1"


class _Stop(ssl.SSLError):
    """Raised by the fake TLS wrap: the test has seen what it needs."""


class Net:
    """Counting resolver plus a recording socket connect and TLS wrap."""

    def __init__(self):
        self.answers: list[list[str]] = [[PUBLIC]]   # one list per lookup; the last repeats
        self.lookups: list[tuple] = []
        self.connects: list[tuple] = []              # (family, address)
        self.refuse: set[str] = set()                # addresses whose connect fails
        self.tls: list[dict] = []

    def getaddrinfo(self, host, port, family=0, type=0, proto=0, flags=0):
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
def clean(monkeypatch, tmp_path):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "OPENAI_API_KEY", "GEMINI_API_KEY",
              "ANTHROPIC_API_KEY", "HELIX_LLM_ENV_KEY_BASE_URL", "HTTPS_PROXY",
              "https_proxy", "ALL_PROXY", "all_proxy", "NETRC", "OPENAI_ORG_ID",
              "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS", "OPENAI_BASE_URL",
              "HELIX_SELF_CALLS_PER_HOUR", "HELIX_SELF_PARALLEL_CALLS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "llm-cache")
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


def _cands():
    return [_candidate_dict({"id": f"C{i}", "label": f"label {i}"}) for i in (1, 2)]


def _kb(url=KB) -> KBConfig:
    return KBConfig(name="UMLS", endpoint_url=url)


def _llm(base=LLM) -> LLMReranker:
    return LLMReranker(model="m", provider="openai", base_url=base, api_key="sk-own",
                       allow_server_key=False, policy=STRICT, use_cache=False)


def _addrs(n: Net) -> list[str]:
    return [a[0] for _, a in n.connects]


def _verified(n: Net, name: str) -> None:
    assert n.tls, "TLS was never started"
    for t in n.tls:
        assert t["server_hostname"] == name
        assert t["verify_mode"] == ssl.CERT_REQUIRED and t["check_hostname"] is True


# ── resolve_checked ──────────────────────────────────────────────────────────

def test_resolve_checked_returns_the_checked_answer_once(net):
    net.answers = [[PUBLIC, PUBLIC2]]
    assert pinning.resolve_checked("kb.example.org", 443, strict=True) == [PUBLIC, PUBLIC2]
    assert net.lookups == [("kb.example.org", 443)]


@pytest.mark.parametrize("bad", [PRIVATE, "127.0.0.1", "169.254.169.254", "100.64.0.1",
                                 "::1", "fd00::1", "::ffff:10.0.0.5", "64:ff9b::a00:5"])
def test_resolve_checked_refuses_any_private_answer(net, bad):
    net.answers = [[PUBLIC, bad]]
    with pytest.raises(UnsafeURLError, match="non-public"):
        pinning.resolve_checked("kb.example.org", 443, strict=True)


def test_resolve_checked_literal_ip_and_case(net):
    assert pinning.resolve_checked(PUBLIC, 443, strict=True) == [PUBLIC]
    with pytest.raises(UnsafeURLError):
        pinning.resolve_checked(PRIVATE, 443, strict=True)
    assert net.lookups == []                         # a literal is not looked up
    pinning.resolve_checked("KB.Example.ORG", 8443, strict=True)
    assert net.lookups == [("kb.example.org", 8443)]


def test_resolve_checked_not_strict_returns_the_answer_unchecked(net):
    net.answers = [[PRIVATE]]
    assert pinning.resolve_checked("kb.example.org", 443, strict=False) == [PRIVATE]


# ── the DNS rebinding gap ────────────────────────────────────────────────────

def test_a_second_private_answer_is_never_connected_to_kb(net):
    net.answers = [[PUBLIC], [PRIVATE]]
    with pinning.pinned_requests_session(KB) as s, pytest.raises(requests.exceptions.SSLError):
        s.get(KB, timeout=5)
    assert len(net.lookups) == 1 and _addrs(net) == [PUBLIC]
    _verified(net, "kb.example.org")

    # Through the KB client: the URL check looks up once, the pinned connect
    # looks up again and is refused, so nothing is connected to.
    net.answers, net.lookups, net.connects, net.tls = [[PUBLIC], [PRIVATE]], [], [], []
    with pytest.raises(UnsafeURLError):
        KBClient(_kb(), policy=STRICT).query("lung")
    net.answers, net.lookups = [[PUBLIC], [PRIVATE]], []
    with pytest.raises(UnsafeURLError):
        fetch_entity(_kb(), "C1", policy=STRICT)
    assert net.connects == []


def test_a_second_private_answer_is_never_connected_to_llm(net):
    net.answers = [[PUBLIC], [PRIVATE]]
    with pinning.pinned_httpx_client(LLM, 5.0) as c, pytest.raises(httpx.ConnectError):
        c.get(LLM + "/models")
    assert len(net.lookups) == 1 and _addrs(net) == [PUBLIC]
    _verified(net, "llm.example.org")

    net.lookups, net.connects, net.tls = [], [], []
    with pytest.raises(LLMRerankError):
        _llm().rank("lung", "", _cands())
    assert len(net.lookups) == 1 and _addrs(net) == [PUBLIC]
    _verified(net, "llm.example.org")


def test_connection_goes_to_the_checked_address_with_the_original_server_name(net):
    with pytest.raises(requests.exceptions.SSLError):
        KBClient(_kb(), policy=STRICT).query("lung")
    with pytest.raises(requests.exceptions.SSLError):
        fetch_entity(_kb(), "C1", policy=STRICT)
    with pytest.raises(LLMRerankError):
        _llm().rank("lung", "", _cands())
    assert net.connects == [(socket.AF_INET, (PUBLIC, 443))] * 3
    assert len(net.tls) == 3
    assert all(t["verify_mode"] == ssl.CERT_REQUIRED and t["check_hostname"] for t in net.tls)
    assert [t["server_hostname"] for t in net.tls] == \
        ["kb.example.org", "kb.example.org", "llm.example.org"]


def test_a_name_that_resolves_to_any_private_address_is_refused(net):
    net.answers = [[PUBLIC, PRIVATE]]
    with pinning.pinned_requests_session(KB) as s, pytest.raises(UnsafeURLError):
        s.get(KB, timeout=5)
    with pinning.pinned_httpx_client(LLM, 5.0) as c, pytest.raises(UnsafeURLError):
        c.get(LLM + "/models")
    with pytest.raises(UnsafeURLError):
        KBClient(_kb(), policy=STRICT).query("lung")
    with pytest.raises(LLMRerankError, match="non-public"):
        _llm().rank("lung", "", _cands())
    assert net.connects == []


def test_admin_calls_resolve_as_before(net, monkeypatch):
    def no_pinning(*a, **k):
        raise AssertionError("an admin call must not be pinned")

    monkeypatch.setattr(pinning, "pinned_requests_session", no_pinning)
    monkeypatch.setattr(pinning, "pinned_httpx_client", no_pinning)
    monkeypatch.setattr(pinning, "PinnedHTTPTransport", no_pinning)
    sent = []

    class Resp:
        status_code = 200
        headers: dict = {}

        def raise_for_status(self):
            pass

        def json(self):
            return [{"id": "C1", "label": "lung"}]

    def fake(url, **kw):
        sent.append((url, kw))
        return Resp()

    monkeypatch.setattr("eltool.kb_client.requests.post", fake)
    monkeypatch.setattr("eltool.kb_client.requests.get", fake)
    net.answers = [[PRIVATE]]       # admin, not hosted: private addresses are fine
    cfg = _kb("http://kb.lab.internal:8765/query")
    assert KBClient(cfg).query("lung")[0].id == "C1"
    assert fetch_entity(cfg, "C1") == [{"id": "C1", "label": "lung"}]
    assert "stream" not in sent[0][1] and net.lookups == []
    # the admin LLM client is the plain one: no pinned transport, env trusted
    admin = LLMReranker(model="m", provider="openai", base_url="http://x/v1", api_key="k")
    client = admin._http_client()
    assert type(client._transport) is httpx.HTTPTransport
    assert client.trust_env is True and client.follow_redirects is False


# ── the address list ─────────────────────────────────────────────────────────

def test_ipv6_answer_is_connected_to_over_ipv6(net):
    net.answers = [[PUBLIC6]]
    with pinning.pinned_requests_session(KB) as s, pytest.raises(requests.exceptions.SSLError):
        s.get(KB, timeout=5)
    with pinning.pinned_httpx_client(LLM, 5.0) as c, pytest.raises(httpx.ConnectError):
        c.get(LLM + "/models")
    assert [f for f, _ in net.connects] == [socket.AF_INET6] * 2
    assert _addrs(net) == [PUBLIC6] * 2
    assert [t["server_hostname"] for t in net.tls] == ["kb.example.org", "llm.example.org"]


def test_several_records_try_the_next_checked_address(net):
    net.answers = [[PUBLIC, PUBLIC2], [PRIVATE]]
    net.refuse = {PUBLIC}
    with pinning.pinned_requests_session(KB) as s, pytest.raises(requests.exceptions.SSLError):
        s.get(KB, timeout=5)
    assert _addrs(net) == [PUBLIC, PUBLIC2] and len(net.lookups) == 1
    _verified(net, "kb.example.org")

    net.lookups, net.connects, net.tls = [], [], []
    with pinning.pinned_httpx_client(LLM, 5.0) as c, pytest.raises(httpx.ConnectError):
        c.get(LLM + "/models")
    assert _addrs(net) == [PUBLIC, PUBLIC2] and len(net.lookups) == 1
    _verified(net, "llm.example.org")


def test_when_every_checked_address_fails_no_other_is_tried(net):
    net.answers = [[PUBLIC, PUBLIC2], [PRIVATE]]
    net.refuse = {PUBLIC, PUBLIC2}
    with pinning.pinned_requests_session(KB) as s, \
            pytest.raises(requests.exceptions.ConnectionError):
        s.get(KB, timeout=5)
    assert _addrs(net) == [PUBLIC, PUBLIC2]
    net.lookups = []
    with pinning.pinned_httpx_client(LLM, 5.0) as c, pytest.raises(httpx.ConnectError):
        c.get(LLM + "/models")
    assert _addrs(net) == [PUBLIC, PUBLIC2] * 2 and net.tls == []


def test_a_literal_ip_url_is_connected_to_without_a_lookup(net):
    url = f"https://{PUBLIC}/query"
    with pinning.pinned_requests_session(url) as s, pytest.raises(requests.exceptions.SSLError):
        s.get(url, timeout=5)
    with pinning.pinned_httpx_client(f"https://{PUBLIC}/v1", 5.0) as c, \
            pytest.raises(httpx.ConnectError):
        c.get(f"https://{PUBLIC}/v1/models")
    assert net.lookups == [] and _addrs(net) == [PUBLIC] * 2
    with pinning.pinned_requests_session(f"https://{PRIVATE}/q") as s, \
            pytest.raises(UnsafeURLError):
        s.get(f"https://{PRIVATE}/q", timeout=5)
    assert _addrs(net) == [PUBLIC] * 2


def test_a_non_default_port_is_kept(net):
    url = "https://kb.example.org:8443/query"
    with pytest.raises(requests.exceptions.SSLError):
        KBClient(_kb(url), policy=STRICT).query("lung")
    with pytest.raises(LLMRerankError):
        _llm("https://llm.example.org:8443/v1").rank("lung", "", _cands())
    assert [a for _, a in net.connects] == [(PUBLIC, 8443)] * 2
    # the pinned lookups ask for the session's port (the URL check asks for none)
    assert [p for _, p in net.lookups if p is not None] == [8443, 8443]


def test_an_uppercase_host_name_is_checked_and_verified_in_lower_case(net):
    with pinning.pinned_requests_session("https://KB.Example.ORG/query") as s, \
            pytest.raises(requests.exceptions.SSLError):
        s.get("https://KB.Example.ORG/query", timeout=5)
    with pinning.pinned_httpx_client("https://LLM.Example.ORG/v1", 5.0) as c, \
            pytest.raises(httpx.ConnectError):
        c.get("https://LLM.Example.ORG/v1/models")
    assert [h for h, _ in net.lookups] == ["kb.example.org", "llm.example.org"]
    assert [t["server_hostname"] for t in net.tls] == ["kb.example.org", "llm.example.org"]


def test_a_pinned_session_only_talks_to_its_own_host(net):
    with pinning.pinned_requests_session(KB) as s, pytest.raises(UnsafeURLError):
        s.get("https://other.example.org/query", timeout=5)
    assert net.connects == []


# ── redirects and what is sent ───────────────────────────────────────────────

def test_redirects_are_never_followed(monkeypatch):
    seen = []
    monkeypatch.setattr(requests.Session, "request",
                        lambda self, method, url, **kw: seen.append(kw) or "ok")
    s = pinning.pinned_requests_session(KB)
    s.get(KB, allow_redirects=True)
    assert seen[0]["allow_redirects"] is False and s.max_redirects == 0

    def handler(request):
        return httpx.Response(302, headers={"Location": "http://10.0.0.5/"})

    c = pinning.pinned_httpx_client(LLM, 5.0, transport=httpx.MockTransport(handler))
    r = c.send(c.build_request("GET", LLM + "/models"), follow_redirects=True)
    assert r.status_code == 302 and c.follow_redirects is False


def test_strict_kb_session_ignores_environment_credentials_and_proxies(monkeypatch, tmp_path, net):
    netrc = tmp_path / "netrc"
    netrc.write_text("machine kb.example.org login u password secret\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("HTTPS_PROXY", "http://10.9.9.9:3128")
    plain = requests.Session()
    assert "Authorization" in plain.prepare_request(requests.Request("GET", KB)).headers

    s = pinning.pinned_requests_session(KB)
    assert s.trust_env is False
    sent = s.prepare_request(requests.Request("GET", KB, headers={"X-Api-Key": "own"})).headers
    assert "Authorization" not in sent and sent["X-Api-Key"] == "own"
    assert set(k.lower() for k in sent) <= {"user-agent", "accept-encoding", "accept",
                                            "connection", "x-api-key"}
    with pytest.raises(requests.exceptions.SSLError):
        KBClient(_kb(), policy=STRICT).query("lung")
    assert _addrs(net) == [PUBLIC]                   # not the proxy


def _completion(request):
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "t", "type": "function", "function": {
                        "name": "select_entity",
                        "arguments": json.dumps({"entity_id": "C1", "confidence": 0.9,
                                                 "rationale": "r"})}}]}}]}
    return httpx.Response(200, json=body)


def test_strict_llm_client_sends_only_allowed_headers(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-server")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-server")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Server-Secret: s3cret\nCookie: c=1")
    seen = []

    def handler(request):
        seen.append(request.headers)
        return _completion(request)

    monkeypatch.setattr(llm_reranker, "_base_transport", lambda: httpx.MockTransport(handler))
    assert _llm().rank("lung", "", _cands()).entity_id == "C1"
    names = {k.lower() for k in seen[0]}
    for bad in ("openai-organization", "openai-project", "x-server-secret", "cookie"):
        assert bad not in names
    assert seen[0]["authorization"] == "Bearer sk-own"
    assert names <= {"authorization", "content-type", "accept", "user-agent", "host",
                     "content-length", "accept-encoding"} | {
        n for n in names if n.startswith("x-stainless-")}


def test_strict_llm_client_does_not_trust_the_environment():
    client = _llm()._http_client()
    assert client.trust_env is False and client.follow_redirects is False


# ── carried-over ledger items ────────────────────────────────────────────────

def test_cache_key_keeps_admin_and_self_service_answers_apart(monkeypatch):
    calls = []

    def fake_client(r):
        def create(**kw):
            calls.append(r.policy.strict)
            msg = json.loads(_completion(None).content)["choices"][0]["message"]
            from types import SimpleNamespace as NS
            call = NS(function=NS(arguments=msg["tool_calls"][0]["function"]["arguments"]))
            return NS(choices=[NS(message=NS(tool_calls=[call]))])
        from types import SimpleNamespace as NS
        r._client = NS(chat=NS(completions=NS(create=create)))
        return r

    admin = fake_client(LLMReranker(model="m", provider="openai", base_url=LLM, api_key="k"))
    own = fake_client(LLMReranker(model="m", provider="openai", base_url=LLM, api_key="k",
                                  allow_server_key=False, policy=STRICT))
    assert admin._cache_key("lung", "", _cands()) != own._cache_key("lung", "", _cands())
    assert admin.rank("lung", "", _cands()).cached is False
    assert own.rank("lung", "", _cands()).cached is False      # not the admin's answer
    assert own.rank("lung", "", _cands()).cached is True
    assert calls == [False, True]


def test_graph_client_from_connection_is_not_strict_by_default():
    conn = GraphConnection(uri="bolt://localhost:7687", password="x")
    assert Neo4jGraphClient.from_connection(conn).strict is False


# ── failing closed when a library internal changes ───────────────────────────

def _urllib3_ignores_pinned_pools(monkeypatch):
    from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
    from urllib3.poolmanager import PoolManager
    orig = PoolManager._new_pool

    def ignoring(self, scheme, host, port, request_context=None):
        self.pool_classes_by_scheme = {"http": HTTPConnectionPool,
                                       "https": HTTPSConnectionPool}
        return orig(self, scheme, host, port, request_context)

    monkeypatch.setattr(PoolManager, "_new_pool", ignoring)


def _urllib3_connects_without_new_conn(monkeypatch):
    from urllib3.connection import HTTPSConnection
    from urllib3.util import connection

    def connect(self):      # dials by name: a second, unchecked lookup
        self.sock = connection.create_connection((self.host, self.port), 5)

    monkeypatch.setattr(HTTPSConnection, "connect", connect)


def test_kb_refuses_when_urllib3_ignores_the_pinned_classes(net, monkeypatch):
    _urllib3_ignores_pinned_pools(monkeypatch)
    net.answers = [[PUBLIC], [PRIVATE]]
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        pinning.pinned_requests_session(KB)
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        KBClient(_kb(), policy=STRICT).query("lung")
    net.answers = [[PUBLIC]]            # fetch_entity checks two URLs; keep both public
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        fetch_entity(_kb(), "C1", policy=STRICT)
    assert net.connects == [] and net.tls == []


def test_kb_refuses_when_urllib3_connect_stops_using_new_conn(net, monkeypatch):
    _urllib3_connects_without_new_conn(monkeypatch)
    net.answers = [[PUBLIC], [PRIVATE]]
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        pinning.pinned_requests_session(KB)
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        KBClient(_kb(), policy=STRICT).query("lung")
    assert net.connects == [] and net.tls == []


def test_a_connection_opened_some_other_way_is_closed_before_tls(net, monkeypatch):
    # Defence in depth behind the construction check: if a socket is ever
    # opened without the pinned dial, it is closed before TLS or any byte.
    _urllib3_connects_without_new_conn(monkeypatch)
    monkeypatch.setattr(pinning, "_require_pinned", lambda *a: None)
    closed = []
    monkeypatch.setattr(socket.socket, "close", lambda sock: closed.append(sock))
    with pinning.pinned_requests_session(KB) as s, \
            pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        s.get(KB, timeout=5)
    assert net.tls == [] and closed


@pytest.fixture
def no_private_httpcore(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "httpcore._backends.sync", None)
    monkeypatch.setattr(pinning, "_BACKEND_CLASS", None)


def test_llm_refuses_when_the_httpcore_internals_are_missing(net, no_private_httpcore):
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        pinning.PinnedHTTPTransport()
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        pinning.pinned_httpx_client(LLM, 5.0)
    with pytest.raises(LLMRerankError, match=pinning.CANNOT_VERIFY):
        _llm().rank("lung", "", _cands())
    assert net.connects == [] and net.tls == []
    # admin clients do not depend on them
    admin = LLMReranker(model="m", provider="openai", base_url="http://x/v1", api_key="k")
    assert type(admin._http_client()._transport) is httpx.HTTPTransport


def test_llm_refuses_when_the_transport_pool_changed(net, monkeypatch):
    monkeypatch.setattr(pinning, "_BACKEND_CLASS", None)
    orig = httpx.HTTPTransport.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        del self._pool._ssl_context         # an internal renamed upstream

    monkeypatch.setattr(httpx.HTTPTransport, "__init__", init)
    with pytest.raises(UnsafeURLError, match=pinning.CANNOT_VERIFY):
        pinning.PinnedHTTPTransport()
    assert net.connects == []


def test_the_clients_import_without_the_private_httpcore_modules():
    import subprocess
    import sys
    from pathlib import Path
    code = ("import sys; sys.modules['httpcore._backends.sync'] = None\n"
            "import eltool.pinning, eltool.kb_client, eltool.llm_reranker\n"
            "print('imported')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert out.returncode == 0, out.stderr
    assert "imported" in out.stdout
