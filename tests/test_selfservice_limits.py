"""Per-person outbound call limits for self-service sessions (spec §5.6, plan Task 9).

A self-service session's KB, graph and LLM calls count against its owner's
hourly budget (sliding window) and parallel slots, and their replies are read
only up to a size cap. Admin calls are never counted and behave as before.
Nothing here sleeps for real: the window uses the controllable clock and the
slot wait is shortened.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import ExitStack

import httpx
import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import limits, llm_reranker
from eltool.config import GraphConnection, KBConfig
from eltool.graph_client import Neo4jGraphClient
from eltool.graph_pool import GraphClientPool
from eltool.kb_client import KBClient, fetch_entity
from eltool.llm_reranker import LLMReranker, LLMRerankError
from eltool.outbound import ADMIN, OutboundPolicy
from eltool.session import session_config_path

TOO_MANY = "Too many requests to your search server, graph or LLM. Try again in an hour."
TOO_LARGE = "The reply from your server was too large."
KB = "https://kb.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"


def _owner(uid: int) -> OutboundPolicy:
    return OutboundPolicy(strict=True, owner_id=uid)


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in ("HELIX_SELF_CALLS_PER_HOUR", "HELIX_SELF_PARALLEL_CALLS",
              "HELIX_SELF_MAX_RESPONSE_KB", "HELIX_HOSTED", "HELIX_URL_ALLOWLIST",
              "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "llm-cache")
    limits.reset_for_tests()
    yield
    limits.reset_for_tests()


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(limits, "_clock", c)
    return c


@pytest.fixture
def public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


class _Resp:
    """A requests response that can be read whole or streamed."""

    status_code = 200
    headers: dict = {}

    def __init__(self, body: bytes):
        self.body = body
        self.closed = False
        self.read_bytes = 0

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.body)

    def iter_content(self, chunk_size=1, decode_unicode=False):
        for i in range(0, len(self.body), chunk_size):
            self.read_bytes += len(self.body[i:i + chunk_size])
            yield self.body[i:i + chunk_size]

    def close(self):
        self.closed = True


_SMALL = json.dumps([{"id": "C1", "label": "lung", "score": 0.9}]).encode()


class _KB:
    """Stands in for requests.get / requests.post in eltool.kb_client."""

    def __init__(self, body: bytes = _SMALL):
        self.body = body
        self.sent = []
        self.responses = []

    def __call__(self, url, **kw):
        self.sent.append((url, kw))
        r = _Resp(self.body)
        self.responses.append(r)
        return r


@pytest.fixture
def kb(monkeypatch, public_dns, pinned_seam):
    fake = _KB()
    monkeypatch.setattr("eltool.kb_client.requests.post", fake)
    monkeypatch.setattr("eltool.kb_client.requests.get", fake)
    return fake


def _kb_cfg(url=KB) -> KBConfig:
    return KBConfig(name="UMLS", endpoint_url=url)


# ── the hourly budget ────────────────────────────────────────────────────────

def test_hour_limit_blocks_the_next_call_for_that_owner_only(monkeypatch, clock, kb):
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "3")
    for _ in range(3):
        limits.count_call(1)
    with pytest.raises(limits.LimitExceeded, match=TOO_MANY):
        limits.count_call(1)
    limits.count_call(2)                        # someone else's burst is not yours

    # through the KB client: the refused call is never sent
    for _ in range(3):
        assert KBClient(_kb_cfg(), policy=_owner(3)).query("lung")[0].id == "C1"
    n = len(kb.sent)
    with pytest.raises(limits.LimitExceeded, match=TOO_MANY):
        KBClient(_kb_cfg(), policy=_owner(3)).query("lung")
    with pytest.raises(limits.LimitExceeded, match=TOO_MANY):
        fetch_entity(_kb_cfg(), "C1", policy=_owner(3))
    assert len(kb.sent) == n
    KBClient(_kb_cfg(), policy=_owner(4)).query("lung")


def test_sliding_window_frees_calls_after_an_hour(monkeypatch, clock):
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "2")
    limits.count_call(1)
    clock.now += 1800
    limits.count_call(1)
    with pytest.raises(limits.LimitExceeded):
        limits.count_call(1)
    clock.now += 1800                           # the first call is now an hour old
    limits.count_call(1)
    with pytest.raises(limits.LimitExceeded):
        limits.count_call(1)
    clock.now += 1800                           # the second one has gone too
    limits.count_call(1)


# ── parallel slots ───────────────────────────────────────────────────────────

def test_parallel_limit_makes_extra_callers_wait_then_fail(monkeypatch):
    monkeypatch.setenv("HELIX_SELF_PARALLEL_CALLS", "2")
    monkeypatch.setattr(limits, "SLOT_WAIT_SECONDS", 0.05)
    with ExitStack() as held:
        held.enter_context(limits.call_slot(1))
        held.enter_context(limits.call_slot(1))
        start = time.monotonic()
        with pytest.raises(limits.LimitExceeded):
            with limits.call_slot(1):
                pass
        assert time.monotonic() - start >= 0.04     # it waited before giving up
        with limits.call_slot(2):                   # another person is not blocked
            pass

    # a slot is given back on an exception too
    for _ in range(3):
        with pytest.raises(ValueError):
            with limits.call_slot(1):
                raise ValueError("boom")
    with limits.call_slot(1), limits.call_slot(1):
        pass

    # a waiting caller gets the slot when one is released within the wait
    monkeypatch.setattr(limits, "SLOT_WAIT_SECONDS", 2.0)
    got = threading.Event()
    with ExitStack() as held:
        held.enter_context(limits.call_slot(1))
        first = limits.call_slot(1)
        first.__enter__()

        def waiter():
            with limits.call_slot(1):
                got.set()

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.02)
        assert not got.is_set()
        first.__exit__(None, None, None)
        t.join(1.0)
    assert got.is_set()


def test_the_default_wait_is_five_seconds():
    assert limits.SLOT_WAIT_SECONDS == 5.0


# ── admins ──────────────────────────────────────────────────────────────────

def test_admin_calls_are_not_counted(monkeypatch, clock, kb):
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "1")
    monkeypatch.setenv("HELIX_SELF_PARALLEL_CALLS", "1")
    monkeypatch.setattr(limits, "SLOT_WAIT_SECONDS", 0.01)
    for _ in range(3):
        KBClient(_kb_cfg()).query("lung")
        KBClient(_kb_cfg(), policy=ADMIN).query("lung")
        fetch_entity(_kb_cfg(), "C1")
    # admin requests are sent exactly as before: not streamed
    assert all("stream" not in kw for _, kw in kb.sent)
    assert limits._calls == {} and limits._slots == {}

    gc = _fake_graph(ADMIN)
    for _ in range(3):
        gc.ping()
    r = _fake_llm(LLMReranker(model="m", provider="openai", api_key="k",
                              base_url="https://llm.example.org/v1"))
    for i in range(3):
        r.rank(f"lung{i}", "", _cands())
    assert limits._calls == {} and limits._slots == {}


# ── reply size ───────────────────────────────────────────────────────────────

def test_oversized_reply_is_refused(monkeypatch, clock, kb):
    big = json.dumps([{"id": "C1", "label": "x" * (3 * 1024 * 1024), "score": 1}]).encode()
    kb.body = big
    with pytest.raises(ValueError, match=TOO_LARGE):
        KBClient(_kb_cfg(), policy=_owner(1)).query("lung")
    resp = kb.responses[-1]
    assert resp.closed and resp.read_bytes <= 2048 * 1024 + 64 * 1024   # stopped reading
    assert kb.sent[-1][1]["stream"] is True and kb.sent[-1][1]["allow_redirects"] is False
    assert kb.sent[-1][1]["timeout"] == 15.0
    with pytest.raises(ValueError, match=TOO_LARGE):
        fetch_entity(_kb_cfg(), "C1", policy=_owner(1))
    # the cap follows the setting, and an admin KB is read whole as before
    monkeypatch.setenv("HELIX_SELF_MAX_RESPONSE_KB", "4096")
    assert KBClient(_kb_cfg(), policy=_owner(1)).query("lung")[0].id == "C1"
    monkeypatch.delenv("HELIX_SELF_MAX_RESPONSE_KB")
    assert KBClient(_kb_cfg()).query("lung")[0].id == "C1"


def test_a_reply_announcing_too_many_bytes_is_refused_unread(clock, kb, monkeypatch):
    class Big(_Resp):
        headers = {"Content-Length": str(3 * 1024 * 1024)}

    monkeypatch.setattr("eltool.kb_client.requests.post",
                        lambda url, **kw: kb.responses.append(Big(_SMALL)) or kb.responses[-1])
    with pytest.raises(ValueError, match=TOO_LARGE):
        KBClient(_kb_cfg(), policy=_owner(1)).query("lung")
    assert kb.responses[-1].read_bytes == 0 and kb.responses[-1].closed


def test_oversized_llm_reply_is_refused(monkeypatch, clock):
    big = json.dumps({"x": "y" * (3 * 1024 * 1024)}).encode()

    def handler(request):
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, content=big, headers={"content-type": "application/json"})

    monkeypatch.setattr(llm_reranker, "_base_transport", lambda: httpx.MockTransport(handler))
    for provider, base in (("openai", "https://llm.example.org/v1"), ("anthropic", None)):
        r = LLMReranker(model="m", provider=provider, base_url=base, api_key="k",
                        allow_server_key=False, policy=_owner(1), use_cache=False)
        with pytest.raises(LLMRerankError, match=TOO_LARGE):
            r.rank("lung", "", _cands())


def test_capped_transport_passes_a_small_reply_and_decodes_gzip_within_the_cap():
    import gzip
    small = b'{"ok": true}'
    t = llm_reranker._CappedTransport(
        httpx.MockTransport(lambda req: httpx.Response(200, content=small)), 1024)
    with httpx.Client(transport=t) as c:
        assert c.get("https://llm.example.org/x").json() == {"ok": True}
    bomb = gzip.compress(b"0" * (5 * 1024 * 1024))         # small on the wire, big unpacked
    t = llm_reranker._CappedTransport(httpx.MockTransport(
        lambda req: httpx.Response(200, content=bomb, headers={"content-encoding": "gzip"})),
        1024 * 1024)
    with httpx.Client(transport=t) as c, pytest.raises(llm_reranker.ResponseTooLarge):
        c.get("https://llm.example.org/x").read()


# ── graph and LLM count too ──────────────────────────────────────────────────

class _Rec:
    def __init__(self, data):
        self._d = data

    def data(self):
        return self._d


class _Sess:
    def __init__(self, sent):
        self.sent = sent

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.sent.append(query)
        return [_Rec({"c": 7})]


class _Driver:
    def __init__(self):
        self.sent = []

    def session(self, database=None):
        return _Sess(self.sent)

    def close(self):
        pass


def _fake_graph(policy) -> Neo4jGraphClient:
    conn = GraphConnection(uri="neo4j+s://db.example.org:7687", password="x")
    gc = Neo4jGraphClient.from_connection(conn, policy=policy)
    gc._driver = _Driver()
    return gc


def _cands():
    return [{"id": "C1", "label": "lung"}, {"id": "C2", "label": "lungs"}]


class _LLMClient:
    def __init__(self):
        self.calls = 0
        outer = self

        class Completions:
            def create(self, **kw):
                outer.calls += 1
                fn = type("F", (), {"arguments": json.dumps(
                    {"entity_id": "C1", "confidence": 0.9, "rationale": "r"})})
                call = type("T", (), {"function": fn})
                msg = type("M", (), {"tool_calls": [call]})
                return type("R", (), {"choices": [type("C", (), {"message": msg})]})

        self.chat = type("Chat", (), {"completions": Completions()})()


def _fake_llm(r: LLMReranker) -> LLMReranker:
    r._client = _LLMClient()
    return r


def test_graph_and_llm_calls_are_counted(monkeypatch, clock):
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "2")
    gc = _fake_graph(_owner(1))
    assert gc.ping() == 7 and gc.ping() == 7
    with pytest.raises(limits.LimitExceeded, match=TOO_MANY):
        gc.ping()
    assert len(gc._driver.sent) == 2                # the refused query was not sent
    assert _fake_graph(_owner(2)).ping() == 7       # per owner

    r = _fake_llm(LLMReranker(model="m", provider="openai", api_key="k",
                              base_url="https://llm.example.org/v1",
                              allow_server_key=False, policy=_owner(5)))
    r.rank("lung", "", _cands())
    r.rank("lung", "", _cands())                    # a cache hit is not a call
    r.rank("heart", "", _cands())
    assert r._client.calls == 2
    with pytest.raises(LLMRerankError, match=TOO_MANY):
        r.rank("liver", "", _cands())
    assert r._client.calls == 2
    r.rank("lung", "", _cands())                    # still served from the cache


def test_graph_pool_and_reranker_cache_keep_owners_apart():
    pool = GraphClientPool()
    conn = GraphConnection(uri="neo4j+s://db.example.org:7687", password="x")
    a, b = pool.get(conn, _owner(1)), pool.get(conn, _owner(2))
    assert a is not b and a.owner_id == 1 and b.owner_id == 2
    assert pool.get(conn, _owner(1)) is a
    main._RERANKERS.clear()
    ra = main._get_reranker("m", 5, None, "k", policy=_owner(1))
    rb = main._get_reranker("m", 5, None, "k", policy=_owner(2))
    assert ra is not rb and ra.policy.owner_id == 1 and rb.policy.owner_id == 2


# ── routes ───────────────────────────────────────────────────────────────────

@pytest.fixture
def env(auth_env, monkeypatch, clock, public_dns):
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)
    return auth_env


@pytest.fixture
def owner_client(env, make_user, login_as, kb):
    user = make_user("owner@x.org", "annotator", "Owner Person")
    client = login_as(TestClient(main.app), user)
    r = client.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    assert r.status_code == 200, r.text
    up = r.json()
    body = {"session_name": "mine", "annotator": "someone", "tmp_path": up["tmp_path"],
            "original_filename": up["filename"], "delimiter": up["delimiter"],
            "label_column": "entity_text",
            "kbs": [{"name": "UMLS", "endpoint_url": KB, "enable_lexical": False}]}
    r = client.post("/api/sessions", json=body)
    assert r.status_code == 200, r.text
    name = r.json()["session_name"]
    path = session_config_path(name)
    cfg = json.loads(path.read_text())
    cfg.update(enable_graph=True, doc_id_col="document_id",
               graph={"uri": "neo4j+s://db.example.org:7687", "password": "x"})
    path.write_text(json.dumps(cfg))
    return client, name


def test_auto_annotate_returns_429_when_the_limit_is_hit(monkeypatch, owner_client, kb):
    client, name = owner_client
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "1")
    r = client.post(f"/api/sessions/{name}/auto-annotate")
    assert r.status_code == 429 and r.json()["detail"] == TOO_MANY
    assert len(kb.sent) == 1


@pytest.mark.parametrize("path,body", [
    ("graph/optimize", {"idx": 0, "kb_name": "UMLS"}),
    ("graph/optimize-all", None),
])
def test_graph_optimise_returns_429_when_the_limit_is_hit(monkeypatch, owner_client, path, body):
    client, name = owner_client
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "1")
    r = client.post(f"/api/sessions/{name}/{path}", json=body)
    assert r.status_code == 429 and r.json()["detail"] == TOO_MANY


def test_read_routes_report_the_limit_in_their_error_fields(monkeypatch, owner_client, kb):
    client, name = owner_client
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "0")
    r = client.post(f"/api/sessions/{name}/candidates", json={"label": "lung", "kb_name": "UMLS"})
    assert r.status_code == 200 and r.json()["retrieval_errors"]["dense"] == TOO_MANY
    for route, body in (("graph/candidates", {"ids": ["C1"]}),
                        ("graph/document", {"cuis": ["C1"]})):
        r = client.post(f"/api/sessions/{name}/{route}", json=body)
        assert r.status_code == 200 and r.json()["error"] == TOO_MANY, route
    r = client.get(f"/api/sessions/{name}/kb/UMLS/entity/C1")
    assert r.status_code == 429 and r.json()["detail"] == TOO_MANY
    assert kb.sent == []
