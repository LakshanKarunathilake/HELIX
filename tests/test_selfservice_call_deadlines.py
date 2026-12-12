"""Final-review fixes 1-4: deadlines, the shared cap, LLM slots, callers' limits.

* A self-service KB, LLM or graph call must finish within its timeout of wall
  clock time, not just per socket read (a drip-feeding server cannot hold a
  worker thread), and ``_dial`` shares one timeout across the checked addresses.
* One cap (``HELIX_SELF_GLOBAL_PARALLEL_CALLS``) bounds the self-service calls
  in flight across all owners; admin calls never take a place under it.
* Graph replies of self-service sessions are capped in records and bytes.
* Self-service LLM calls have their own slots, apart from the admin ones.
* A non-admin's calls on an admin-made session count against their own hour.

Nothing sleeps long: the deadline clock is replaced, waits are shortened, and
the only real waits are fractions of a second.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import requests
from fastapi.testclient import TestClient

import api.main as main
from eltool import graph_client, limits, llm_reranker, pinning, userdb
from eltool.config import GraphConnection, KBConfig
from eltool.graph_client import GraphError, Neo4jGraphClient
from eltool.kb_client import KBClient, fetch_entity
from eltool.llm_reranker import LLMReranker, LLMRerankError
from eltool.outbound import ADMIN, OutboundPolicy

KB = "https://kb.example.org/query"
TOO_SLOW = "Your server took too long to reply."
TOO_LARGE = "The reply from your server was too large."
TOO_MANY = "Too many requests to your search server, graph or LLM. Try again in an hour."
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"


def _owner(uid: int) -> OutboundPolicy:
    return OutboundPolicy(strict=True, owner_id=uid)


class _Clock:
    def __init__(self):
        self.now = 5000.0

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in ("HELIX_SELF_CALLS_PER_HOUR", "HELIX_SELF_PARALLEL_CALLS",
              "HELIX_SELF_MAX_RESPONSE_KB", "HELIX_SELF_GLOBAL_PARALLEL_CALLS",
              "HELIX_SELF_LLM_PARALLEL", "HELIX_HOSTED", "HELIX_URL_ALLOWLIST",
              "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "llm-cache")
    limits.reset_for_tests()
    yield
    limits.reset_for_tests()


@pytest.fixture
def dl_clock(monkeypatch):
    """The clock deadlines count with."""
    c = _Clock()
    monkeypatch.setattr(pinning, "_clock", c, raising=False)
    return c


@pytest.fixture
def public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


# ── KB test doubles: the pinned session is the seam ─────────────────────────

class _Resp:
    status_code = 200

    def __init__(self, chunks, on_chunk=None):
        self.headers: dict = {}
        self.chunks = list(chunks)
        self.on_chunk = on_chunk
        self.read = 0
        self.closed = False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=1, decode_unicode=False):
        for c in self.chunks:
            if self.on_chunk:
                self.on_chunk()
            self.read += len(c)
            yield c

    def close(self):
        self.closed = True


class _Session:
    def __init__(self, resp):
        self.resp = resp
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False

    def request(self, verb, url, **kw):
        self.sent.append((verb, url, kw))
        return self.resp

    def close(self):
        pass


def _serve(monkeypatch, resp) -> list[_Session]:
    made: list[_Session] = []

    def factory(url):
        s = _Session(resp)
        made.append(s)
        return s
    monkeypatch.setattr(pinning, "pinned_requests_session", factory)
    return made


_BODY = json.dumps([{"id": "C1", "label": "lung", "score": 0.9}]).encode()


# ── 1a. wall-clock deadlines ────────────────────────────────────────────────

def test_a_drip_fed_kb_reply_hits_the_deadline(monkeypatch, dl_clock, public_dns):
    # one byte per "second": every read is quick, the call as a whole is not
    def tick():
        dl_clock.now += 1.0
    resp = _Resp([bytes([b]) for b in _BODY], on_chunk=tick)
    _serve(monkeypatch, resp)
    with pytest.raises(ValueError, match=TOO_SLOW):
        KBClient(KBConfig(name="UMLS", endpoint_url=KB), policy=_owner(1)).query("lung")
    assert resp.read <= 16 < len(_BODY) and resp.closed      # stopped at 15 s

    # fetch_entity: its own 10 s timeout is the budget
    resp = _Resp([bytes([b]) for b in _BODY], on_chunk=tick)
    _serve(monkeypatch, resp)
    with pytest.raises(ValueError, match=TOO_SLOW):
        fetch_entity(KBConfig(name="UMLS", endpoint_url=KB), "C1", policy=_owner(1))
    assert resp.read <= 11

    # a quick reply is fine
    _serve(monkeypatch, _Resp([_BODY]))
    assert KBClient(KBConfig(name="UMLS", endpoint_url=KB),
                    policy=_owner(1)).query("lung")[0].id == "C1"


def test_dial_shares_one_timeout_across_the_checked_addresses(monkeypatch, dl_clock):
    monkeypatch.setattr(pinning, "resolve_checked",
                        lambda h, p, strict: ["93.184.216.34", "93.184.216.35", "93.184.216.36"])
    given = []

    def slow_connect(sock, address):
        given.append(sock.gettimeout())
        dl_clock.now += sock.gettimeout()          # the connect used all it was given
        raise socket.timeout("timed out")

    monkeypatch.setattr(socket.socket, "connect", slow_connect)
    with pytest.raises(OSError):
        pinning._dial("kb.example.org", 443, 5.0)
    assert sum(given) <= 5.0 and given == [5.0]      # not 5 s for each address

    # with a call deadline, never more than the time left in it
    given.clear()
    with pinning.deadline(2.0), pytest.raises(OSError):
        pinning._dial("kb.example.org", 443, 5.0)
    assert given == [2.0]


def test_the_deadline_cuts_a_blocked_read():
    a, b = socket.socketpair()
    try:
        start = time.monotonic()
        with pinning.deadline(0.2) as dl:
            dl.watch(a)
            a.settimeout(5.0)
            got = a.recv(10)        # nothing is ever sent: only the deadline ends this
        assert got == b"" and dl.passed()
        assert time.monotonic() - start < 2.0
    finally:
        a.close()
        b.close()


class _Drip(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        try:
            for _ in range(1000):
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass

    def log_message(self, *a):
        pass


def test_a_drip_feeding_server_is_cut_off_through_the_pinned_session(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Drip)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(pinning, "resolve_checked", lambda h, p, strict: ["127.0.0.1"])
    url = f"http://kb.example.org:{server.server_address[1]}/q"
    try:
        start = time.monotonic()
        with pytest.raises(requests.RequestException):
            with pinning.pinned_requests_session(url) as s, pinning.deadline(0.4):
                # each byte comes well within the 5 s read timeout
                s.get(url, timeout=5).content
        assert time.monotonic() - start < 3.0
    finally:
        server.shutdown()
        server.server_close()


class _DripStream(httpx.SyncByteStream):
    def __init__(self, body: bytes, tick):
        self.body = body
        self.tick = tick
        self.read = 0

    def __iter__(self):
        for i in range(len(self.body)):
            self.tick()
            self.read += 1
            yield self.body[i:i + 1]


def _cands():
    return [{"id": "C1", "label": "lung"}, {"id": "C2", "label": "lungs"}]


def test_a_drip_fed_llm_reply_hits_the_deadline(monkeypatch, dl_clock):
    body = json.dumps({"choices": [{"message": {"tool_calls": []}}], "pad": "x" * 200}).encode()
    streams = []

    def handler(request):
        def tick():
            dl_clock.now += 1.0
        s = _DripStream(body, tick)
        streams.append(s)
        return httpx.Response(200, stream=s, headers={"content-type": "application/json"})

    monkeypatch.setattr(llm_reranker, "_base_transport", lambda: httpx.MockTransport(handler))
    r = LLMReranker(model="m", provider="openai", base_url="https://llm.example.org/v1",
                    api_key="k", allow_server_key=False, policy=_owner(1), use_cache=False)
    with pytest.raises(LLMRerankError, match=TOO_SLOW):
        r.rank("lung", "", _cands())
    assert streams[-1].read <= 31 < len(body)               # stopped at 30 s


class _Rec:
    def __init__(self, data):
        self._d = data

    def data(self):
        return self._d


class _Sess:
    def __init__(self, records):
        self.records = records

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        return self.records()


class _Driver:
    def __init__(self, records):
        self.records = records

    def session(self, database=None):
        return _Sess(self.records)

    def close(self):
        pass


def _graph(policy, records) -> Neo4jGraphClient:
    conn = GraphConnection(uri="neo4j+s://db.example.org:7687", password="x")
    gc = Neo4jGraphClient.from_connection(conn, policy=policy)
    gc._driver = _Driver(records)
    return gc


def test_a_drip_fed_graph_reply_hits_the_deadline(dl_clock):
    read = []

    def records():
        for i in range(100):
            dl_clock.now += 1.0
            read.append(i)
            yield _Rec({"source": f"C{i}", "target": "C0", "rel": "r"})

    with pytest.raises(GraphError, match=TOO_SLOW) as e:
        _graph(_owner(1), records)._run("MATCH (n) RETURN n")
    assert type(e.value) is GraphError                    # designed text, shown as is
    assert len(read) <= 31


def test_the_pinned_driver_has_a_deadline_for_opening_connections():
    d = pinning.neo4j_driver_pinned("neo4j+s://graph.example.org:7687", ("u", "p"),
                                    connection_timeout=10)
    try:
        assert d._default_workspace_config.connection_acquisition_timeout == 30
    finally:
        d.close()


# ── 1b. one cap on self-service calls across all owners ─────────────────────

def test_the_shared_cap_refuses_the_13th_strict_call_and_never_an_admin_call(monkeypatch):
    monkeypatch.setattr(limits, "GLOBAL_WAIT_SECONDS", 0.05)
    assert limits.selfservice.settings().global_parallel_calls == 12
    with ExitStack() as held:
        for owner in range(1, 13):                       # 12 owners, one call each
            held.enter_context(limits.outbound_call(_owner(owner)))
        start = time.monotonic()
        with pytest.raises(limits.LimitExceeded) as e:
            with limits.outbound_call(_owner(13)):
                pass
        assert str(e.value) == limits.TOO_BUSY and "busy" in str(e.value)
        assert time.monotonic() - start >= 0.04          # it waited briefly first
        with limits.outbound_call(ADMIN):                # admins are never held up
            pass
        with limits.limit_caller(99), limits.outbound_call(ADMIN):
            pass                                         # nor a member of an admin session
    with limits.outbound_call(_owner(13)):               # places come back
        pass


def test_the_shared_cap_follows_the_setting_and_is_a_429(monkeypatch):
    monkeypatch.setenv("HELIX_SELF_GLOBAL_PARALLEL_CALLS", "1")
    monkeypatch.setattr(limits, "GLOBAL_WAIT_SECONDS", 0.01)
    with limits.outbound_call(_owner(1)):
        with pytest.raises(limits.LimitExceeded, match="busy"):
            with limits.outbound_call(_owner(2)):
                pass
    resp = main._limit_as_429
    with pytest.raises(main.HTTPException) as e:
        with limits.outbound_call(_owner(1)):
            resp(lambda: limits.outbound_call(_owner(2)).__enter__())
    assert e.value.status_code == 429 and e.value.detail == limits.TOO_BUSY


def test_a_refused_call_is_not_counted(monkeypatch):
    monkeypatch.setenv("HELIX_SELF_GLOBAL_PARALLEL_CALLS", "1")
    monkeypatch.setattr(limits, "GLOBAL_WAIT_SECONDS", 0.01)
    with limits.outbound_call(_owner(1)):
        with pytest.raises(limits.LimitExceeded):
            with limits.outbound_call(_owner(2)):
                pass
    assert 2 not in limits._calls or len(limits._calls[2]) == 0


# ── 2. graph replies are capped ─────────────────────────────────────────────

def test_a_strict_graph_reply_is_cut_off_past_the_record_cap():
    read = []

    def many():
        for i in range(graph_client.MAX_STRICT_RECORDS + 1000):
            read.append(i)
            yield _Rec({"c": i})

    with pytest.raises(GraphError, match=TOO_LARGE):
        _graph(_owner(1), many)._run("MATCH (n) RETURN n")
    assert len(read) == graph_client.MAX_STRICT_RECORDS + 1
    read.clear()
    assert len(_graph(ADMIN, many)._run("MATCH (n) RETURN n")) == len(read)   # admin: whole


def test_a_strict_graph_reply_is_cut_off_past_the_byte_cap(monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_RESPONSE_KB", "1")

    def fat():
        for i in range(100):
            yield _Rec({"name": "x" * 100})

    with pytest.raises(GraphError, match=TOO_LARGE):
        _graph(_owner(1), fat)._run("MATCH (n) RETURN n")
    assert len(_graph(_owner(1), lambda: iter([_Rec({"c": 1})]))._run("x")) == 1
    assert len(_graph(ADMIN, fat)._run("MATCH (n) RETURN n")) == 100


# ── 3. self-service LLM calls have their own slots ──────────────────────────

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


def _llm(policy, allow_server_key) -> LLMReranker:
    r = LLMReranker(model="m", provider="openai", base_url="https://llm.example.org/v1",
                    api_key="k", allow_server_key=allow_server_key, policy=policy,
                    use_cache=False)
    r._client = _LLMClient()
    return r


def test_self_service_llm_calls_never_make_admin_ones_busy_and_back(monkeypatch):
    monkeypatch.setattr(llm_reranker, "LLM_QUEUE_SECONDS", 0.02)
    admin, strict = _llm(ADMIN, True), _llm(_owner(1), False)

    # every admin slot taken: a self-service call still goes through
    n = llm_reranker.MAX_CONCURRENT_CALLS
    for _ in range(n):
        assert llm_reranker._LLM_SLOTS.acquire(timeout=1)
    try:
        assert strict.rank("lung", "", _cands()).entity_id == "C1"
        with pytest.raises(LLMRerankError, match="busy"):
            admin.rank("lung", "", _cands())
    finally:
        for _ in range(n):
            llm_reranker._LLM_SLOTS.release()

    # every self-service slot taken (2 by default): admins are not held up
    sem = limits.self_llm_semaphore()
    assert limits.selfservice.settings().llm_parallel == 2
    assert sem.acquire(timeout=1) and sem.acquire(timeout=1)
    try:
        assert admin.rank("heart", "", _cands()).entity_id == "C1"
        with pytest.raises(LLMRerankError, match="busy"):
            strict.rank("heart", "", _cands())
    finally:
        sem.release()
        sem.release()
    assert strict.rank("heart", "", _cands()).entity_id == "C1"


# ── 4. non-admin callers on admin-made sessions are limited ─────────────────

class _KBResp:
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return [{"id": "C1", "label": "lung", "score": 0.9}]


@pytest.fixture
def admin_session(auth_env, monkeypatch, make_user, login_as):
    monkeypatch.setattr(limits, "_clock", _Clock())
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)
    sent = []

    def fake(url, **kw):
        sent.append(url)
        return _KBResp()

    monkeypatch.setattr("eltool.kb_client.requests.post", fake)
    monkeypatch.setattr("eltool.kb_client.requests.get", fake)
    admin = make_user("admin@x.org", "admin", "Admin")
    c = login_as(TestClient(main.app), admin)
    r = c.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    up = r.json()
    r = c.post("/api/sessions", json={
        "session_name": "demo", "annotator": "a", "tmp_path": up["tmp_path"],
        "original_filename": up["filename"], "delimiter": up["delimiter"],
        "label_column": "entity_text",
        "kbs": [{"name": "UMLS", "endpoint_url": "http://kb.lab:8765/query",
                 "enable_lexical": False}]})
    assert r.status_code == 200, r.text
    alice = make_user("alice@x.org", "annotator", "Alice")
    bob = make_user("bob@x.org", "annotator", "Bob")
    for u in (alice, bob):
        userdb.add_member("demo", u.id)
    clients = {u: login_as(TestClient(main.app), x)
               for u, x in (("admin", admin), ("alice", alice), ("bob", bob))}
    return clients, sent


def _search(client):
    r = client.post("/api/sessions/demo/candidates", json={"label": "lung", "kb_name": "UMLS",
                                                              "enable_lexical": False})
    assert r.status_code == 200, r.text
    return r.json()["retrieval_errors"]["dense"]


def test_a_member_of_an_admin_session_hits_their_own_hourly_limit(monkeypatch, admin_session):
    clients, sent = admin_session
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "2")
    assert _search(clients["alice"]) is None
    assert _search(clients["alice"]) is None
    assert _search(clients["alice"]) == TOO_MANY             # the third call is refused
    assert len(sent) == 2
    r = clients["alice"].get("/api/sessions/demo/kb/UMLS/entity/C1")
    assert r.status_code == 429 and r.json()["detail"] == TOO_MANY
    r = clients["alice"].post("/api/sessions/demo/auto-annotate")
    assert r.status_code == 429
    assert _search(clients["bob"]) is None                    # another member is not
    for _ in range(4):
        assert _search(clients["admin"]) is None              # an admin never is
    # strictness is unchanged: the admin session still uses its lab address
    assert all(u.startswith("http://kb.lab:8765/") for u in sent)
    assert 1 not in limits._calls                             # the admin was not counted
