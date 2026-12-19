"""The live model on near ties: ask-ai, the stored answers, and what GET /rows shows.

The model is a stand-in HTTP server on 127.0.0.1 (never the DGX): it records each
request body and answers with one ``record_answer`` tool call.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import near_tie
from eltool.llm_reranker import LLMRerankError, LLMReranker

NAME = "nt"
IDS = ["C1", "C2"]
SCHEMA = {
    "type": "object",
    "properties": {
        "entity_id": {"type": "string", "enum": IDS + ["NIL"]},
        "hint": {"type": "string"},
        "confidence_level": {"type": "string"},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["entity_id", "hint", "confidence_level", "confidence", "rationale"],
    "additionalProperties": False,
}
SECRET = "BACKEND-TRACE-7f3a"     # text of the stand-in's error reply


def _user(i: int) -> str:
    return f"Mention {i} in its document. Candidates: C1, C2."


def _request(i: int) -> str:
    return json.dumps({"system": "You are an annotator (prompt V1).", "user": _user(i),
                       "ids": IDS, "schema": SCHEMA})


# ── the stand-in model server ────────────────────────────────────────────────

class StandIn:
    def __init__(self):
        self.lock = threading.Lock()
        self.bodies: list[dict] = []
        self.active = 0
        self.max_active = 0
        self.args = {"entity_id": "C2", "hint": "context", "confidence_level": "high",
                     "confidence": 0.8, "rationale": "The context fits C2."}
        self.status = 200
        self.delay = 0.0
        self.hold: threading.Event | None = None
        self.url = ""

    def rows_seen(self) -> list[int]:
        with self.lock:
            bodies = list(self.bodies)
        return [next(i for i in range(10) if b["messages"][1]["content"] == _user(i))
                for b in bodies]

    def handler(self):
        stand = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stand.lock:
                    stand.bodies.append(body)
                    stand.active += 1
                    stand.max_active = max(stand.max_active, stand.active)
                try:
                    if stand.hold is not None:
                        stand.hold.wait(5)
                    if stand.delay:
                        time.sleep(stand.delay)
                    if stand.status != 200:
                        data = json.dumps({"error": {"message": SECRET}}).encode()
                        self.send_response(stand.status)
                    else:
                        data = json.dumps({
                            "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
                            "model": body.get("model", ""),
                            "choices": [{"index": 0, "finish_reason": "tool_calls",
                                         "message": {"role": "assistant", "content": None,
                                                     "tool_calls": [{
                                                         "id": "call_1", "type": "function",
                                                         "function": {
                                                             "name": "record_answer",
                                                             "arguments": json.dumps(stand.args)},
                                                     }]}}],
                        }).encode()
                        self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                finally:
                    with stand.lock:
                        stand.active -= 1

        return H


@pytest.fixture
def stand(monkeypatch):
    s = StandIn()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), s.handler())
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                     daemon=True).start()
    s.url = f"http://127.0.0.1:{port}/v1"
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", s.url)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", f"127.0.0.1:{port}")
    yield s
    if s.hold is not None:
        s.hold.set()
    near_tie.reset()
    srv.shutdown()
    srv.server_close()


# ── the session ──────────────────────────────────────────────────────────────

def _input():
    return pd.DataFrame({"entity_text": ["metformin", "insulin", "aspirin", "heparin"],
                         "mention_uid": ["m0", "m1", "m2", "m3"],
                         "doc_id": ["D1", "D1", "D1", "D2"]})


def _sug(three=False):
    rows = [
        {"row_idx": 0, "mention_uid": "m0", "suggested_id": "C1", "suggested_name": "Metformin",
         "confidence": 0.5, "margin": 0.05, "llm_request": _request(0), "source": "r2"},
        {"row_idx": 1, "mention_uid": "m1", "suggested_id": "C3", "suggested_name": "Insulin",
         "confidence": 0.9, "margin": 0.01 if three else 0.4,
         "llm_request": _request(1) if three else "", "source": "r2"},
        {"row_idx": 2, "mention_uid": "m2", "suggested_id": "C1", "suggested_name": "Aspirin",
         "confidence": 0.4, "margin": 0.02, "llm_request": _request(2), "source": "r2"},
        {"row_idx": 3, "mention_uid": "m3", "suggested_id": "C1", "suggested_name": "Heparin",
         "confidence": 0.3, "margin": 0.05, "llm_request": _request(3), "source": "r2"},
    ]
    return pd.DataFrame(rows)


def _setup(tmp_path, monkeypatch, stand, three=False, **extra):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    sdir = tmp_path / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    _input().to_csv(inp, index=False)
    _sug(three).to_csv(sdir / "suggestions.csv", index=False)
    cfg = {"session_name": NAME, "annotator": "lakshan", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "doc_id_col": "doc_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}],
           "suggestions_file": "suggestions.csv", "near_tie_llm": True,
           "llm_provider": "openai", "llm_model": "test-model", "llm_base_url": stand.url,
           "enable_llm_rerank": False, "study_condition": "C3", **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    return TestClient(main.app), sdir


def _ask(client, idx=0):
    r = client.post(f"/api/sessions/{NAME}/documents/ask-ai", json={"idx": idx})
    assert r.status_code == 200, r.text
    return r.json()


def _row(client, idx):
    r = client.get(f"/api/sessions/{NAME}/rows/{idx}")
    assert r.status_code == 200, r.text
    return r


def _ai(client, idx):
    return _row(client, idx).json()["suggestion"]["ai"]


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while True:
        value = pred()
        if value:
            return value
        if time.monotonic() > end:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


def _settled(client, *rows):
    """Wait until none of ``rows`` is pending; return their ai payloads."""
    return _wait(lambda: (lambda ais: ais if all(a["status"] != "pending" for a in ais)
                          else None)([_ai(client, i) for i in rows]))


# ── tests ────────────────────────────────────────────────────────────────────

def test_request_body_is_round_two_shape(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    _ask(client, 0)
    assert [a["status"] for a in _settled(client, 0, 2)] == ["ready", "ready"]
    body = next(b for b in stand.bodies if b["messages"][1]["content"] == _user(0))
    assert set(body) == {"model", "messages", "max_tokens", "temperature", "tools",
                         "tool_choice", "chat_template_kwargs"}
    assert body["model"] == "test-model"
    assert body["temperature"] == 0 and body["max_tokens"] == 1024
    assert body["messages"] == [
        {"role": "system", "content": "You are an annotator (prompt V1)."},
        {"role": "user", "content": _user(0)},
    ]
    assert body["tools"] == [{"type": "function", "function": {
        "name": "record_answer", "description": "Record the answer.", "parameters": SCHEMA}}]
    assert body["tool_choice"] == {"type": "function", "function": {"name": "record_answer"}}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    # the shared, cached reranker keeps its own timeout (60 s is per request)
    import api.main as main
    mine = [r for r in main._RERANKERS.values() if r.base_url == stand.url]
    assert mine and all(r.timeout == 30.0 for r in mine)


def test_only_near_tie_rows_of_the_document_are_asked(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    assert _ask(client, 0)["asked"] == [0, 2]
    _settled(client, 0, 2)
    assert sorted(stand.rows_seen()) == [0, 2]


def test_ask_ai_returns_before_model_answers(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    stand.delay = 2.0
    t0 = time.monotonic()
    out = _ask(client, 0)
    assert time.monotonic() - t0 < 1.0
    assert out["pending"] == [0, 2]
    assert _ai(client, 0)["status"] == "pending"
    assert [a["status"] for a in _settled(client, 0, 2)] == ["ready", "ready"]


def test_at_most_two_at_a_time(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand, three=True)
    stand.hold = threading.Event()
    assert _ask(client, 0)["asked"] == [0, 1, 2]
    _wait(lambda: stand.active == 2)
    time.sleep(0.3)                        # a third request would have arrived by now
    assert stand.max_active == 2 and len(stand.bodies) == 2
    stand.hold.set()
    _settled(client, 0, 1, 2)
    assert len(stand.bodies) == 3 and stand.max_active == 2


def test_answer_stored_once(tmp_path, monkeypatch, stand):
    client, sdir = _setup(tmp_path, monkeypatch, stand)
    stand.hold = threading.Event()
    assert _ask(client, 0)["asked"] == [0, 2]
    again = _ask(client, 0)                # while the first questions are in flight
    assert again == {"asked": [], "pending": [0, 2]}
    stand.hold.set()
    _settled(client, 0, 2)
    assert _ask(client, 0) == {"asked": [], "pending": []}
    assert sorted(stand.rows_seen()) == [0, 2]
    stored = pd.read_csv(sdir / "ai_answers.csv", dtype=str, keep_default_na=False)
    assert sorted(stored["row_idx"].tolist()) == ["0", "2"]
    assert set(stored["status"]) == {"ready"} and set(stored["ai_pick"]) == {"C2"}


def test_nil_answer_final_pick_is_rankers(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    stand.args = {**stand.args, "entity_id": "NIL"}
    _ask(client, 0)
    ai = _settled(client, 0)[0]
    assert ai["status"] == "ready" and ai["pick"] == "NIL"
    assert ai["final_pick"] == "C1"          # the rankers' suggestion for row 0


def test_answer_outside_ids_is_unavailable(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    stand.args = {**stand.args, "entity_id": "C_OTHER"}
    _ask(client, 0)
    ai = _settled(client, 0)[0]
    assert ai == {"status": "unavailable", "pick": "", "rationale": "", "final_pick": ""}


def test_failure_is_unavailable_and_retried_at_most_three_times(tmp_path, monkeypatch, stand):
    client, sdir = _setup(tmp_path, monkeypatch, stand)
    stand.status = 500
    asked = []
    for _ in range(4):
        asked.append(_ask(client, 0)["asked"])
        _settled(client, 0, 2)
    assert asked == [[0, 2], [0, 2], [0, 2], []]
    assert stand.rows_seen().count(0) == 3
    r = _row(client, 0)
    assert r.json()["suggestion"]["ai"] == {"status": "unavailable", "pick": "",
                                            "rationale": "", "final_pick": ""}
    # neither the stand-in's text nor the SDK's ("Error code: 500 - ...")
    assert SECRET not in r.text and "Error code" not in r.text
    stored_text = (sdir / "ai_answers.csv").read_text()
    assert SECRET not in stored_text and "Error code" not in stored_text
    stored = pd.read_csv(sdir / "ai_answers.csv", dtype=str, keep_default_na=False)
    assert stored.set_index("row_idx").loc["0", "attempts"] == "3"


def test_refusal_before_sending_uses_no_attempt(tmp_path, monkeypatch, stand):
    from eltool import llm_reranker
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(llm_reranker, "_LLM_SLOTS", slots)
    monkeypatch.setattr(llm_reranker, "LLM_QUEUE_SECONDS", 0.05)
    client, sdir = _setup(tmp_path, monkeypatch, stand)
    assert slots.acquire(timeout=1)          # the only model slot is taken elsewhere
    try:
        assert _ask(client, 0)["asked"] == [0, 2]
        assert [a["status"] for a in _settled(client, 0, 2)] == ["none", "none"]
        assert stand.bodies == []
        assert not (sdir / "ai_answers.csv").exists()     # no attempt stored
    finally:
        slots.release()
    assert _ask(client, 0)["asked"] == [0, 2]             # asked again, now sent
    assert [a["status"] for a in _settled(client, 0, 2)] == ["ready", "ready"]
    stored = pd.read_csv(sdir / "ai_answers.csv", dtype=str, keep_default_na=False)
    assert stored["attempts"].tolist() == ["1", "1"]
    assert sorted(stand.rows_seen()) == [0, 2]


def test_refusals_before_sending_keep_their_text(monkeypatch):
    """The rank path's errors are unchanged: same text, still LLMRerankError."""
    from contextlib import contextmanager
    from eltool import limits, llm_reranker
    rr = LLMReranker(provider="openai", model="m", api_key="k",
                     base_url="http://127.0.0.1:9/v1")
    sent = []
    monkeypatch.setattr(rr, "_send_prepared", lambda *a: sent.append(a) or {})

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(llm_reranker, "_LLM_SLOTS", slots)
    monkeypatch.setattr(llm_reranker, "LLM_QUEUE_SECONDS", 0.01)
    slots.acquire()
    with pytest.raises(llm_reranker.LLMRequestNotSent) as e:
        rr.ask_prepared("s", "u", SCHEMA)
    assert isinstance(e.value, LLMRerankError) and e.value.public
    assert str(e.value) == "The model is busy with other requests — try again shortly."
    slots.release()

    @contextmanager
    def refused(policy):
        raise limits.LimitExceeded(limits.TOO_MANY_CALLS)
        yield
    monkeypatch.setattr(limits, "outbound_call", refused)
    with pytest.raises(llm_reranker.LLMRequestNotSent) as e:
        rr.ask_prepared("s", "u", SCHEMA)
    assert str(e.value) == limits.TOO_MANY_CALLS and e.value.public
    assert sent == []


@pytest.mark.parametrize("extra", [{"study_condition": "C1"}, {"near_tie_llm": False},
                                   {"llm_provider": "anthropic"}])
def test_c1_and_off_sessions_never_ask(tmp_path, monkeypatch, stand, extra):
    client, sdir = _setup(tmp_path, monkeypatch, stand, **extra)
    assert _ask(client, 0) == {"asked": [], "pending": []}
    time.sleep(0.2)
    assert stand.bodies == []
    assert not (sdir / "ai_answers.csv").exists()


def test_get_row_ai_none_for_non_near_tie(tmp_path, monkeypatch, stand):
    client, _ = _setup(tmp_path, monkeypatch, stand)
    assert _row(client, 1).json()["suggestion"]["ai"] is None
    # a near-tie row that was never asked
    assert _ai(client, 0) == {"status": "none", "pick": "", "rationale": "", "final_pick": ""}


def test_save_records_ai_pick(tmp_path, monkeypatch, stand):
    client, sdir = _setup(tmp_path, monkeypatch, stand, study_condition="C3")
    _ask(client, 0)
    ai = _settled(client, 0)[0]
    assert (ai["status"], ai["pick"], ai["final_pick"]) == ("ready", "C2", "C2")
    assert ai["rationale"] == "The context fits C2."
    r = client.post(f"/api/sessions/{NAME}/rows/0", json={
        "annotations": {"UMLS": "C2"}, "top1_id": "C5", "ai_status_shown": "ready",
        "preselected_id": "C2", "user_interacted": False})
    assert r.status_code == 200, r.text
    row = pd.read_csv(sdir / "annotated.csv", dtype=str, keep_default_na=False).iloc[0]
    assert row["_ai_status"] == "ready" and row["_ai_pick"] == "C2"
    assert row["_method"] == "auto_accept"


def test_self_service_session_never_uses_server_key(tmp_path, monkeypatch, stand,
                                                     make_user, login_as):
    from eltool import userdb
    import api.main as main
    client, _ = _setup(tmp_path, monkeypatch, stand)
    owner = make_user("owner@x.org")
    userdb.set_owner(NAME, owner.id)
    userdb.add_member(NAME, owner.id)
    login_as(client, owner)
    seen = []

    class Fake:
        model = "fake"

        def ask_prepared(self, system, user, schema, timeout=60.0):
            seen.append(("ask", timeout))
            return {"entity_id": "C1", "hint": "h", "confidence": 0.5, "rationale": "r"}

    def fake_get_reranker(*a, **k):
        seen.append(("policy", k.get("policy")))
        return Fake()

    monkeypatch.setattr(main, "_get_reranker", fake_get_reranker)
    assert _ask(client, 0)["asked"] == [0, 2]
    _settled(client, 0, 2)
    policies = [p for what, p in seen if what == "policy"]
    assert policies and all(p is not None and p.strict is True for p in policies)
    assert all(p.owner_id == owner.id for p in policies)
    assert [t for what, t in seen if what == "ask"] == [60.0, 60.0]
    assert stand.bodies == []


# ── ask_prepared on its own ──────────────────────────────────────────────────

class _Recorder:
    """Stands in for the OpenAI client: records options and the create call."""

    def __init__(self):
        self.options: list[dict] = []
        self.calls: list[dict] = []
        outer = self

        class Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                call = type("F", (), {"function": type("A", (), {
                    "arguments": json.dumps({"entity_id": "C1"})})()})()
                msg = type("M", (), {"tool_calls": [call]})()
                return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

        self.chat = type("Chat", (), {"completions": Completions()})()

    def with_options(self, **kw):
        self.options.append(kw)
        return self


def test_ask_prepared_has_its_own_timeout_and_no_retries(monkeypatch):
    rr = LLMReranker(provider="openai", model="m", api_key="k",
                     base_url="http://127.0.0.1:9/v1", timeout=30.0)
    rec = _Recorder()
    monkeypatch.setattr(rr, "_client_lazy", lambda: rec)
    assert rr.ask_prepared("s", "u", SCHEMA, timeout=12.5) == {"entity_id": "C1"}
    assert rec.options == [{"max_retries": 0, "timeout": 12.5}]
    assert rec.calls[0]["temperature"] == 0
    assert rec.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert rr.timeout == 30.0


def test_ask_prepared_needs_openai_provider():
    rr = LLMReranker(provider="anthropic", api_key="k")
    with pytest.raises(LLMRerankError) as e:
        rr.ask_prepared("s", "u", SCHEMA)
    assert e.value.public and "OpenAI-compatible" in str(e.value)


def test_final_pick():
    assert near_tie.final_pick("C1", "C2") == "C2"
    assert near_tie.final_pick("C1", "NIL") == "C1"
    assert near_tie.final_pick("C1", "") == "C1"
