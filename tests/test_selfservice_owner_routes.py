"""Owner routes for self-service sessions (spec §5.7-§5.8, plan Task 8).

The owner of a self-service session edits it (through the field allow-list and
the strict outbound rules), uploads its context, tests connections (strict,
rate-limited) and deletes it when every logged decision in it is their own.
Admins keep today's behaviour. The routes key on the owner row, never on
HELIX_OPEN_SIGNUP.
"""
from __future__ import annotations

import io
import json
import socket
import zipfile

import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import auth, decisions, invites, limits, selfservice, userdb
from eltool.config import SessionConfig
from eltool.session import session_config_path, session_dir

KB = "https://kb.example.org/query"
OTHER_KB = "https://other.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"
ASK_ADMIN = "Ask an admin to delete this session"
TOO_MANY = "Too many connection tests. Try again later."


def _public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(limits, "_clock", c)
    return c


@pytest.fixture
def env(auth_env, monkeypatch, clock):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_MAX_SESSIONS",
              "HELIX_SELF_TESTS_PER_HOUR", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)
    _public_dns(monkeypatch)
    limits.reset_for_tests()
    yield auth_env
    limits.reset_for_tests()


@pytest.fixture
def owner(env, make_user):
    return make_user("owner@x.org", "annotator", "Owner Person")


@pytest.fixture
def bob(env, make_user):
    return make_user("bob@x.org", "annotator", "Bob")


@pytest.fixture
def admin(env, make_user):
    return make_user("admin@x.org", "admin", "The Admin")


def _client(login_as, user):
    return login_as(TestClient(main.app), user)


def _upload(client) -> dict:
    r = client.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def _body(up: dict, name="mine", **kw) -> dict:
    body = {"session_name": name, "annotator": "someone", "tmp_path": up["tmp_path"],
            "original_filename": up["filename"], "delimiter": up["delimiter"],
            "label_column": "entity_text", "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    body.update(kw)
    return body


def _create(client, name="mine", **kw) -> str:
    r = client.post("/api/sessions", json=_body(_upload(client), name, **kw))
    assert r.status_code == 200, r.text
    return r.json()["session_name"]


def _stored(name: str) -> dict:
    return json.loads(session_config_path(name).read_text())


def _edit(**kw) -> dict:
    body = {"delimiter": ",", "label_column": "entity_text",
            "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    body.update(kw)
    return body


def _zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("d1.txt", "Some text about the lung.")
    return buf.getvalue()


def _log(name: str, user_id: int, row: int = 0) -> None:
    with decisions.transaction() as tx:
        tx.add(name, row, user_id, "human", "save", {"UMLS": "C1"}, {})


class _KBResp:
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return [{"id": "C1", "label": "lung", "score": 0.9}]

    def iter_content(self, chunk_size=1, decode_unicode=False):
        yield json.dumps(self.json()).encode()

    def close(self):
        pass


@pytest.fixture
def kb_calls(monkeypatch, pinned_seam):
    calls: list[dict] = []

    def fake(url, **k):
        calls.append({"url": url, **k})
        return _KBResp()

    monkeypatch.setattr("eltool.kb_client.requests.post", fake)
    monkeypatch.setattr("eltool.kb_client.requests.get", fake)
    return calls


@pytest.fixture
def neo4j_calls(monkeypatch):
    calls: list = []

    def record(*a, **k):
        calls.append(a)
        raise RuntimeError("no Neo4j in tests")

    monkeypatch.setattr("neo4j.GraphDatabase.driver", record)
    return calls


# ── edit ─────────────────────────────────────────────────────────────────────

def test_owner_can_edit_and_other_user_gets_404(owner, bob, admin, login_as):
    c = _client(login_as, owner)
    name = _create(c)
    r = c.put(f"/api/sessions/{name}", json=_edit(auto_select_secs=7, entity_type_col=None))
    assert r.status_code == 200, r.text
    assert _stored(name)["auto_select_secs"] == 7

    other = _client(login_as, bob)
    userdb.add_member(name, bob.id)     # even a member of it is not its owner
    for method, path, kw in [
        ("put", f"/api/sessions/{name}", {"json": _edit(auto_select_secs=1)}),
        ("put", "/api/sessions/u999-nothing", {"json": _edit()}),
        ("delete", f"/api/sessions/{name}", {}),
        ("delete", "/api/sessions/u999-nothing", {}),
        ("post", f"/api/sessions/{name}/context",
         {"files": {"file": ("c.zip", _zip(), "application/zip")}}),
    ]:
        r = getattr(other, method)(path, **kw)
        assert r.status_code == 404 and r.json()["detail"] == "Session not found", path
    assert _stored(name)["auto_select_secs"] == 7
    assert session_dir(name).exists()

    # an admin edits it with today's behaviour
    r = _client(login_as, admin).put(f"/api/sessions/{name}",
                                     json={**_stored(name), "auto_select_secs": 3})
    assert r.status_code == 200, r.text
    assert _stored(name)["auto_select_secs"] == 3


def test_owner_edit_ignores_forbidden_fields(owner, login_as, env):
    c = _client(login_as, owner)
    name = _create(c)
    before = _stored(name)
    r = c.put(f"/api/sessions/{name}", json=_edit(
        session_name="someone-else", input_path="/etc/passwd", annotator="Mallory",
        study_condition="ABC", review_mode=True, collect_feedback=True,
        debug_show_gold=True, llm_cache_only=True, review_spotcheck_rate=0.9,
        context_folder=str(env), auto_select_secs=9,
        kbs=[{"name": "UMLS", "endpoint_url": KB, "unknown": 1}]))
    assert r.status_code == 200, r.text
    after = _stored(name)
    assert after["auto_select_secs"] == 9
    assert after["session_name"] == name
    assert after["input_path"] == before["input_path"]
    assert after["annotator"] == "Owner Person"
    assert after["study_condition"] == ""
    assert after["review_mode"] is False
    assert after["collect_feedback"] is False
    assert after["debug_show_gold"] is False
    assert after["llm_cache_only"] is False
    assert after["review_spotcheck_rate"] == before["review_spotcheck_rate"]
    assert after["context_folder"] == str(session_dir(name) / "context")


def test_owner_edit_applies_the_strict_rules(owner, login_as, monkeypatch):
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765")
    c = _client(login_as, owner)
    name = _create(c)
    r = c.put(f"/api/sessions/{name}",
              json=_edit(kbs=[{"name": "UMLS", "endpoint_url": "http://kb:8765/query"}]))
    assert r.status_code == 400 and "not allowed" in r.json()["detail"]
    r = c.put(f"/api/sessions/{name}", json=_edit(graph={"uri": "bolt://localhost:7687"},
                                                  enable_graph=True))
    assert r.status_code == 400 and "graph.uri" in r.json()["detail"]
    r = c.put(f"/api/sessions/{name}", json=_edit(enable_llm_rerank=True))
    assert r.status_code == 400
    assert r.json()["detail"] == "Add your API key to turn on re-ranking"
    r = c.put(f"/api/sessions/{name}", json=_edit(kbs=[]))
    assert r.status_code == 400 and r.json()["detail"] == "Add your own search server"
    assert _stored(name)["kbs"][0]["endpoint_url"] == KB


def test_openai_provider_without_base_url_saves_when_rerank_is_off(owner, login_as):
    c = _client(login_as, owner)
    name = _create(c)
    r = c.put(f"/api/sessions/{name}", json=_edit(llm_provider="openai"))
    assert r.status_code == 200, r.text
    r = c.put(f"/api/sessions/{name}", json=_edit(llm_provider="openai", llm_api_key="k",
                                                  enable_llm_rerank=True))
    assert r.status_code == 400 and "Base URL" in r.json()["detail"]


def test_stored_secret_is_not_sent_to_a_changed_address(owner, login_as):
    c = _client(login_as, owner)
    headers = json.dumps({"Authorization": "Bearer kb-secret"})
    name = _create(c, llm_api_key="sk-mine",
                   kbs=[{"name": "UMLS", "endpoint_url": KB, "headers": headers}])
    assert _stored(name)["llm_api_key"] == "sk-mine"

    # blank secrets with unchanged addresses keep the stored values
    r = c.put(f"/api/sessions/{name}", json=_edit(
        llm_api_key="", kbs=[{"name": "UMLS", "endpoint_url": KB, "headers": ""}]))
    assert r.status_code == 200, r.text
    assert _stored(name)["llm_api_key"] == "sk-mine"
    assert _stored(name)["kbs"][0]["headers"] == headers
    # leaving the key out entirely while the LLM is unchanged keeps it too
    assert c.put(f"/api/sessions/{name}", json=_edit(
        kbs=[{"name": "UMLS", "endpoint_url": KB}])).status_code == 200
    assert _stored(name)["llm_api_key"] == "sk-mine"
    assert _stored(name)["kbs"][0]["headers"] == headers

    # a changed address drops the stored secret, sent blank or left out
    r = c.put(f"/api/sessions/{name}", json=_edit(
        llm_base_url="https://llm.example.org/v1",
        kbs=[{"name": "UMLS", "endpoint_url": OTHER_KB}]))
    assert r.status_code == 200, r.text
    after = _stored(name)
    assert not after["llm_api_key"]
    assert after["kbs"][0]["headers"] == "{}"


# ── delete ───────────────────────────────────────────────────────────────────

def test_owner_deletes_a_session_with_only_their_own_decisions(owner, bob, login_as):
    c = _client(login_as, owner)
    name = _create(c)
    keep = _create(c, "keep")
    _log(name, owner.id, 0)
    _log(name, owner.id, 1)
    decisions.add_adjudication(name, 0, owner.id, {"UMLS": "C1"})
    _log(keep, owner.id)
    decisions.add_adjudication(keep, 0, owner.id, {"UMLS": "C1"})
    invites.create_invite("new@x.org", "annotator", [name, keep], None)
    assert userdb.count_owned(owner.id) == 2

    r = c.delete(f"/api/sessions/{name}")
    assert r.status_code == 200, r.text
    assert not session_dir(name).exists()
    assert userdb.members(name) == []
    assert userdb.owner_of(name) is None
    assert not decisions.has_decisions(name)
    assert not decisions.has_adjudications(name)
    assert userdb.count_owned(owner.id) == 1
    assert name not in c.get("/api/sessions").json()["sessions"]
    # the other session is untouched
    assert decisions.has_decisions(keep) and decisions.has_adjudications(keep)
    assert userdb.owner_of(keep) == owner.id and session_dir(keep).exists()
    names = [n for i in invites.list_invites() for n in i.session_names]
    assert name not in names and keep in names


def test_owner_deletes_a_session_with_no_decisions(owner, login_as):
    c = _client(login_as, owner)
    name = _create(c)
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    assert not session_dir(name).exists() and userdb.count_owned(owner.id) == 0


@pytest.mark.parametrize("kind", ["decision", "adjudication"])
def test_delete_is_refused_when_another_user_logged_work(owner, bob, login_as, kind):
    c = _client(login_as, owner)
    name = _create(c)
    _log(name, owner.id)
    userdb.add_member(name, bob.id)
    if kind == "decision":
        _log(name, bob.id, 1)
    else:
        decisions.add_adjudication(name, 0, bob.id, {"UMLS": "C2"})

    r = c.delete(f"/api/sessions/{name}")
    assert r.status_code == 409 and r.json()["detail"] == ASK_ADMIN
    assert session_dir(name).exists()
    assert userdb.owner_of(name) == owner.id
    assert userdb.is_member(name, owner.id) and userdb.is_member(name, bob.id)
    assert decisions.has_decisions(name)
    assert userdb.count_owned(owner.id) == 1


def test_admin_made_session_with_decisions_still_cannot_be_deleted(owner, admin, login_as):
    a = _client(login_as, admin)
    lab = _create(a, "lab")
    assert userdb.owner_of(lab) is None
    _log(lab, admin.id)
    r = a.delete(f"/api/sessions/{lab}")
    assert r.status_code == 409
    assert r.json()["detail"] == "This session has logged decisions and cannot be deleted"
    assert session_dir(lab).exists()

    # a member of an admin session is not its owner
    userdb.add_member(lab, owner.id)
    assert _client(login_as, owner).delete(f"/api/sessions/{lab}").status_code == 404

    # an admin deleting a self-service session keeps the refusal too
    mine = _create(_client(login_as, owner))
    _log(mine, owner.id)
    r = a.delete(f"/api/sessions/{mine}")
    assert r.status_code == 409
    assert r.json()["detail"] == "This session has logged decisions and cannot be deleted"
    assert session_dir(mine).exists() and userdb.owner_of(mine) == owner.id


def test_flag_off_owner_routes_still_work(owner, login_as, monkeypatch, kb_calls):
    c = _client(login_as, owner)
    name = _create(c)
    monkeypatch.delenv("HELIX_OPEN_SIGNUP")
    assert not selfservice.settings().open_signup
    assert c.put(f"/api/sessions/{name}", json=_edit(auto_select_secs=4)).status_code == 200
    r = c.post(f"/api/sessions/{name}/context",
               files={"file": ("c.zip", _zip(), "application/zip")})
    assert r.status_code == 200 and r.json()["files"] == 1
    r = c.post("/api/kb/test", json={"kb_config": {"name": "UMLS", "endpoint_url": KB},
                                     "session_name": name})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    assert userdb.count_owned(owner.id) == 0


def test_flag_off_non_owner_cannot_test(bob, login_as, monkeypatch, kb_calls):
    monkeypatch.delenv("HELIX_OPEN_SIGNUP")
    r = _client(login_as, bob).post(
        "/api/kb/test", json={"kb_config": {"name": "UMLS", "endpoint_url": KB}})
    assert r.status_code == 403 and r.json()["detail"] == "Administrators only"
    r = _client(login_as, bob).post("/api/graph/test",
                                    json={"graph": {"uri": "neo4j+s://g.example.org"}})
    assert r.status_code == 403
    assert kb_calls == []


def test_deactivated_owner_cannot_use_routes_but_admin_can_delete(owner, admin, login_as):
    c = _client(login_as, owner)
    name = _create(c)
    userdb.set_active(owner.id, False)
    for method, path, kw in [
        ("get", f"/api/sessions/{name}", {}),
        ("put", f"/api/sessions/{name}", {"json": _edit()}),
        ("post", f"/api/sessions/{name}/context",
         {"files": {"file": ("c.zip", _zip(), "application/zip")}}),
        ("post", "/api/kb/test", {"json": {"kb_config": {"endpoint_url": KB}}}),
        ("delete", f"/api/sessions/{name}", {}),
    ]:
        assert getattr(c, method)(path, **kw).status_code == 401, path
    # the session stays on disk and counted
    assert session_dir(name).exists() and userdb.count_owned(owner.id) == 1

    a = _client(login_as, admin)
    assert a.get(f"/api/sessions/{name}").status_code == 200
    r = a.delete(f"/api/sessions/{name}")
    assert r.status_code == 200, r.text
    assert not session_dir(name).exists()
    assert userdb.owner_of(name) is None and userdb.count_owned(owner.id) == 0
    assert userdb.members(name) == []


def test_demoted_owner_gets_404(owner, admin, login_as, kb_calls):
    c = _client(login_as, owner)
    name = _create(c)
    userdb.update_user(owner.id, role="reviewer")
    for method, path, kw in [
        ("put", f"/api/sessions/{name}", {"json": _edit()}),
        ("post", f"/api/sessions/{name}/context",
         {"files": {"file": ("c.zip", _zip(), "application/zip")}}),
        ("delete", f"/api/sessions/{name}", {}),
    ]:
        r = getattr(c, method)(path, **kw)
        assert r.status_code == 404 and r.json()["detail"] == "Session not found", path
    r = c.post("/api/kb/test", json={"kb_config": {"endpoint_url": KB}, "session_name": name})
    assert r.status_code == 403
    assert kb_calls == []
    assert session_dir(name).exists() and userdb.count_owned(owner.id) == 1


def test_session_owner_access_refuses_a_reviewer_owner(owner):
    class Req:
        def __init__(self, user):
            self.state = type("S", (), {"user": user})()

    assert userdb.claim_session_slot("u1-demo", owner.id, None)
    assert auth.session_owner_access("u1-demo", Req(owner)).id == owner.id
    demoted = userdb.update_user(owner.id, role="reviewer")
    with pytest.raises(Exception) as e:
        auth.session_owner_access("u1-demo", Req(demoted))
    assert e.value.status_code == 404


# ── connection tests ─────────────────────────────────────────────────────────

def test_test_routes_refuse_internal_addresses_for_non_admins(
        owner, admin, login_as, monkeypatch, kb_calls, neo4j_calls):
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765,localhost:7687")
    c = _client(login_as, owner)
    for url in ("http://kb:8765/query", "https://127.0.0.1/query", "http://localhost/q"):
        r = c.post("/api/kb/test", json={"kb_config": {"name": "UMLS", "endpoint_url": url}})
        assert r.status_code == 200 and r.json()["ok"] is False
        assert "not allowed" in r.json()["error"] or "non-public" in r.json()["error"]
    for uri in ("bolt://localhost:7687", "neo4j+s://127.0.0.1:7687"):
        r = c.post("/api/graph/test", json={"graph": {"uri": uri}})
        assert r.status_code == 200 and r.json()["ok"] is False
        assert "not allowed" in r.json()["error"] or "non-public" in r.json()["error"]
    assert kb_calls == [] and neo4j_calls == []

    # an admin's tests are unchanged (local mode: no outbound check)
    a = _client(login_as, admin)
    r = a.post("/api/kb/test", json={"kb_config": {"name": "UMLS",
                                                   "endpoint_url": "http://kb:8765/query"}})
    assert r.json()["ok"] is True and len(kb_calls) == 1
    a.post("/api/graph/test", json={"graph": {"uri": "bolt://localhost:7687"}})
    assert len(neo4j_calls) == 1


def test_reviewer_cannot_test(env, make_user, login_as, kb_calls):
    rev = _client(login_as, make_user("rev@x.org", "reviewer"))
    r = rev.post("/api/kb/test", json={"kb_config": {"endpoint_url": KB}})
    assert r.status_code == 403
    assert kb_calls == []


def test_test_rate_limit_returns_429_after_the_limit_and_resets_for_others(
        owner, bob, admin, login_as, monkeypatch, clock, kb_calls, neo4j_calls):
    monkeypatch.setenv("HELIX_SELF_TESTS_PER_HOUR", "2")
    kb = {"kb_config": {"name": "UMLS", "endpoint_url": KB}}
    c = _client(login_as, owner)
    assert c.post("/api/kb/test", json=kb).json()["ok"] is True
    clock.now += 60
    assert c.post("/api/graph/test",
                  json={"graph": {"uri": "neo4j+s://g.example.org"}}).status_code == 200
    for path, body in [("/api/kb/test", kb),
                       ("/api/graph/test", {"graph": {"uri": "neo4j+s://g.example.org"}})]:
        r = c.post(path, json=body)
        assert r.status_code == 429 and r.json()["detail"] == TOO_MANY
    assert len(kb_calls) == 1 and len(neo4j_calls) == 1

    # someone else has their own count; admins are never limited
    assert _client(login_as, bob).post("/api/kb/test", json=kb).status_code == 200
    a = _client(login_as, admin)
    for _ in range(4):
        assert a.post("/api/kb/test", json=kb).status_code == 200

    # the window slides: the first test leaves it after an hour, the second later
    clock.now += 3600 - 60
    assert c.post("/api/kb/test", json=kb).status_code == 200
    assert c.post("/api/kb/test", json=kb).status_code == 429


def test_test_with_session_name_needs_ownership(owner, bob, admin, login_as, kb_calls):
    headers = json.dumps({"Authorization": "Bearer kb-secret"})
    c = _client(login_as, owner)
    name = _create(c, kbs=[{"name": "UMLS", "endpoint_url": KB, "headers": headers}])
    lab = _create(_client(login_as, admin), "lab",
                  kbs=[{"name": "UMLS", "endpoint_url": KB, "headers": headers}])
    userdb.add_member(lab, bob.id)
    kb = {"name": "UMLS", "endpoint_url": KB, "headers": ""}

    other = _client(login_as, bob)
    for sname in (name, lab, "u999-nothing", "../x"):
        for path, body in [("/api/kb/test", {"kb_config": kb, "session_name": sname}),
                           ("/api/graph/test", {"graph": {"uri": "neo4j+s://g.example.org"},
                                                "session_name": sname})]:
            r = other.post(path, json=body)
            assert r.status_code == 404 and r.json()["detail"] == "Session not found", sname
    assert kb_calls == []

    # the owner's own session lends its stored headers to the same address
    r = c.post("/api/kb/test", json={"kb_config": kb, "session_name": name})
    assert r.json()["ok"] is True
    assert kb_calls[-1]["headers"]["Authorization"] == "Bearer kb-secret"
    # ... and never to another address
    r = c.post("/api/kb/test", json={"kb_config": {**kb, "endpoint_url": OTHER_KB},
                                     "session_name": name})
    assert r.json()["ok"] is True
    assert "Authorization" not in (kb_calls[-1].get("headers") or {})

    # an admin may name any session
    r = _client(login_as, admin).post("/api/kb/test",
                                      json={"kb_config": kb, "session_name": name})
    assert r.json()["ok"] is True
    assert kb_calls[-1]["headers"]["Authorization"] == "Bearer kb-secret"


# ── the module functions ─────────────────────────────────────────────────────

def test_only_user_logged_and_delete_history_are_narrow(owner, bob):
    assert decisions.only_user_logged("s1", owner.id)          # nothing logged
    _log("s1", owner.id)
    decisions.add_adjudication("s1", 0, owner.id, {})
    assert decisions.only_user_logged("s1", owner.id)
    assert not decisions.only_user_logged("s1", bob.id)
    _log("s2", bob.id)
    decisions.add_adjudication("s2", 0, bob.id, {})
    assert decisions.only_user_logged("s1", owner.id)          # s2 does not count
    decisions.add_adjudication("s1", 1, bob.id, {})
    assert not decisions.only_user_logged("s1", owner.id)

    with pytest.raises(ValueError):                             # bob's row is in s1
        decisions.delete_history("s1", only_user=owner.id)
    decisions.delete_history("s2", only_user=bob.id)
    assert not decisions.has_decisions("s2") and not decisions.has_adjudications("s2")
    assert decisions.has_decisions("s1") and decisions.has_adjudications("s1")


def test_check_test_rate_sliding_window(monkeypatch, clock):
    monkeypatch.setenv("HELIX_SELF_TESTS_PER_HOUR", "3")
    limits.reset_for_tests()
    for _ in range(3):
        limits.check_test_rate(1)
        clock.now += 10
    with pytest.raises(limits.LimitExceeded, match="Too many connection tests"):
        limits.check_test_rate(1)
    limits.check_test_rate(2)
    clock.now = 1000.0 + 3600          # the first test has left the hour
    limits.check_test_rate(1)
    with pytest.raises(limits.LimitExceeded):
        limits.check_test_rate(1)
    limits.reset_for_tests()
    limits.check_test_rate(1)


def test_openai_needs_base_url_only_with_rerank(monkeypatch):
    _public_dns(monkeypatch)
    base = {"session_name": "u1-x", "annotator": "a", "input_path": "/x/in.csv",
            "delimiter": ",", "label_column": "entity_text",
            "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    selfservice.check_self_service_config(SessionConfig(**base, llm_provider="openai"))
    with pytest.raises(ValueError, match="Base URL"):
        selfservice.check_self_service_config(SessionConfig(
            **base, llm_provider="openai", llm_api_key="k", enable_llm_rerank=True))


def test_delete_history_rechecks_inside_its_transaction(owner, bob):
    _log("s1", owner.id)
    decisions.add_adjudication("s1", 0, bob.id, {})      # appeared after a check
    with pytest.raises(ValueError):
        decisions.delete_history("s1", only_user=owner.id)
    assert decisions.has_decisions("s1") and decisions.has_adjudications("s1")


def test_owner_delete_is_refused_if_work_appears_after_the_check(
        owner, bob, login_as, monkeypatch):
    c = _client(login_as, owner)
    name = _create(c)
    real = decisions.only_user_logged

    def check_then_review(session_name, user_id):
        ok = real(session_name, user_id)
        decisions.add_adjudication(session_name, 0, bob.id, {"UMLS": "C2"})
        return ok

    monkeypatch.setattr(decisions, "only_user_logged", check_then_review)
    r = c.delete(f"/api/sessions/{name}")
    assert r.status_code == 409 and r.json()["detail"] == ASK_ADMIN
    assert session_dir(name).exists() and userdb.owner_of(name) == owner.id
    assert decisions.has_adjudications(name)
