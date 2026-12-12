"""Creating a self-service session (spec §5.3-§5.6, plan Task 6).

With HELIX_OPEN_SIGNUP on, an annotator creates sessions of their own: the
stored name is ``u<id>-<slug>``, the body is clamped to the allow-list, the
outbound rules are strict, and the slot is claimed atomically before anything
is written. Admins are unchanged, never counted and never refused.
"""
from __future__ import annotations

import json
import logging
import socket
import sqlite3
import threading
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import selfservice, userdb
from eltool.config import SessionConfig
from eltool.session import session_config_path, session_dir

KB = "https://kb.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"
QUOTA = "You already have 3 of 3 sessions. Delete one to create another."


def _public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


@pytest.fixture
def env(auth_env, monkeypatch):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_MAX_SESSIONS",
              "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)
    _public_dns(monkeypatch)
    return auth_env


@pytest.fixture
def owner(env, make_user):
    return make_user("owner@x.org", "annotator", "Owner Person")


@pytest.fixture
def admin(env, make_user):
    return make_user("admin@x.org", "admin", "The Admin")


def _client(login_as, user):
    return login_as(TestClient(main.app), user)


def _upload(client) -> dict:
    r = client.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def _body(up: dict, name="My Notes", **kw) -> dict:
    body = {"session_name": name, "annotator": "someone else",
            "tmp_path": up["tmp_path"], "original_filename": up["filename"],
            "delimiter": up["delimiter"], "label_column": "entity_text",
            "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    body.update(kw)
    return body


def _create(client, name="My Notes", **kw):
    return client.post("/api/sessions", json=_body(_upload(client), name, **kw))


# ── the happy path ───────────────────────────────────────────────────────────

def test_annotator_creates_a_session_with_a_prefixed_name(owner, login_as):
    c = _client(login_as, owner)
    r = _create(c, "My Notes")
    assert r.status_code == 200, r.text
    name = f"u{owner.id}-my-notes"
    assert r.json() == {"session_name": name}
    assert session_config_path(name).exists()
    cfg = SessionConfig.load(session_config_path(name))
    assert cfg.session_name == name
    assert cfg.input_path == str(session_dir(name) / "input_in.csv")
    # the owner's own layer was started
    assert (session_dir(name) / "annotations" / f"{owner.id}.csv").exists()
    assert name in c.get("/api/sessions").json()["sessions"]


def test_owner_row_and_membership_exist(owner, login_as):
    c = _client(login_as, owner)
    name = _create(c).json()["session_name"]
    assert userdb.owner_of(name) == owner.id
    assert userdb.is_member(name, owner.id)
    assert userdb.count_owned(owner.id) == 1
    assert c.get("/api/sessions").json()["quota"] == {"used": 1, "max": 3}


def test_forced_fields_ignore_the_body(owner, login_as, env):
    c = _client(login_as, owner)
    r = _create(c, study_condition="ABC", review_mode=True, collect_feedback=True,
                debug_show_gold=True, llm_cache_only=True, review_spotcheck_rate=0.9,
                context_folder=str(env))
    assert r.status_code == 200, r.text
    name = r.json()["session_name"]
    stored = json.loads(session_config_path(name).read_text())
    assert stored["annotator"] == "Owner Person"
    assert stored["study_condition"] == ""
    assert stored["review_mode"] is False
    assert stored["collect_feedback"] is False
    assert stored["debug_show_gold"] is False
    assert stored["llm_cache_only"] is False
    assert stored["review_spotcheck_rate"] == SessionConfig.model_fields[
        "review_spotcheck_rate"].default
    # the session's own context folder, set by the server, never the body's
    assert stored["context_folder"] == str(session_dir(name) / "context")


def test_flag_off_refuses_a_non_admin(owner, login_as, monkeypatch, make_user):
    monkeypatch.delenv("HELIX_OPEN_SIGNUP")
    c = _client(login_as, owner)
    r = c.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    assert r.status_code == 403 and r.json()["detail"] == "Administrators only"
    up = main._TMP / "abc_in.csv"
    up.write_bytes(CSV)
    r = c.post("/api/sessions", json=_body({"tmp_path": str(up), "filename": "in.csv",
                                            "delimiter": ","}))
    assert r.status_code == 403 and r.json()["detail"] == "Administrators only"
    # a reviewer too, with the same message as before
    rev = _client(login_as, make_user("rev@x.org", "reviewer"))
    assert rev.post("/api/sessions", json=_body({"tmp_path": str(up), "filename": "in.csv",
                                                 "delimiter": ","})).json()["detail"] \
        == "Administrators only"
    assert userdb.count_owned(owner.id) == 0


def test_reviewer_cannot_create_with_the_flag_on(env, make_user, login_as):
    rev = _client(login_as, make_user("rev@x.org", "reviewer"))
    r = rev.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    assert r.status_code == 403


# ── the quota ────────────────────────────────────────────────────────────────

def test_fourth_session_is_refused_with_the_message(owner, login_as):
    c = _client(login_as, owner)
    for n in ("one", "two", "three"):
        assert _create(c, n).status_code == 200
    r = _create(c, "four")
    assert r.status_code == 409
    assert r.json()["detail"] == QUOTA
    assert userdb.count_owned(owner.id) == 3
    assert not session_dir(f"u{owner.id}-four").exists()


def test_taken_name_has_its_own_message(owner, login_as):
    c = _client(login_as, owner)
    assert _create(c, "same").status_code == 200
    r = _create(c, "Same")
    assert r.status_code == 409
    assert "already have a session named" in r.json()["detail"]
    assert userdb.count_owned(owner.id) == 1


def test_bad_display_name_is_refused(owner, login_as):
    r = _create(_client(login_as, owner), "!!!")
    assert r.status_code == 400 and r.json()["detail"] == "Enter a session name"
    assert userdb.count_owned(owner.id) == 0


def test_admin_can_create_more_than_three_and_is_never_counted(admin, login_as):
    c = _client(login_as, admin)
    for i in range(5):
        r = _create(c, f"lab-{i}")
        assert r.status_code == 200, r.text
        assert r.json() == {"session_name": f"lab-{i}"}       # the name as typed
        assert userdb.owner_of(f"lab-{i}") is None
    assert userdb.count_owned(admin.id) == 0
    stored = json.loads(session_config_path("lab-0").read_text())
    assert stored["annotator"] == "The Admin"


def test_two_simultaneous_creates_with_two_owned_yield_one_success(owner, login_as):
    c = _client(login_as, owner)
    assert _create(c, "one").status_code == 200
    assert _create(c, "two").status_code == 200
    bodies = [_body(_upload(c), f"race-{i}") for i in range(2)]
    # one login (a new one would end the earlier), two connections
    from eltool.auth import COOKIE_NAME
    clients = [TestClient(main.app) for _ in range(2)]
    for other in clients:
        other.cookies.set(COOKIE_NAME, c.cookies.get(COOKIE_NAME))
    barrier = threading.Barrier(2)
    results: list[int] = []

    def go(i):
        barrier.wait()
        results.append(clients[i].post("/api/sessions", json=bodies[i]).status_code)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [200, 409]
    assert userdb.count_owned(owner.id) == 3
    made = [n for n in (f"u{owner.id}-race-0", f"u{owner.id}-race-1")
            if session_dir(n).exists()]
    assert len(made) == 1


# ── failures after the claim are rolled back ────────────────────────────────

def test_failure_after_the_claim_releases_the_slot(owner, login_as):
    c = _client(login_as, owner)
    up = _upload(c)
    # the label column is also an info column: SessionConfig validation fails
    # after the claim, so the claim must be undone
    r = c.post("/api/sessions", json=_body(up, "bad", info_columns=["entity_text"]))
    assert r.status_code == 400
    assert "info column" in r.json()["detail"]
    name = f"u{owner.id}-bad"
    assert userdb.count_owned(owner.id) == 0
    assert userdb.owner_of(name) is None
    assert not userdb.is_member(name, owner.id)
    assert not session_dir(name).exists()


def test_a_late_failure_removes_everything(owner, login_as, monkeypatch):
    c = _client(login_as, owner)
    up = _upload(c)

    real_init = main.init_output

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(main, "init_output", boom)
    r = c.post("/api/sessions", json=_body(up, "late"))
    assert r.status_code == 400
    assert "disk full" not in r.text
    name = f"u{owner.id}-late"
    assert userdb.count_owned(owner.id) == 0
    assert userdb.owner_of(name) is None
    assert not userdb.is_member(name, owner.id)
    assert not session_dir(name).exists()
    # the upload is back where parse-file left it, so the same upload can be retried
    assert Path(up["tmp_path"]).is_file()
    monkeypatch.setattr(main, "init_output", real_init)
    assert c.post("/api/sessions", json=_body(up, "late")).status_code == 200


def test_failed_sessionconfig_validation_is_forced(owner, login_as, monkeypatch):
    """SessionConfig itself raising (whatever the body) still rolls back."""
    c = _client(login_as, owner)
    up = _upload(c)
    real = main.SessionConfig

    def failing(**kw):
        return real.model_validate({})          # raises ValidationError

    monkeypatch.setattr(main, "SessionConfig", failing)
    r = c.post("/api/sessions", json=_body(up, "forced"))
    assert r.status_code == 400
    assert userdb.count_owned(owner.id) == 0
    assert not session_dir(f"u{owner.id}-forced").exists()


def _late_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(main, "init_output", boom)


def _raise(kind):
    def f(*a, **k):
        raise kind("database is locked")
    return f


def test_a_failing_remove_member_cannot_strand_the_slot(owner, login_as, monkeypatch):
    c = _client(login_as, owner)
    up = _upload(c)
    _late_failure(monkeypatch)
    monkeypatch.setattr(userdb, "remove_member", _raise(sqlite3.OperationalError))
    monkeypatch.setattr(userdb, "delete_owner", _raise(sqlite3.OperationalError))
    r = c.post("/api/sessions", json=_body(up, "locked"))
    assert r.status_code == 400
    assert r.json()["detail"] == "Could not create the session (RuntimeError)"
    name = f"u{owner.id}-locked"
    assert userdb.count_owned(owner.id) == 0
    assert userdb.owner_of(name) is None and not userdb.is_member(name, owner.id)
    assert not session_dir(name).exists()


def test_a_failing_rmtree_still_releases_the_slot(owner, login_as, monkeypatch, caplog):
    c = _client(login_as, owner)
    up = _upload(c)
    _late_failure(monkeypatch)
    monkeypatch.setattr(main.shutil, "rmtree", _raise(OSError))
    with caplog.at_level(logging.WARNING):
        r = c.post("/api/sessions", json=_body(up, "stuck", llm_api_key="sk-SECRET"))
    assert r.status_code == 400
    assert r.json()["detail"] == "Could not create the session (RuntimeError)"
    name = f"u{owner.id}-stuck"
    assert userdb.count_owned(owner.id) == 0 and userdb.owner_of(name) is None
    assert Path(up["tmp_path"]).is_file()            # the upload went back first
    assert "left behind" in caplog.text and "sk-SECRET" not in caplog.text


def test_a_failing_move_back_still_removes_the_rest(owner, login_as, monkeypatch, caplog):
    c = _client(login_as, owner)
    up = _upload(c)
    _late_failure(monkeypatch)
    real_move = main.shutil.move
    calls = []

    def move(a, b):
        calls.append(a)
        if len(calls) > 1:                           # the move back
            raise OSError("cross-device")
        return real_move(a, b)

    monkeypatch.setattr(main.shutil, "move", move)
    with caplog.at_level(logging.WARNING):
        r = c.post("/api/sessions", json=_body(up, "nomove"))
    assert r.status_code == 400
    name = f"u{owner.id}-nomove"
    assert userdb.count_owned(owner.id) == 0
    assert not session_dir(name).exists()
    assert "Could not return the upload" in caplog.text


def test_a_failing_release_reports_the_original_error(owner, login_as, monkeypatch, caplog):
    c = _client(login_as, owner)
    up = _upload(c)
    # SessionConfig fails after the claim with a 400 of its own
    monkeypatch.setattr(userdb, "release_session_slot", _raise(sqlite3.OperationalError))
    with caplog.at_level(logging.ERROR):
        r = c.post("/api/sessions", json=_body(up, "rel", info_columns=["entity_text"]))
    assert r.status_code == 400 and "info column" in r.json()["detail"]
    assert "Could not release the slot" in caplog.text
    assert not session_dir(f"u{owner.id}-rel").exists()


# ── strict save-time checks ──────────────────────────────────────────────────

@pytest.mark.parametrize("change", [
    {"kbs": [{"name": "UMLS", "endpoint_url": "http://kb:8765/query"}]},
    {"kbs": [{"name": "UMLS", "endpoint_url": "https://kb:8765/query"}]},
    {"graph": {"uri": "neo4j://graph.example.org:7687", "password": "x"}, "enable_graph": True},
    {"graph": {"uri": "bolt://localhost:7687", "password": "x"}, "enable_graph": True},
    {"llm_base_url": "http://127.0.0.1:11434/v1", "llm_provider": "openai",
     "llm_api_key": "mine"},
])
def test_internal_address_in_the_body_is_refused_for_self_service(
        owner, login_as, monkeypatch, change):
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765,localhost:7687,127.0.0.1:11434")

    def private(host, port, *a, **k):
        addr = "93.184.216.34" if host.endswith("example.org") else "172.17.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, port or 0))]

    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", private)
    r = _create(_client(login_as, owner), "inner", **change)
    assert r.status_code == 400, r.text
    assert userdb.count_owned(owner.id) == 0
    assert not session_dir(f"u{owner.id}-inner").exists()


def test_save_time_check_uses_strict_for_self_service(owner, admin, login_as, monkeypatch):
    """The allow-list lets an admin's hosted session use an internal KB; it never
    lets a self-service session."""
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765")
    kbs = [{"name": "UMLS", "endpoint_url": "http://kb:8765/query"}]
    assert _create(_client(login_as, admin), "lab", kbs=kbs).status_code == 200
    r = _create(_client(login_as, owner), "mine", kbs=kbs)
    assert r.status_code == 400 and "not allowed" in r.json()["detail"]


def test_llm_rerank_without_key_is_refused_at_save(owner, login_as, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
    c = _client(login_as, owner)
    r = _create(c, "llm", enable_llm_rerank=True)
    assert r.status_code == 400
    assert r.json()["detail"] == "Add your API key to turn on re-ranking"
    assert userdb.count_owned(owner.id) == 0
    r = _create(c, "llm", enable_llm_rerank=True, llm_provider="openai", llm_api_key="mine")
    assert r.status_code == 400 and "Base URL" in r.json()["detail"]
    assert _create(c, "llm", enable_llm_rerank=True, llm_api_key="mine").status_code == 200


def test_no_search_server_is_refused(owner, login_as):
    r = _create(_client(login_as, owner), "nokb", kbs=[])
    assert r.status_code == 400 and r.json()["detail"] == "Add your own search server"


# ── check_self_service_config on its own (reused by Task 8) ─────────────────

def _cfg(**kw):
    base = {"session_name": "u1-x", "annotator": "a", "input_path": "/x/in.csv",
            "delimiter": ",", "label_column": "entity_text",
            "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    base.update(kw)
    return SessionConfig(**base)


def test_check_self_service_config(monkeypatch):
    _public_dns(monkeypatch)
    selfservice.check_self_service_config(_cfg())
    selfservice.check_self_service_config(_cfg(enable_llm_rerank=True, llm_api_key="k"))
    for bad, msg in [
        (_cfg(enable_llm_rerank=True), "Add your API key to turn on re-ranking"),
        (_cfg(llm_provider="openai", llm_api_key="k", enable_llm_rerank=True), "Base URL"),
        (_cfg(kbs=[{"name": "UMLS", "endpoint_url": "http://kb.example.org/q"}]),
         "kbs[0].endpoint_url"),
        (_cfg(graph={"uri": "bolt://db.example.org:7687"}), "graph.uri"),
        (_cfg(llm_base_url="http://llm.example.org/v1"), "llm_base_url"),
    ]:
        with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
            selfservice.check_self_service_config(bad)


# ── the strict policy on the graph routes and auto-annotate ─────────────────

def _owned_session(root, owner, name, **extra):
    sdir = root / name
    sdir.mkdir()
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": ["lung", "heart"],
                  "document_id": ["d1", "d1"]}).to_csv(inp, index=False)
    cfg = {"session_name": name, "annotator": owner.name, "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "doc_id_col": "document_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://kb:8765/query"}],
           "enable_graph": True,
           "graph": {"uri": "bolt://localhost:7687", "password": "x"}, **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    assert userdb.claim_session_slot(name, owner.id, None)


class _KBResp:
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return [{"id": "C1", "label": "lung", "score": 0.9},
                {"id": "C2", "label": "lung 2", "score": 0.9}]

    def iter_content(self, chunk_size=1, decode_unicode=False):
        yield json.dumps(self.json()).encode()

    def close(self):
        pass


@pytest.mark.parametrize("path,body,kb", [
    ("graph/candidates", {"ids": ["C1", "C2"]}, None),
    ("graph/document", {"cuis": ["C1", "C2"]}, None),
    # the internal KB is refused, so the graph is never reached
    ("graph/optimize", {"idx": 0, "kb_name": "UMLS"}, None),
    # a public KB answers, and the internal graph is refused
    ("graph/optimize", {"idx": 0, "kb_name": "UMLS"}, KB),
    ("auto-annotate", None, None),
])
def test_owned_session_routes_apply_the_strict_policy(
        owner, login_as, env, monkeypatch, caplog, path, body, kb, pinned_seam):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765,localhost:7687")
    internal, public = [], []

    def record(*a, **k):
        internal.append(a)
        raise AssertionError("no call to an internal address may be made")

    def kb_call(url, **k):
        if not url.startswith("https://kb.example.org/"):
            return record(url)
        public.append(url)
        return _KBResp()

    monkeypatch.setattr("eltool.kb_client.requests.post", kb_call)
    monkeypatch.setattr("eltool.kb_client.requests.get", kb_call)
    monkeypatch.setattr("neo4j.GraphDatabase.driver", record)
    name = f"u{owner.id}-graph"
    extra = {"kbs": [{"name": "UMLS", "endpoint_url": kb}]} if kb else {}
    _owned_session(env, owner, name, **extra)

    c = _client(login_as, owner)
    with caplog.at_level(logging.WARNING):
        r = c.post(f"/api/sessions/{name}/{path}", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    if path == "auto-annotate":
        assert data["annotated"] == 0
        assert "not allowed" in caplog.text
    elif path == "graph/optimize" and not kb:
        assert data.get("selections", {}) == {}
        assert "not allowed" in caplog.text
    else:
        assert "not allowed" in data["error"]
    if kb:
        assert public                       # the public KB was used, the graph was not
    assert internal == []
