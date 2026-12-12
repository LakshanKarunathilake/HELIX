"""The gold preview: a session can show each mention's gold answer while annotating.

The gold comes from a column of the session's own input file (``gold_col``), and
is shown only while ``debug_show_gold`` is on. An admin session without a gold
column keeps using the study gold file; a self-service session never does.
"""
from __future__ import annotations

import json
import socket

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import userdb
from eltool.session import session_config_path

KB = "https://kb.example.org/query"
CSV = (b"entity_text,document_id,gold\n"
       b"lung,d1,C0024109\n"
       b"heart,d1,C0018787|C0018801\n"
       b"liver,d2,\n")


def _public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


@pytest.fixture
def env(auth_env, monkeypatch):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)
    _public_dns(monkeypatch)
    return auth_env


@pytest.fixture
def looked_up(env, monkeypatch):
    """The concept ids the server asked the search server about."""
    seen: list[str] = []

    def entity(kb, cid, **kw):
        seen.append(cid)
        return {"primary_alias": f"name of {cid}", "all_aliases": [f"name of {cid}"]}
    monkeypatch.setattr(main, "fetch_entity", entity)
    return seen


@pytest.fixture
def owner(env, make_user):
    return make_user("owner@x.org", "annotator", "Owner Person")


def _client(login_as, user):
    return login_as(TestClient(main.app), user)


def _create(client, csv: bytes = CSV, **kw):
    up = client.post("/api/sessions/parse-file",
                     files={"file": ("in.csv", csv, "text/csv")}).json()
    body = {"session_name": "gold test", "annotator": "x", "tmp_path": up["tmp_path"],
            "original_filename": up["filename"], "delimiter": up["delimiter"],
            "label_column": "entity_text", "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    body.update(kw)
    return client.post("/api/sessions", json=body)


def _row(client, name, idx=0):
    r = client.get(f"/api/sessions/{name}/rows/{idx}")
    assert r.status_code == 200, r.text
    return r.json()


def _stored(name):
    return json.loads(session_config_path(name).read_text())


# ── self-service ─────────────────────────────────────────────────────────────

def test_row_shows_the_gold_from_the_column(owner, login_as, looked_up):
    c = _client(login_as, owner)
    r = _create(c, debug_show_gold=True, gold_col="gold")
    assert r.status_code == 200, r.text
    name = r.json()["session_name"]
    assert _stored(name)["gold_col"] == "gold"
    row = _row(c, name, 1)
    assert row["debug_gold"] == "C0018787|C0018801"
    assert [g["id"] for g in row["debug_gold_info"]] == ["C0018787", "C0018801"]
    assert row["debug_gold_info"][0]["found"] is True


def test_a_row_without_gold_says_so(owner, login_as, looked_up):
    c = _client(login_as, owner)
    name = _create(c, debug_show_gold=True, gold_col="gold").json()["session_name"]
    row = _row(c, name, 2)
    assert row["debug_gold"] == ""
    assert row["debug_gold_info"] == []


def test_gold_is_hidden_while_the_switch_is_off(owner, login_as, looked_up):
    c = _client(login_as, owner)
    name = _create(c, debug_show_gold=False, gold_col="gold").json()["session_name"]
    row = _row(c, name)
    assert row["debug_gold"] is None
    assert row["debug_gold_info"] == []
    assert looked_up == []


def test_the_gold_column_is_never_an_info_column(owner, login_as, env):
    c = _client(login_as, owner)
    name = _create(c, gold_col="gold",
                   info_columns=["document_id", "gold"]).json()["session_name"]
    assert _row(c, name)["info"] == {"document_id": "d1"}


def test_switching_it_on_needs_a_gold_column(owner, login_as, env):
    c = _client(login_as, owner)
    r = _create(c, debug_show_gold=True)
    assert r.status_code == 400
    assert r.json()["detail"].startswith("gold_col:")


def test_the_gold_column_must_be_in_the_file(owner, login_as, env):
    c = _client(login_as, owner)
    r = _create(c, debug_show_gold=True, gold_col="nope")
    assert r.status_code == 400
    assert r.json()["detail"] == "gold_col: That column is not in the file."
    assert userdb.count_owned(owner.id) == 0     # the slot was given back


def test_the_gold_column_cannot_be_the_label(owner, login_as, env):
    c = _client(login_as, owner)
    r = _create(c, debug_show_gold=True, gold_col="entity_text")
    assert r.status_code == 400
    assert r.json()["detail"].startswith("gold_col:")


def test_the_owner_turns_it_on_later(owner, login_as, looked_up):
    c = _client(login_as, owner)
    name = _create(c, gold_col="gold").json()["session_name"]
    assert _row(c, name)["debug_gold"] is None
    body = {"label_column": "entity_text", "info_columns": [], "gold_col": "gold",
            "debug_show_gold": True, "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    r = c.put(f"/api/sessions/{name}", json=body)
    assert r.status_code == 200, r.text
    assert _stored(name)["debug_show_gold"] is True
    assert _row(c, name)["debug_gold"] == "C0024109"


def test_an_edit_cannot_name_a_missing_column(owner, login_as, env):
    c = _client(login_as, owner)
    name = _create(c).json()["session_name"]
    body = {"label_column": "entity_text", "info_columns": [], "gold_col": "nope",
            "debug_show_gold": True, "kbs": [{"name": "UMLS", "endpoint_url": KB}]}
    r = c.put(f"/api/sessions/{name}", json=body)
    assert r.status_code == 400
    assert _stored(name)["debug_show_gold"] is False


def test_a_self_service_session_never_reads_the_study_gold_file(
        owner, login_as, looked_up, env, monkeypatch):
    """An admin can save a self-service session with the switch on and no column.
    The row must not fall back to the study's answers, keyed by mention_uid."""
    study = env / "study_gold.csv"
    pd.DataFrame({"mention_uid": ["u1"], "gold_cui": ["STUDY-ANSWER"]}).to_csv(study, index=False)
    monkeypatch.setattr(main, "_GOLD_FILE", study)
    c = _client(login_as, owner)
    name = _create(c, CSV.replace(b"gold", b"mention_uid").replace(b"C0024109", b"u1"),
                   ).json()["session_name"]
    cfg = _stored(name)
    cfg.update(debug_show_gold=True, gold_col=None)
    session_config_path(name).write_text(json.dumps(cfg))
    row = _row(c, name)
    assert row["debug_gold"] is None
    assert looked_up == []


def test_only_a_bounded_number_of_gold_ids_are_looked_up(owner, login_as, looked_up):
    many = "|".join(f"C{i:07d}" for i in range(25))
    csv = f"entity_text,gold\nlung,{many}\n".encode()
    c = _client(login_as, owner)
    name = _create(c, csv, debug_show_gold=True, gold_col="gold").json()["session_name"]
    row = _row(c, name)
    assert len(looked_up) == main.MAX_GOLD_IDS
    assert len(row["debug_gold_info"]) == main.MAX_GOLD_IDS
    assert row["debug_gold"] == many        # the cell itself is shown whole


def test_a_failed_lookup_shows_no_library_text_to_an_owner(owner, login_as, env, monkeypatch):
    def boom(kb, cid, **kw):
        raise ConnectionError("HTTPConnectionPool(host='10.0.0.5', port=9)")
    monkeypatch.setattr(main, "fetch_entity", boom)
    c = _client(login_as, owner)
    name = _create(c, debug_show_gold=True, gold_col="gold").json()["session_name"]
    info = _row(c, name)["debug_gold_info"]
    assert info == [{"id": "C0024109", "found": None,
                     "error": "The search server could not look this up."}]


def test_another_user_cannot_read_the_gold(owner, login_as, env, make_user):
    c = _client(login_as, owner)
    name = _create(c, debug_show_gold=True, gold_col="gold").json()["session_name"]
    other = _client(login_as, make_user("other@x.org", "annotator", "Other"))
    assert other.get(f"/api/sessions/{name}/rows/0").status_code == 404


# ── admin sessions (no accounts needed) ──────────────────────────────────────

@pytest.fixture
def plain(tmp_path, monkeypatch):
    import eltool.session as session_mod
    monkeypatch.delenv("HELIX_AUTH", raising=False)
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(main, "fetch_entity", lambda kb, cid, **kw: None)
    return TestClient(main.app), tmp_path


def _plain_session(tmp_path, name, **extra):
    sdir = tmp_path / name
    sdir.mkdir()
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": ["lung"], "mention_uid": ["u1"],
                  "gold": ["C0024109"]}).to_csv(inp, index=False)
    cfg = {"session_name": name, "annotator": "me", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "debug_show_gold": True,
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}], **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))


def test_an_admin_session_with_a_gold_column_uses_it(plain, monkeypatch):
    client, tmp_path = plain
    study = tmp_path / "study_gold.csv"
    pd.DataFrame({"mention_uid": ["u1"], "gold_cui": ["STUDY"]}).to_csv(study, index=False)
    monkeypatch.setattr(main, "_GOLD_FILE", study)
    _plain_session(tmp_path, "adm", gold_col="gold")
    assert _row(client, "adm")["debug_gold"] == "C0024109"


def test_an_admin_session_without_one_keeps_using_the_study_file(plain, monkeypatch):
    client, tmp_path = plain
    study = tmp_path / "study_gold.csv"
    pd.DataFrame({"mention_uid": ["u1"], "gold_cui": ["STUDY"]}).to_csv(study, index=False)
    monkeypatch.setattr(main, "_GOLD_FILE", study)
    _plain_session(tmp_path, "adm")
    assert _row(client, "adm")["debug_gold"] == "STUDY"
