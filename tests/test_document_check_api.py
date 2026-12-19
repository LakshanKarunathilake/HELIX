"""Document check endpoints: the list for the check screen and what the annotator did there."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import userdb

NAME = "dc"
REQ = json.dumps({"system": "s", "user": "u", "ids": ["C1", "C5"], "schema": {"type": "object"}})


def _make(root, sug=True, **extra):
    sdir = root / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({
        "entity_text": ["Metformin", "insulin", "metformin", "Metformin"],
        "document_id": ["d1", "d1", "d1", "d2"],
        "mention_uid": ["m0", "m1", "m2", "m3"],
    }).to_csv(inp, index=False)
    if sug:
        rows = [{"row_idx": i, "mention_uid": f"m{i}", "suggested_id": f"C{i}",
                 "suggested_name": f"N{i}", "suggested_type": "T",
                 "confidence": c, "margin": m, "llm_request": REQ, "source": "best"}
                for i, (c, m) in enumerate([(0.1, 0.05), (0.9, 0.3), (0.5, 0.3), (0.7, 0.3)])]
        pd.DataFrame(rows).to_csv(sdir / "suggestions.csv", index=False)
    cfg = {"session_name": NAME, "annotator": "lakshan", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "doc_id_col": "document_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}],
           "suggestions_file": "suggestions.csv" if sug else None, **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    return sdir


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    sdir = _make(tmp_path)
    return TestClient(main.app), sdir


URL = f"/api/sessions/{NAME}/documents/check"


def _get(client, idx=0):
    r = client.get(URL, params={"idx": idx})
    assert r.status_code == 200, r.text
    return r.json()


def _ev(client, event, idx=0, **kw):
    return client.post(URL, json={"idx": idx, "event": event, **kw})


def test_get_check_lists_mentions_with_heads_and_fills(env):
    client, sdir = env
    r = client.post(f"/api/sessions/{NAME}/rows/0",
                    json={"annotations": {"UMLS": "C1"}, "fill_same_word": True})
    assert r.status_code == 200
    client.post(f"/api/sessions/{NAME}/rows/1", json={"annotations": {"UMLS": "C2"}})
    d = _get(client)
    assert d["doc_id"] == "d1" and d["kb_names"] == ["UMLS"] and d["check"] is None
    by = {m["idx"]: m for m in d["mentions"]}
    assert set(by) == {0, 1, 2}
    assert by[2]["filled_from"] == 0 and by[2]["head"] == 0
    assert by[2]["selected"] == {"UMLS": "C1"}
    assert by[1]["filled_from"] is None and by[1]["head"] == 1
    assert by[0]["label"] == "Metformin"


def test_get_check_includes_suggestion_fields(env):
    client, _ = env
    d = _get(client)
    by = {m["idx"]: m for m in d["mentions"]}
    row = client.get(f"/api/sessions/{NAME}/rows/0").json()["suggestion"]
    assert by[0]["suggested_id"] == row["id"] == "C0"
    assert by[0]["confidence"] == row["confidence"]
    assert by[0]["near_tie"] is row["near_tie"] is True
    assert by[0]["unsure"] is row["unsure"]
    assert by[0]["ai"] is not None and by[0]["ai"]["status"] == "none"
    assert by[1]["near_tie"] is False and by[1]["ai"] is None
    assert d["unsure_cut"] is not None


def test_get_check_without_suggestions(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    _make(tmp_path, sug=False)
    d = _get(TestClient(main.app))
    m = d["mentions"][0]
    assert m["confidence"] is None and m["near_tie"] is False and m["unsure"] is False
    assert m["suggested_id"] == "" and m["ai"] is None and d["unsure_cut"] is None


def test_check_events_round_trip(env):
    client, sdir = env
    r = _ev(client, "open", flagged=[1])
    assert r.status_code == 200
    rec = r.json()
    assert rec["opened_at"] and rec["flagged"] == [1] and rec["finished_at"] == ""
    assert _ev(client, "looks_right", row=1).json()["looks_right"] == [1]
    assert _ev(client, "looks_right", row=1).json()["looks_right"] == [1]
    assert _ev(client, "opened", row=2).json()["opened"] == [2]
    assert _ev(client, "changed", row=0).json()["changed"] == [0]
    fin = _ev(client, "finish").json()
    assert fin["finished_at"]
    assert _get(client)["check"] == fin
    assert (sdir / "checks" / "shared.csv").exists()


def test_open_twice_keeps_first_time(env):
    client, _ = env
    first = _ev(client, "open").json()["opened_at"]
    assert _ev(client, "open", flagged=[2]).json()["opened_at"] == first


def test_looks_right_is_not_a_save(env):
    client, sdir = env
    client.post(f"/api/sessions/{NAME}/rows/1", json={"annotations": {"UMLS": "C2"}})
    before = (sdir / "annotated.csv").read_bytes()
    for ev, kw in [("open", {"flagged": [1]}), ("looks_right", {"row": 1}),
                   ("opened", {"row": 1}), ("changed", {"row": 1}), ("finish", {})]:
        assert _ev(client, ev, **kw).status_code == 200
    assert (sdir / "annotated.csv").read_bytes() == before


def test_row_from_other_document_rejected(env):
    client, _ = env
    assert _ev(client, "looks_right", row=3).status_code == 400
    assert _ev(client, "looks_right").status_code == 400
    assert _ev(client, "open", flagged=[3]).status_code == 400


def test_out_of_range_and_no_doc_col(env, tmp_path, monkeypatch):
    client, _ = env
    assert client.get(URL, params={"idx": 99}).status_code == 404
    assert _ev(client, "open", idx=99).status_code == 404


def test_no_doc_id_col_is_400(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    sdir = _make(tmp_path, sug=False)
    cfg = json.loads((sdir / "session.json").read_text())
    cfg["doc_id_col"] = None
    (sdir / "session.json").write_text(json.dumps(cfg))
    client = TestClient(main.app)
    assert client.get(URL, params={"idx": 0}).status_code == 400
    assert _ev(client, "open").status_code == 400


def test_unknown_event_422_or_400(env):
    client, _ = env
    assert _ev(client, "bogus").status_code in (422, 400)


def _two_users(make_user, login_as, tmp_path):
    import api.main as main
    a = make_user("a@x.org")
    b = make_user("b@x.org")
    rv = make_user("r@x.org", role="reviewer")
    sdir = _make(tmp_path)
    for u in (a, b, rv):
        userdb.add_member(NAME, u.id)
    ca = login_as(TestClient(main.app), a)
    cb = login_as(TestClient(main.app), b)
    cr = login_as(TestClient(main.app), rv)
    return a, ca, cb, cr, sdir


def test_check_record_is_per_user(auth_env, make_user, login_as):
    a, ca, cb, _, sdir = _two_users(make_user, login_as, auth_env)
    assert _ev(ca, "open", flagged=[1]).status_code == 200
    assert _ev(ca, "looks_right", row=1).status_code == 200
    assert _get(ca)["check"]["looks_right"] == [1]
    assert _get(cb)["check"] is None
    assert (sdir / "checks" / f"{a.id}.csv").exists()


def test_values_come_from_callers_layer(auth_env, make_user, login_as):
    _, ca, cb, _, _ = _two_users(make_user, login_as, auth_env)
    ca.post(f"/api/sessions/{NAME}/rows/1", json={"annotations": {"UMLS": "C2"}})
    sel = {m["idx"]: m["selected"]["UMLS"] for m in _get(ca)["mentions"]}
    assert sel[1] == "C2"
    assert {m["idx"]: m["selected"]["UMLS"] for m in _get(cb)["mentions"]}[1] == ""


def test_reviewer_cannot_post_events(auth_env, make_user, login_as):
    _, _, _, cr, _ = _two_users(make_user, login_as, auth_env)
    assert _ev(cr, "open").status_code == 403
    assert cr.get(URL, params={"idx": 0}).status_code == 200
