"""Same-word filling on save: the head's pick is copied to its repeats."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import decisions, userdb

NAME = "sw"


def _make_session(root, **extra):
    sdir = root / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({
        "entity_text": ["Metformin", "insulin", "metformin", "Metformin", "METFORMIN"],
        "document_id": ["d1", "d1", "d1", "d2", "d1"],
        "mention_uid": ["m0", "m1", "m2", "m3", "m4"],
    }).to_csv(inp, index=False)
    cfg = {"session_name": NAME, "annotator": "lakshan", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "doc_id_col": "document_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}], **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    return sdir


def _setup(tmp_path, monkeypatch, **extra):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    _make_session(tmp_path, **extra)
    return TestClient(main.app), tmp_path / NAME / "annotated.csv"


@pytest.fixture
def env(tmp_path, monkeypatch):
    return _setup(tmp_path, monkeypatch)


def _layer(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _post(client, idx, body):
    r = client.post(f"/api/sessions/{NAME}/rows/{idx}", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _head(client, value="C1"):
    return _post(client, 0, {"annotations": {"UMLS": value}, "fill_same_word": True})


def test_head_save_fills_repeats(env):
    client, path = env
    assert _head(client)["filled"] == [2, 4]
    df = _layer(path)
    for r in (2, 4):
        assert df.at[r, "UMLS"] == "C1" and df.at[r, "_filled_from"] == "0"
    assert df.at[3, "UMLS"] == ""


def test_no_fill_without_flag(env):
    client, path = env
    r = _post(client, 0, {"annotations": {"UMLS": "C1"}})
    assert r["filled"] == []
    df = _layer(path)
    assert df.at[2, "UMLS"] == "" and df.at[4, "UMLS"] == ""


def test_no_fill_when_setting_off(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, same_word_fill="off")
    assert _head(client)["filled"] == []
    assert _layer(path).at[2, "UMLS"] == ""


def test_fill_skips_person_saved_row_even_if_client_asks(env):
    client, path = env
    _post(client, 2, {"annotations": {"UMLS": "C9"}})
    assert _head(client)["filled"] == [4]
    df = _layer(path)
    assert df.at[2, "UMLS"] == "C9" and df.at[2, "_filled_from"] == ""


def test_study_session_fill_leaves_decision_fields_empty(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C3")
    _head(client)
    df = _layer(path)
    assert df.at[2, "_condition"] == "C3"
    for col in ("_method", "_elapsed_ms", "_top1_id", "_revisions"):
        assert df.at[2, col] == ""


def test_person_changes_filled_row_gets_own_decision(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C3")
    _head(client)
    _post(client, 2, {"annotations": {"UMLS": "C7"}, "elapsed_ms": 1200, "top1_id": "C7",
                      "user_interacted": True})
    df = _layer(path)
    assert df.at[2, "_filled_from"] == ""
    assert df.at[2, "_method"] == "user_confirm"
    assert df.at[2, "_elapsed_ms"] == "1200"


def test_unchanged_save_keeps_fill_and_writes_nothing(env):
    client, path = env
    _head(client)
    before = path.read_bytes()
    r = _post(client, 2, {"annotations": {"UMLS": "C1"}})
    assert r["unchanged"] is True and r["filled"] == []
    assert path.read_bytes() == before


def test_split_clears_fill_even_with_same_value(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C3")
    _head(client)
    _post(client, 2, {"annotations": {"UMLS": "C1"}, "split": True})
    df = _layer(path)
    assert df.at[2, "_filled_from"] == "" and df.at[2, "_method"] != ""


def test_head_change_refills_followers_only(env):
    client, path = env
    _head(client)
    _post(client, 4, {"annotations": {"UMLS": "C8"}})
    assert _head(client, "C2")["filled"] == [2]
    df = _layer(path)
    assert df.at[2, "UMLS"] == "C2" and df.at[2, "_filled_from"] == "0"
    assert df.at[4, "UMLS"] == "C8"


def test_decision_log_records_fills(auth_env, make_user, login_as):
    import api.main as main
    _make_session(auth_env)
    user = make_user("alice@x.org", name="Alice")
    userdb.add_member(NAME, user.id)
    client = login_as(TestClient(main.app), user)
    _head(client)
    latest = decisions.latest_human_or_script(NAME)
    for r in (2, 4):
        d = latest[(user.id, r)]
        assert (d.actor, d.action, d.method) == ("auto_annotate", "batch", "same_word")
    assert latest[(user.id, 0)].actor == "human"


def test_ordinary_session_auth_off_writes_filled_from(env):
    client, path = env
    _head(client)
    df = _layer(path)
    assert df.at[2, "_filled_from"] == "0" and df.at[4, "_filled_from"] == "0"


def test_person_save_of_filled_row_clears_the_flag_in_the_same_write(tmp_path, monkeypatch):
    """No write ever holds the person's value still marked as filled (crash window)."""
    import api.main as main
    from eltool import store
    client, path = _setup(tmp_path, monkeypatch, study_condition="C3")
    _head(client)
    writes = []
    real = store.save_output

    def spy(out_path, df):
        if "_filled_from" in df.columns:
            writes.append((df.at[2, "UMLS"], df.at[2, "_filled_from"]))
        real(out_path, df)

    monkeypatch.setattr(store, "save_output", spy)
    monkeypatch.setattr(main, "save_output", spy)
    _post(client, 2, {"annotations": {"UMLS": "C7"}, "user_interacted": True})
    assert ("C7", "") in writes
    assert ("C7", "0") not in writes
    assert writes.count(("C7", "")) == 1          # the clear and the value: one write
    df = _layer(path)
    assert df.at[2, "UMLS"] == "C7" and df.at[2, "_filled_from"] == ""
