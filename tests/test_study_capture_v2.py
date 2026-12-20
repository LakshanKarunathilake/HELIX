"""Study capture on the new annotation screen (2.0.0): what saved a row, what was shown,
and how same-word fills and the document check are labelled in a study session."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod

NAME = "sc2"
SHOWN = [{"id": "C1", "score": 0.91}, {"id": "C2", "score": 0.9}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    return _make(tmp_path, monkeypatch)


def _make(tmp_path, monkeypatch, **extra):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    sdir = tmp_path / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({
        "entity_text": ["Metformin", "insulin", "metformin", "glucose"],
        "document_id": ["d1"] * 4,
        "mention_uid": ["m0", "m1", "m2", "m3"],
    }).to_csv(inp, index=False)
    (sdir / "session.json").write_text(json.dumps({
        "session_name": NAME, "annotator": "ann", "input_path": str(inp), "delimiter": ",",
        "label_column": "entity_text", "doc_id_col": "document_id", "study_condition": "C3",
        "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}], **extra}))
    import api.main as main
    return TestClient(main.app), sdir / "annotated.csv"


def _save(client, idx, value, **signals):
    r = client.post(f"/api/sessions/{NAME}/rows/{idx}",
                    json={"annotations": {"UMLS": value}, **signals})
    assert r.status_code == 200, r.text
    return r.json()


def _layer(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _v2(trigger, touched=False, **extra):
    """What the new screen sends with a save (no prepared suggestion: C1 was pre-selected)."""
    return {**dict(trigger=trigger, user_interacted=touched, top1_id="C1", preselected_id="C1",
                   elapsed_ms=4000, selected_rank=1, candidates=SHOWN, search_ms=700,
                   search_failed=False, away_ms=0), **extra}


def test_save_and_next_on_the_untouched_pick_is_an_accept_not_the_countdown(env):
    client, path = env
    _save(client, 1, "C1", **_v2("next"))
    _save(client, 3, "C1", **_v2("countdown"))
    df = _layer(path)
    assert (df.at[1, "_method"], df.at[1, "_trigger"]) == ("user_accept", "next")
    assert (df.at[3, "_method"], df.at[3, "_trigger"]) == ("auto_accept", "countdown")


def test_a_v2_save_keeps_the_list_shown_and_the_search_signals(env):
    client, path = env
    _save(client, 1, "C2", **_v2("next", touched=True, away_ms=1500))
    row = _layer(path).loc[1]
    assert row["_method"] == "user_override"
    assert json.loads(row["_candidates"]) == [["C1", 0.91], ["C2", 0.9]]
    assert (row["_search_ms"], row["_search_failed"], row["_away_ms"]) == ("700", "0", "1500")
    assert (row["_first_id"], row["_last_method"]) == ("C2", "user_override")


def test_a_same_word_fill_is_labelled_and_is_not_a_decision(env):
    client, path = env
    out = _save(client, 0, "C1", fill_same_word=True, **_v2("next"))
    assert out["filled"] == [2]
    df = _layer(path)
    assert (df.at[0, "_method"], df.at[0, "_trigger"]) == ("user_accept", "next")
    assert df.at[2, "_filled_from"] == "0"
    assert df.at[2, "_last_method"] == "same_word"
    for col in ("_method", "_first_id", "_trigger", "_candidates", "_revisions"):
        assert df.at[2, col] == "", col


def test_a_change_in_the_document_check_is_the_filled_rows_first_decision(env):
    client, path = env
    _save(client, 0, "C1", fill_same_word=True, **_v2("next"))
    _save(client, 2, "C2", split=True, **_v2("document_check", touched=True, preselected_id=""))
    row = _layer(path).loc[2]
    assert row["_filled_from"] == ""
    assert (row["_method"], row["_trigger"], row["_revisions"]) == ("user_override", "document_check", "0")
    assert (row["_first_id"], row["_last_method"]) == ("C2", "user_override")


def test_the_server_refuses_an_unknown_trigger(env):
    client, _ = env
    r = client.post(f"/api/sessions/{NAME}/rows/1",
                    json={"annotations": {"UMLS": "C1"}, "trigger": "keyboard"})
    assert r.status_code == 422



def test_a_fill_made_while_the_gold_answer_is_shown_is_marked_like_its_head(tmp_path, monkeypatch):
    client, path = _make(tmp_path, monkeypatch, debug_show_gold=True)
    _save(client, 0, "C1", fill_same_word=True, **_v2("next"))
    df = _layer(path)
    assert (df.at[0, "_debug_gold_shown"], df.at[2, "_debug_gold_shown"]) == ("1", "1")
