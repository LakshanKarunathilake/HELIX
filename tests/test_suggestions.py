"""Prepared suggestions: loading, the GET payload, and what a first save records."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool.suggestions import SuggestionsError, load_suggestions

NAME = "sg"
REQ = json.dumps({"system": "s", "user": "u", "ids": ["C1", "C5"], "schema": {"type": "object"}})


def _input():
    return pd.DataFrame({"entity_text": ["Metformin", "insulin"],
                         "mention_uid": ["m0", "m1"],
                         "gold_cui": ["GOLDSECRET", "GOLD2"]})


def _sug(**over):
    rows = [
        {"row_idx": 0, "mention_uid": "m0", "suggested_id": "C1",
         "suggested_name": "Metformin", "suggested_type": "Pharmacologic Substance",
         "confidence": 0.1, "margin": 0.05, "llm_request": REQ,
         "source": "best-combination-r2", "gold_cui": "GOLDSECRET"},
        {"row_idx": 1, "mention_uid": "m1", "suggested_id": "C2",
         "suggested_name": "Insulin", "suggested_type": "Hormone",
         "confidence": 0.9, "margin": 0.3, "llm_request": REQ,
         "source": "best-combination-r2", "gold_cui": "GOLD2"},
    ]
    return pd.DataFrame(rows)


def _file(tmp_path, df):
    p = tmp_path / "s.csv"
    df.to_csv(p, index=False)
    return p


def test_load_valid_file(tmp_path):
    sugs = load_suggestions(_file(tmp_path, _sug()), _input())
    assert set(sugs) == {0, 1}
    assert sugs[0].confidence == 0.1 and sugs[0].margin == 0.05
    assert sugs[0].llm_request["ids"] == ["C1", "C5"]


def test_extra_columns_ignored(tmp_path):
    sugs = load_suggestions(_file(tmp_path, _sug()), _input())
    assert not any("GOLD" in repr(s) for s in sugs.values())
    assert not any("gold" in f for f in type(sugs[0]).__dataclass_fields__)


def test_uid_mismatch_raises(tmp_path):
    df = _sug()
    df.loc[0, "mention_uid"] = "zzz"
    with pytest.raises(SuggestionsError):
        load_suggestions(_file(tmp_path, df), _input())


def test_row_out_of_range_raises(tmp_path):
    df = _sug()
    df.loc[1, "row_idx"] = 7
    with pytest.raises(SuggestionsError):
        load_suggestions(_file(tmp_path, df), _input())


def test_bad_llm_request_raises(tmp_path):
    df = _sug()
    df.loc[0, "llm_request"] = json.dumps({"system": "s", "user": "u", "ids": ["C1"]})
    with pytest.raises(SuggestionsError):
        load_suggestions(_file(tmp_path, df), _input())


def test_repeated_row_raises(tmp_path):
    df = _sug()
    df.loc[1, "row_idx"] = 0
    df.loc[1, "mention_uid"] = "m0"
    with pytest.raises(SuggestionsError):
        load_suggestions(_file(tmp_path, df), _input())


def _setup(tmp_path, monkeypatch, sug=None, **extra):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    sdir = tmp_path / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    _input().to_csv(inp, index=False)
    if sug is not False:
        (sug if sug is not None else _sug()).to_csv(sdir / "suggestions.csv", index=False)
    cfg = {"session_name": NAME, "annotator": "lakshan", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "gold_col": "gold_cui",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}],
           "suggestions_file": "suggestions.csv", **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    return TestClient(main.app), sdir / "annotated.csv"


def _get(client, idx=0):
    r = client.get(f"/api/sessions/{NAME}/rows/{idx}")
    assert r.status_code == 200, r.text
    return r


def _save(client, idx=0, value="C1", **kw):
    body = {"annotations": {"UMLS": value}, **kw}
    r = client.post(f"/api/sessions/{NAME}/rows/{idx}", json=body)
    assert r.status_code == 200, r.text


def test_gold_never_in_row_json(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch)
    assert "goldsecret" not in _get(client).text.lower()


def test_broken_file_gives_no_suggestion_and_no_crash(tmp_path, monkeypatch):
    df = _sug()
    df.loc[0, "mention_uid"] = "wrong"
    client, _ = _setup(tmp_path, monkeypatch, sug=df)
    assert _get(client).json()["suggestion"] is None


def test_get_row_has_suggestion(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch)
    s = _get(client, 0).json()["suggestion"]
    assert s["id"] == "C1" and s["name"] == "Metformin"
    assert s["type"] == "Pharmacologic Substance" and s["near_tie"] is True
    assert _get(client, 1).json()["suggestion"]["near_tie"] is False


def test_c1_and_no_auto_select_get_none(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, study_condition="C1")
    assert _get(client).json()["suggestion"] is None


def test_no_auto_select_gets_none(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, enable_auto_select=False)
    assert _get(client).json()["suggestion"] is None


def test_no_suggestions_file_gets_none(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, sug=False, suggestions_file=None)
    assert _get(client).json()["suggestion"] is None


def test_unsure_flag_by_quantile(tmp_path, monkeypatch):
    df = _sug()
    df["confidence"] = [0.1, 0.9]
    client, _ = _setup(tmp_path, monkeypatch, sug=df, check_unsure_quantile=0.5)
    assert _get(client, 0).json()["suggestion"]["unsure"] is True
    assert _get(client, 1).json()["suggestion"]["unsure"] is False


def test_unsure_cut_value():
    from eltool.suggestions import Suggestion, unsure_cut
    sugs = {i: Suggestion(i, "C", "", "", c, None, None, "")
            for i, c in enumerate([0.1, 0.2, 0.9, 0.95])}
    assert unsure_cut(sugs, 0.25) == pytest.approx(0.175)
    assert unsure_cut({}, 0.25) is None


def _row(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).iloc[0]


def test_first_save_records_suggestion_frozen(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C2")
    _save(client, value="C1", top1_id="C5", ai_status_shown="none", preselected_id="C1")
    r = _row(path)
    assert (r["_suggested_id"], r["_suggestion_source"], r["_ai_status"]) == \
        ("C1", "best-combination-r2", "none")
    _save(client, value="C5", top1_id="C5", ai_status_shown="ready", user_interacted=True)
    r = _row(path)
    assert (r["_suggested_id"], r["_suggestion_source"], r["_ai_status"]) == \
        ("C1", "best-combination-r2", "none")


def _method(tmp_path, monkeypatch, value, pre, interacted):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C2")
    _save(client, value=value, top1_id="C5", preselected_id=pre,
          user_interacted=interacted)
    return _row(path)["_method"]


def test_untouched_suggestion_is_auto_accept(tmp_path, monkeypatch):
    assert _method(tmp_path, monkeypatch, "C1", "C1", False) == "auto_accept"


def test_touched_kept_suggestion_is_confirm(tmp_path, monkeypatch):
    assert _method(tmp_path, monkeypatch, "C1", "C1", True) == "user_confirm"


def test_moved_off_suggestion_is_override(tmp_path, monkeypatch):
    assert _method(tmp_path, monkeypatch, "C5", "C1", True) == "user_override"


def test_forged_preselected_id_ignored(tmp_path, monkeypatch):
    assert _method(tmp_path, monkeypatch, "C9", "C9", True) == "user_override"


def test_hidden_suggestion_not_recorded_c1(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C1")
    _save(client, value="C1", top1_id="C5", preselected_id="C1", user_interacted=True)
    r = _row(path)
    assert r["_suggested_id"] == "" and r["_suggestion_source"] == ""
    assert r["_method"] == "user_override"


def test_bad_ai_status_stored_empty(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C2")
    _save(client, value="C1", top1_id="C5", ai_status_shown="bogus")
    assert _row(path)["_ai_status"] == ""


def test_missing_file_gives_no_suggestion(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch)
    (tmp_path / NAME / "suggestions.csv").unlink()
    assert _get(client).json()["suggestion"] is None


# ── what the old view's save records (it shows neither the suggestion nor the AI) ──

def _with_ready_answer(tmp_path, monkeypatch):
    from eltool.near_tie import AiAnswer, AiAnswerStore
    client, path = _setup(tmp_path, monkeypatch, study_condition="C3", near_tie_llm=True)
    AiAnswerStore(tmp_path / NAME / "ai_answers.csv").put(
        AiAnswer(row_idx=0, status="ready", ai_pick="C5"))
    return client, path


def test_v1_save_records_no_suggestion_and_no_ai_pick(tmp_path, monkeypatch):
    client, path = _with_ready_answer(tmp_path, monkeypatch)
    _save(client, value="C1", top1_id="C5", user_interacted=True)   # no preselected_id
    r = _row(path)
    assert (r["_suggested_id"], r["_suggestion_source"], r["_ai_pick"]) == ("", "", "")
    assert r["_method"] == "user_override"     # judged against the search's first candidate


def test_v2_save_records_suggestion_and_ai_pick(tmp_path, monkeypatch):
    client, path = _with_ready_answer(tmp_path, monkeypatch)
    _save(client, value="C1", top1_id="C5", user_interacted=True, preselected_id="",
          ai_status_shown="ready")
    r = _row(path)
    assert (r["_suggested_id"], r["_suggestion_source"], r["_ai_pick"]) == \
        ("C1", "best-combination-r2", "C5")


def test_ready_late_is_stored(tmp_path, monkeypatch):
    client, path = _setup(tmp_path, monkeypatch, study_condition="C2")
    _save(client, value="C1", top1_id="C5", ai_status_shown="ready_late", preselected_id="C1")
    assert _row(path)["_ai_status"] == "ready_late"
