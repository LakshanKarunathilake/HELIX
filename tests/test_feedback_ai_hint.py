"""The AI reason in per-decision feedback: only where the AI's answer exists."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import feedback as fb
from eltool.near_tie import AiAnswer, AiAnswerStore

NAME = "aih"
AI = "ai_suggestion"


def _setup(tmp_path, monkeypatch, **extra):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    import api.main as main
    sdir = tmp_path / NAME
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": ["metformin", "insulin"],
                  "mention_uid": ["m0", "m1"], "doc_id": ["D1", "D1"]}).to_csv(inp, index=False)
    cfg = {"session_name": NAME, "annotator": "lakshan", "input_path": str(inp),
           "delimiter": ",", "label_column": "entity_text", "doc_id_col": "doc_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}],
           "collect_feedback": True, "near_tie_llm": True, "enable_llm_rerank": False, **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    client = TestClient(main.app)
    for i in (0, 1):
        r = client.post(f"/api/sessions/{NAME}/rows/{i}", json={"annotations": {"UMLS": "C1"}})
        assert r.status_code == 200, r.text
    return client, sdir


def _answer(sdir, idx, status):
    AiAnswerStore(sdir / "ai_answers.csv").put(AiAnswer(row_idx=idx, status=status, ai_pick="C1"))


def _fb(client, idx=0, hint=AI):
    return client.post(f"/api/sessions/{NAME}/rows/{idx}/feedback",
                       json={"hint": hint, "confidence": "sure"})


def test_ready_answer_accepts_ai_reason(tmp_path, monkeypatch):
    client, sdir = _setup(tmp_path, monkeypatch)
    _answer(sdir, 0, "ready")
    assert _fb(client, 0).status_code == 200
    assert _fb(client, 1).status_code == 422          # no answer for row 1


def test_no_or_unavailable_answer_refused(tmp_path, monkeypatch):
    client, sdir = _setup(tmp_path, monkeypatch)
    assert _fb(client, 0).status_code == 422
    _answer(sdir, 0, "unavailable")
    assert _fb(client, 0).status_code == 422
    assert _fb(client, 0, hint="none_of_these").status_code == 422


def test_saved_ai_status_ready_accepts(tmp_path, monkeypatch):
    client, sdir = _setup(tmp_path, monkeypatch)
    path = sdir / "annotated.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["_ai_status"] = ["ready", ""]
    df.to_csv(path, index=False)
    assert _fb(client, 0).status_code == 200
    assert _fb(client, 1).status_code == 422


def test_saved_ai_status_ready_late_accepts(tmp_path, monkeypatch):
    client, sdir = _setup(tmp_path, monkeypatch)
    path = sdir / "annotated.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["_ai_status"] = ["ready_late", "pending"]
    df.to_csv(path, index=False)
    assert _fb(client, 0).status_code == 200
    assert _fb(client, 1).status_code == 422


def test_off_sessions_refuse_even_with_ready_answer(tmp_path, monkeypatch):
    client, sdir = _setup(tmp_path, monkeypatch, near_tie_llm=False)
    _answer(sdir, 0, "ready")
    assert _fb(client, 0).status_code == 422


def test_enable_llm_rerank_accepts_as_before(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, near_tie_llm=False, enable_llm_rerank=True)
    assert _fb(client, 0).status_code == 200


def _rank(client, codes):
    return client.put(f"/api/sessions/{NAME}/reflection", json={"ranking": codes, "comment": ""})


def test_reflection_near_tie_llm_accepts_ten_codes(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch)
    nine = sorted(fb.hint_codes(False))
    assert _rank(client, nine + [AI]).status_code == 200


def test_reflection_near_tie_llm_accepts_the_old_views_nine_codes(tmp_path, monkeypatch):
    # The old view (/v1) asks for nine codes unless enable_llm_rerank is on.
    client, _ = _setup(tmp_path, monkeypatch)
    nine = sorted(fb.hint_codes(False))
    assert _rank(client, nine).status_code == 200
    assert _rank(client, nine[:-1]).status_code == 422


def test_reflection_enable_llm_rerank_needs_ten(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, enable_llm_rerank=True)
    nine = sorted(fb.hint_codes(False))
    assert _rank(client, nine).status_code == 422
    assert _rank(client, nine + [AI]).status_code == 200


def test_reflection_nine_when_off(tmp_path, monkeypatch):
    client, _ = _setup(tmp_path, monkeypatch, near_tie_llm=False)
    nine = sorted(fb.hint_codes(False))
    assert _rank(client, nine + [AI]).status_code == 422
    assert _rank(client, nine).status_code == 200
