import pytest
from pydantic import ValidationError

from eltool import selfservice, session
from eltool.config import SessionConfig
from eltool.store import (FILLED_FROM_COL, FROZEN_PROVENANCE_COLS,
                          SUGGESTION_PROVENANCE_COLS, output_columns)

NEW_FIELDS = ["suggestions_file", "same_word_fill", "document_check",
              "check_unsure_quantile", "near_tie_llm", "near_tie_margin"]


def _cfg(**extra):
    return {"session_name": "s", "annotator": "a", "input_path": "x.csv",
            "label_column": "mention", **extra}


def test_defaults():
    c = SessionConfig(**_cfg())
    assert c.suggestions_file is None
    assert c.same_word_fill == "skip"
    assert c.document_check is True
    assert c.check_unsure_quantile == 0.25
    assert c.near_tie_llm is False
    assert c.near_tie_margin == 0.1


def test_old_session_json_loads_unchanged():
    c = SessionConfig.model_validate(_cfg())
    d = c.model_dump()
    assert d["same_word_fill"] == "skip" and d["suggestions_file"] is None
    assert d["document_check"] is True and d["near_tie_margin"] == 0.1


def test_suggestions_file_must_be_plain_name():
    for bad in ["a/b.csv", "..\\x.csv", "..", ".hidden.csv"]:
        with pytest.raises(ValidationError):
            SessionConfig(**_cfg(suggestions_file=bad))
    assert SessionConfig(**_cfg(suggestions_file="suggestions.csv")).suggestions_file == "suggestions.csv"


def test_quantile_and_margin_ranges():
    with pytest.raises(ValidationError):
        SessionConfig(**_cfg(check_unsure_quantile=1.5))
    with pytest.raises(ValidationError):
        SessionConfig(**_cfg(check_unsure_quantile=-0.1))
    with pytest.raises(ValidationError):
        SessionConfig(**_cfg(near_tie_margin=-0.1))
    with pytest.raises(ValidationError):
        SessionConfig(**_cfg(same_word_fill="show"))


def test_output_columns_flags():
    base = output_columns(["a"], ["UMLS"])
    assert FILLED_FROM_COL not in base and "_suggested_id" not in base
    assert FILLED_FROM_COL in output_columns(["a"], ["UMLS"], same_word=True)
    sug = output_columns(["a"], ["UMLS"], suggestion=True)
    assert all(c in sug for c in SUGGESTION_PROVENANCE_COLS)
    assert FILLED_FROM_COL not in sug


def test_suggestion_cols_are_frozen():
    assert SUGGESTION_PROVENANCE_COLS == ["_suggested_id", "_suggestion_source",
                                          "_ai_status", "_ai_pick"]
    assert all(c in FROZEN_PROVENANCE_COLS for c in SUGGESTION_PROVENANCE_COLS)


def test_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "SESSIONS_DIR", tmp_path)
    assert session.checks_path("s", 7) == tmp_path / "s" / "checks" / "7.csv"
    assert session.checks_path("s", None) == tmp_path / "s" / "checks" / "shared.csv"
    assert session.ai_answers_path("s") == tmp_path / "s" / "ai_answers.csv"
    assert session.suggestions_path("s", SessionConfig(**_cfg())) is None
    cfg = SessionConfig(**_cfg(suggestions_file="sug.csv"))
    assert session.suggestions_path("s", cfg) == tmp_path / "s" / "sug.csv"


def test_selfservice_cannot_set_new_fields():
    for f in NEW_FIELDS:
        assert f not in selfservice.ALLOWED_FIELDS
