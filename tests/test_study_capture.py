"""What a study session stores for each decision (checked 2026-12-16).

The graph condition must not credit Auto-match to the annotator, a change made in the
document view is a human decision, and the signals needed to analyse a row (what was
shown, how long the search took, time away from the page) are kept with it.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import decisions, userdb
from eltool.graph_client import GraphSchema, Neo4jGraphClient
from eltool.provenance import classify_method

SHOWN = [{"id": "TOP", "score": 0.98}, {"id": "SECOND", "score": 0.97}, {"id": "GRAPH", "score": 0.97}]


def _make_session(root, name, **cfg_extra):
    sdir = root / name
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": ["cold", "flu", "virus"], "document_id": ["d1"] * 3,
                  "mention_uid": ["m0", "m1", "m2"]}).to_csv(inp, index=False)
    (sdir / "session.json").write_text(json.dumps({
        "session_name": name, "annotator": "ann", "input_path": str(inp), "delimiter": ",",
        "label_column": "entity_text", "doc_id_col": "document_id",
        "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}], **cfg_extra}))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    from api.main import app
    return TestClient(app)


def _saved(root, name):
    return pd.read_csv(root / name / "annotated.csv", dtype=str, keep_default_na=False)


def _save(client, name, idx, value, **signals):
    r = client.post(f"/api/sessions/{name}/rows/{idx}",
                    json={"annotations": {"UMLS": value}, **signals})
    assert r.status_code == 200, r.text


def _batch(client, name, updates):
    r = client.post(f"/api/sessions/{name}/rows/batch", json={"updates": updates})
    assert r.status_code == 200, r.text


def _auto_match(idx, value):
    return {"idx": idx, "annotations": {"UMLS": value}, "llm_used": "", "candidates": SHOWN}


# -- the label ------------------------------------------------------------------------------

def test_next_on_an_untouched_suggestion_is_not_the_countdown():
    kw = dict(selected="C1", top1_id="C1", user_interacted=False)
    assert classify_method(**kw, trigger="countdown") == "auto_accept"
    assert classify_method(**kw, trigger="next") == "user_accept"


def test_next_on_another_untouched_suggestion_is_an_accept_until_someone_has_decided():
    kw = dict(selected="C2", top1_id="C1", user_interacted=False, trigger="next")   # e.g. the LLM's
    assert classify_method(**kw) == "user_accept"
    assert classify_method(**kw, decided=True) == "user_override"


def test_the_graphs_pick_kept_by_the_annotator_is_not_an_override():
    kw = dict(top1_id="TOP", auto_match_id="GRAPH", trigger="next")
    assert classify_method(selected="GRAPH", user_interacted=False, **kw) == "graph_accept"
    assert classify_method(selected="GRAPH", user_interacted=True, **kw) == "graph_accept"
    assert classify_method(selected="SECOND", user_interacted=True, **kw) == "user_override"
    assert classify_method(selected="TOP", user_interacted=True, **kw) == "user_confirm"


def test_auto_match_that_kept_the_searchs_first_gets_no_credit():
    assert classify_method(selected="TOP", top1_id="TOP", user_interacted=False, trigger="next",
                           auto_match_id="TOP") == "user_accept"


# -- Auto-match -----------------------------------------------------------------------------

def test_an_auto_matched_row_nobody_opened_keeps_its_condition(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _batch(client, "c3", [_auto_match(0, "GRAPH"), _auto_match(1, "TOP")])
    row = _saved(tmp_path, "c3").loc[0]
    assert (row["UMLS"], row["_method"], row["_condition"]) == ("GRAPH", "auto_match", "C3")
    assert (row["_top1_id"], row["_selected_rank"], row["_auto_match_id"]) == ("TOP", "3", "GRAPH")
    assert json.loads(row["_candidates"]) == [["TOP", 0.98], ["SECOND", 0.97], ["GRAPH", 0.97]]
    assert row["_elapsed_ms"] == row["_first_id"] == row["_last_method"] == ""
    assert _saved(tmp_path, "c3").at[1, "_auto_match_id"] == "TOP"
    assert _saved(tmp_path, "c3").at[2, "_method"] == ""


def test_the_first_human_save_after_auto_match_is_the_frozen_decision(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _batch(client, "c3", [_auto_match(0, "GRAPH"), _auto_match(1, "GRAPH")])
    _save(client, "c3", 0, "GRAPH", elapsed_ms=1200, selected_rank=3, top1_id="TOP",
          user_interacted=False, trigger="next")
    _save(client, "c3", 1, "SECOND", elapsed_ms=9000, selected_rank=2, top1_id="TOP",
          user_interacted=True, trigger="next")
    df = _saved(tmp_path, "c3")
    assert df["_method"].tolist() == ["graph_accept", "user_override", ""]
    assert df["_auto_match_id"].tolist() == ["GRAPH", "GRAPH", ""]
    assert df["_elapsed_ms"].tolist()[:2] == ["1200", "9000"]
    assert df["_revisions"].tolist()[:2] == ["0", "0"]


def test_undoing_auto_match_leaves_the_row_as_never_decided(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _batch(client, "c3", [_auto_match(0, "GRAPH")])
    _batch(client, "c3", [{"idx": 0, "annotations": {"UMLS": ""}, "llm_used": ""}])
    row = _saved(tmp_path, "c3").loc[0]
    assert row["UMLS"] == ""
    assert [c for c in row.index if c.startswith("_") and row[c]] == []


def test_auto_match_never_rewrites_a_human_decisions_record(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _save(client, "c3", 0, "TOP", elapsed_ms=8000, selected_rank=1, top1_id="TOP",
          user_interacted=True, trigger="next")
    _batch(client, "c3", [_auto_match(0, "GRAPH")])
    row = _saved(tmp_path, "c3").loc[0]
    assert (row["_method"], row["_first_id"], row["_elapsed_ms"]) == ("user_confirm", "TOP", "8000")
    assert (row["UMLS"], row["_last_method"]) == ("GRAPH", "auto_match")


def test_optimize_returns_the_candidates_and_optimize_all_stamps_them(client, tmp_path, monkeypatch):
    import api.main as main
    cands = {"cold": [("C_TEMP", 1.0), ("C_DISEASE", 1.0)], "flu": [("C_FLU", 1.0)],
             "virus": [("C_VIRUS", 1.0)]}

    def graph_client(cfg, pool):
        gc = Neo4jGraphClient.__new__(Neo4jGraphClient)
        gc.schema = GraphSchema()
        gc._edges_among = lambda ids: [("C_DISEASE", "C_VIRUS")]
        return gc

    monkeypatch.setattr(main, "_retrieve_fused", lambda kb_cfg, label: [
        SimpleNamespace(id=c, score=s) for c, s in cands[label]])
    monkeypatch.setattr(main, "resolve_graph_client", graph_client)
    monkeypatch.setattr(main.metrics, "record_graph", lambda *a, **k: None)
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _make_session(tmp_path, "plain", enable_graph=True)

    r = client.post("/api/sessions/c3/graph/optimize", json={"idx": 0, "kb_name": "UMLS"}).json()
    assert r["selections"]["0"] == "C_DISEASE"
    assert r["retrieved"]["0"] == [{"id": "C_TEMP", "score": 1.0}, {"id": "C_DISEASE", "score": 1.0}]
    plain = client.post("/api/sessions/plain/graph/optimize", json={"idx": 0, "kb_name": "UMLS"})
    assert "retrieved" not in plain.json()

    assert client.post("/api/sessions/c3/graph/optimize-all").json()["mentions_written"] == 3
    df = _saved(tmp_path, "c3")
    assert df["_method"].tolist() == ["auto_match"] * 3
    assert df["_top1_id"].tolist() == ["C_TEMP", "C_FLU", "C_VIRUS"]
    assert df["_auto_match_id"].tolist() == ["C_DISEASE", "C_FLU", "C_VIRUS"]


def test_ordinary_sessions_gain_no_columns_from_auto_match(client, tmp_path):
    _make_session(tmp_path, "plain", enable_graph=True)
    _batch(client, "plain", [_auto_match(0, "GRAPH")])
    # `_filled_from` is the same-word fill's column (2.0.0): the session has a document
    # column, and filling is on by default. No study or provenance column appears.
    assert list(_saved(tmp_path, "plain").columns) == [
        "entity_text", "document_id", "mention_uid", "annotator", "llm_used", "UMLS",
        "_filled_from"]


def test_a_scripts_pick_is_not_a_human_decision(client, tmp_path):
    _make_session(tmp_path, "c2", study_condition="C2")
    _save(client, "c2", 0, "TOP", auto=True)
    assert _saved(tmp_path, "c2").at[0, "_method"] == "auto_annotate"
    _save(client, "c2", 0, "TOP", top1_id="TOP", selected_rank=1, elapsed_ms=2000,
          user_interacted=False, trigger="next")
    row = _saved(tmp_path, "c2").loc[0]
    assert (row["_method"], row["_revisions"], row["_first_id"]) == ("user_accept", "0", "TOP")


# -- the document view ----------------------------------------------------------------------

def test_a_change_in_the_document_view_is_a_human_decision(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _save(client, "c3", 0, "SECOND", elapsed_ms=4000, selected_rank=2, top1_id="TOP",
          user_interacted=True, trigger="document_view", candidates=SHOWN)
    row = _saved(tmp_path, "c3").loc[0]
    assert (row["_method"], row["_trigger"], row["_top1_id"]) == ("user_override", "document_view", "TOP")


def test_a_later_change_keeps_the_first_decision_and_names_the_last_one(client, tmp_path):
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    _save(client, "c3", 0, "TOP", elapsed_ms=8000, selected_rank=1, top1_id="TOP",
          user_interacted=True, trigger="next")
    _save(client, "c3", 0, "SECOND", elapsed_ms=4000, selected_rank=2, top1_id="TOP",
          user_interacted=True, trigger="document_view", candidates=SHOWN)
    row = _saved(tmp_path, "c3").loc[0]
    assert (row["_method"], row["_first_id"], row["_trigger"]) == ("user_confirm", "TOP", "next")
    assert (row["UMLS"], row["_last_method"], row["_revisions"]) == ("SECOND", "user_override", "1")


# -- what was on screen, and the time ---------------------------------------------------------

def test_candidates_and_timing_signals_are_stored_with_the_first_decision(client, tmp_path):
    _make_session(tmp_path, "c2", study_condition="C2")
    _save(client, "c2", 0, "TOP", elapsed_ms=8000, selected_rank=1, top1_id="TOP",
          user_interacted=True, trigger="next", candidates=SHOWN, search_ms=640,
          search_failed=False, away_ms=1500, document_view_ms=0)
    row = _saved(tmp_path, "c2").loc[0]
    assert json.loads(row["_candidates"])[0] == ["TOP", 0.98]
    assert [row[c] for c in ("_search_ms", "_search_failed", "_away_ms", "_docview_ms")] == \
        ["640", "0", "1500", "0"]
    assert row["_first_saved_at"].startswith("20") and row["_first_saved_at"].endswith("+00:00")


def test_a_search_that_returned_nothing_differs_from_one_not_reported(client, tmp_path):
    _make_session(tmp_path, "c2", study_condition="C2")
    _save(client, "c2", 0, "NIL", user_interacted=True, candidates=[], search_failed=True)
    _save(client, "c2", 1, "NIL", user_interacted=True)
    df = _saved(tmp_path, "c2")
    assert df["_candidates"].tolist()[:2] == ["[]", ""]
    assert df["_search_failed"].tolist()[:2] == ["1", ""]


def test_an_unknown_trigger_is_refused(client, tmp_path):
    _make_session(tmp_path, "c2", study_condition="C2")
    r = client.post("/api/sessions/c2/rows/0", json={"annotations": {"UMLS": "C1"}, "trigger": "magic"})
    assert r.status_code == 422


# -- accounts mode ----------------------------------------------------------------------------

def test_hosted_layers_and_log_agree_on_who_decided(auth_env, make_user, login_as):
    from api.main import app
    _make_session(auth_env, "c3", study_condition="C3", enable_graph=True)
    alice = make_user("alice@x.org", name="Alice")
    userdb.add_member("c3", alice.id)
    c = login_as(TestClient(app), alice)
    _batch(c, "c3", [_auto_match(0, "GRAPH")])
    _save(c, "c3", 0, "GRAPH", elapsed_ms=900, selected_rank=3, top1_id="TOP",
          user_interacted=False, trigger="next")
    layer = pd.read_csv(auth_env / "c3" / "annotations" / f"{alice.id}.csv", dtype=str,
                        keep_default_na=False)
    assert (layer.at[0, "_method"], layer.at[0, "_auto_match_id"]) == ("graph_accept", "GRAPH")
    assert [(d.actor, d.method, d.revision) for d in decisions.list_decisions("c3")] == [
        ("auto_match", "", None), ("human", "graph_accept", 0)]


# -- from the review of 2026-12-16 --------------------------------------------------------------

def test_keeping_any_untouched_suggestion_is_an_accept_never_an_override(client, tmp_path):
    """Auto-annotate's pick, or a pre-selection that is not the dense first, kept with Next."""
    _make_session(tmp_path, "c2", study_condition="C2")
    _save(client, "c2", 0, "SECOND", auto=True, candidates=SHOWN)
    untouched = dict(top1_id="TOP", selected_rank=2, user_interacted=False, trigger="next")
    _save(client, "c2", 0, "SECOND", **untouched)
    _save(client, "c2", 1, "SECOND", **untouched)
    assert _saved(tmp_path, "c2")["_method"].tolist()[:2] == ["user_accept"] * 2


def test_passing_an_answered_row_again_keeps_naming_the_choice(client, tmp_path):
    _make_session(tmp_path, "c2", study_condition="C2")
    _save(client, "c2", 0, "SECOND", top1_id="TOP", user_interacted=True, trigger="next")
    _save(client, "c2", 0, "SECOND", top1_id="TOP", user_interacted=False, trigger="next")
    row = _saved(tmp_path, "c2").loc[0]
    assert (row["_method"], row["_last_method"]) == ("user_override", "user_override")


def test_a_stored_list_stays_within_the_cell_limit(client, tmp_path):
    from eltool.store import MAX_CELL_CHARS
    _make_session(tmp_path, "c3", study_condition="C3", enable_graph=True)
    huge = [{"id": "TOP", "score": 1.0}] + [{"id": f"{i}" + "x" * 4000, "score": 0.5} for i in range(150)]
    _save(client, "c3", 0, "TOP", top1_id="TOP", user_interacted=True, trigger="next", candidates=huge)
    _batch(client, "c3", [{"idx": 1, "annotations": {"UMLS": "TOP"}, "candidates": huge}])
    for cell in _saved(tmp_path, "c3")["_candidates"].tolist()[:2]:
        assert len(cell) <= MAX_CELL_CHARS and json.loads(cell)[0] == ["TOP", 1.0]


def test_review_sessions_keep_their_file_layout(client, tmp_path):
    from eltool.store import PROVENANCE_COLS, STUDY_COLS
    _make_session(tmp_path, "rev", review_mode=True)
    _save(client, "rev", 0, "TOP", top1_id="TOP", user_interacted=True, trigger="next")
    cols = list(_saved(tmp_path, "rev").columns)
    start = cols.index("_method")
    assert cols[start:start + len(PROVENANCE_COLS)] == PROVENANCE_COLS == [
        "_method", "_elapsed_ms", "_selected_rank", "_top1_id", "_condition", "_revisions",
        "_debug_gold_shown"]
    # only 2.0.0's same-word column follows (the session has a document column)
    assert cols[start + len(PROVENANCE_COLS):] == ["_filled_from"]
    assert not set(cols) & set(STUDY_COLS)


def test_a_list_that_cannot_be_stored_at_all_is_unknown_not_empty():
    from eltool.store import format_candidates
    assert format_candidates([("x" * 4096, 1.0)]) == ""        # "[]" would mean: nothing found
    assert format_candidates([]) == "[]"
