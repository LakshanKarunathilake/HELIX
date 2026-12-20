"""Scoring the pilot study.

The headline measure is *paired*: for each condition, the retrieval baseline and
the human's final answer are computed over the same mentions, so document
difficulty cancels. Comparing raw per-condition accuracy would instead be
swamped by which documents landed in which block (per-document Acc@1 sd is
~18 points, and each condition has only two documents).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from eval.analyze_study import cohen_kappa, compare_human_ai, summarise, summarise_review


def row(uid, cond, gold, pred, top1, method="user_confirm", ms="5000", rank="1"):
    return {
        "mention_uid": uid, "_condition": cond, "gold_cui": gold, "umls": pred,
        "_top1_id": top1, "_method": method, "_elapsed_ms": ms,
        "_selected_rank": rank, "_revisions": "0",
    }


def test_baseline_comes_from_the_retrieved_top1_not_the_human_answer():
    df = pd.DataFrame([
        row("m1", "C2", gold="C1", pred="C1", top1="C1"),   # baseline right
        row("m2", "C2", gold="C2", pred="C2", top1="C9"),   # baseline wrong
    ])

    s = summarise(df, kb_col="umls")["C2"]

    assert s["baseline_acc1"] == pytest.approx(50.0)


def test_human_accuracy_is_measured_on_the_same_mentions():
    df = pd.DataFrame([
        row("m1", "C2", gold="C1", pred="C1", top1="C1"),
        row("m2", "C2", gold="C2", pred="C2", top1="C9"),   # human fixed it
    ])

    s = summarise(df, kb_col="umls")["C2"]

    assert s["human_acc1"] == pytest.approx(100.0)
    assert s["delta"] == pytest.approx(50.0)


def test_a_human_who_breaks_a_correct_suggestion_shows_a_negative_delta():
    """This is the automation-bias question R3 raised — it must be visible."""
    df = pd.DataFrame([
        row("m1", "C3", gold="C1", pred="C9", top1="C1"),   # was right, made wrong
        row("m2", "C3", gold="C2", pred="C2", top1="C2"),
    ])

    s = summarise(df, kb_col="umls")["C3"]

    assert s["baseline_acc1"] == pytest.approx(100.0)
    assert s["human_acc1"] == pytest.approx(50.0)
    assert s["delta"] == pytest.approx(-50.0)


def test_multi_valued_gold_matches_on_any_component():
    df = pd.DataFrame([row("m1", "C1", gold="C1|C2", pred="C2", top1="C2")])

    assert summarise(df, kb_col="umls")["C1"]["human_acc1"] == pytest.approx(100.0)


def test_composite_ids_match_on_any_component():
    """KB dictionary SourceIDs can be composite, e.g. '601367|D002544'."""
    df = pd.DataFrame([row("m1", "C1", gold="D002544", pred="601367|D002544", top1="X")])

    assert summarise(df, kb_col="umls")["C1"]["human_acc1"] == pytest.approx(100.0)


def test_unannotated_rows_are_excluded():
    df = pd.DataFrame([
        row("m1", "C1", gold="C1", pred="C1", top1="C1"),
        row("m2", "C1", gold="C2", pred="", top1="C2", method="", ms="", rank=""),
    ])

    assert summarise(df, kb_col="umls")["C1"]["n"] == 1


def test_method_mix_and_timing_are_reported():
    df = pd.DataFrame([
        row("m1", "C2", gold="C1", pred="C1", top1="C1", method="auto_accept", ms="4000"),
        row("m2", "C2", gold="C2", pred="C7", top1="C2", method="user_override", ms="12000"),
    ])

    s = summarise(df, kb_col="umls")["C2"]

    assert s["methods"]["auto_accept"] == 1
    assert s["methods"]["user_override"] == 1
    assert s["median_secs"] == pytest.approx(8.0)


def test_contaminated_rows_are_excluded_from_the_headline_numbers():
    """A row annotated with gold on screen cannot count toward accuracy."""
    clean = row("m1", "C2", gold="C1", pred="C1", top1="C9")
    dirty = row("m2", "C2", gold="C2", pred="C2", top1="C9")
    dirty["_debug_gold_shown"] = "1"
    clean["_debug_gold_shown"] = "0"

    s = summarise(pd.DataFrame([clean, dirty]), kb_col="umls")["C2"]

    assert s["n"] == 1
    assert s["excluded_debug"] == 1


def test_missing_debug_column_is_treated_as_clean():
    """Sessions predating the flag have no such column."""
    s = summarise(pd.DataFrame([row("m1", "C1", gold="C1", pred="C1", top1="C1")]),
                  kb_col="umls")["C1"]

    assert s["n"] == 1 and s["excluded_debug"] == 0


def test_feedback_breakdown_reports_accuracy_per_hint_and_confidence():
    df = pd.DataFrame([
        {**row("m1", "C3", gold="C1", pred="C1", top1="C1"),
         "_hint": "definition", "_confidence": "sure", "_panels": "definition;graph"},
        {**row("m2", "C3", gold="C2", pred="C9", top1="C9"),
         "_hint": "guess", "_confidence": "unsure", "_panels": "none"},
        {**row("m3", "C3", gold="C3", pred="C3", top1="C9"),
         "_hint": "definition", "_confidence": "unsure", "_panels": "graph"},
        {**row("m4", "C3", gold="C4", pred="C4", top1="C4"),
         "_hint": "", "_confidence": "", "_panels": ""},
    ])

    s = summarise(df, kb_col="umls")["C3"]

    assert s["feedback_missing"] == 1
    assert s["by_hint"]["definition"] == {"n": 2, "human_acc1": pytest.approx(100.0)}
    assert s["by_hint"]["guess"]["human_acc1"] == pytest.approx(0.0)
    assert s["by_confidence"]["unsure"] == {"n": 2, "human_acc1": pytest.approx(50.0)}
    assert s["panels_opened"] == {"definition": 1, "graph": 2}


def test_sessions_without_feedback_have_no_feedback_keys():
    df = pd.DataFrame([row("m1", "C2", gold="C1", pred="C1", top1="C1")])
    assert "by_hint" not in summarise(df, kb_col="umls")["C2"]


# --- Human vs AI ----------------------------------------------------------

def arow(uid, cond, gold, pred, top1="X", **extra):
    r = row(uid, cond, gold, pred, top1)
    r.update(extra)
    return r


def _pair():
    human = pd.DataFrame([
        arow("m1", "C2", "G1", "G1", "G1", _hint="a", _confidence="sure"),
        arow("m2", "C2", "G2", "G2", "G9", _hint="b", _confidence="unsure"),
        arow("m3", "C2", "G3", "G9", "G3", _hint="a", _confidence="sure"),
        arow("m4", "C2", "G4", "G4", "G4", _hint="a", _confidence="sure"),
    ])
    ai = pd.DataFrame([
        arow("m1", "C2", "G1", "G1", "G1", _hint="a", _confidence="sure"),
        arow("m2", "C2", "G2", "G9", "G9", _hint="b", _confidence="unsure"),
        arow("m3", "C2", "G3", "G3", "G3", _hint="b", _confidence="sure"),
        arow("m4", "C2", "G4", "G4", "G4", _hint="a", _confidence="fairly_sure"),
    ])
    return human, ai


def test_kappa_identical_is_one():
    assert cohen_kappa(["x", "y", "x"], ["x", "y", "x"]) == pytest.approx(1.0)


def test_kappa_known_value():
    assert cohen_kappa(["x", "x", "y", "y"], ["x", "y", "y", "y"]) == pytest.approx(0.5)


def test_compare_counts_ai_only_and_human_only_right():
    human, ai = _pair()

    s = compare_human_ai(human, ai, "umls")["C2"]

    assert s["n"] == 4
    assert s["human_acc1"] == pytest.approx(75.0)
    assert s["ai_acc1"] == pytest.approx(75.0)
    assert s["ai_only_right"] == 1       # m3
    assert s["human_only_right"] == 1    # m2
    assert s["agreement"] == pytest.approx(50.0)   # m1, m4
    assert s["retrieval_acc1"] == pytest.approx(75.0)
    assert s["ai_missing"] == 0
    assert s["hint_kappa"] is not None
    assert s["human_by_confidence"]["sure"] == {"n": 3, "acc1": pytest.approx(200 / 3)}
    assert s["ai_by_confidence"]["fairly_sure"] == {"n": 1, "acc1": pytest.approx(100.0)}


def test_compare_joins_on_mention_uid_not_row_order():
    human, ai = _pair()
    base = compare_human_ai(human, ai, "umls")
    shuffled = ai.iloc[[3, 1, 0, 2]].reset_index(drop=True)

    assert compare_human_ai(human, shuffled, "umls") == base


def test_ai_rows_still_failing_are_excluded_and_counted():
    human, ai = _pair()
    ai.loc[ai["mention_uid"] == "m2", ["umls", "_llm_error"]] = ["", "HTTP 500"]
    ai = ai[ai["mention_uid"] != "m4"]                  # not yet run

    s = compare_human_ai(human, ai, "umls")["C2"]

    assert s["n"] == 2
    assert s["ai_missing"] == 2
    assert s["human_only_right"] == 0


# --- Mode C: review queue ---------------------------------------------------

def rrow(uid, route, gold, pred, llm_id, method="user_confirm", ms="10000"):
    """A review-session row. Auto rows were written by the LLM, not a human."""
    if route == "auto":
        method, ms = "llm_auto", ""
    return {"mention_uid": uid, "_route": route, "gold_cui": gold, "umls": pred,
            "_llm_id": llm_id, "_method": method, "_elapsed_ms": ms}


def _review_df():
    return pd.DataFrame([
        rrow("m1", "auto", "G1", "G1", "G1"),                      # auto right
        rrow("m2", "auto", "G2", "G9", "G9"),                      # auto wrong
        rrow("m3", "auto", "G3", "G3", "G3"),                      # auto right
        rrow("m4", "auto", "G4", "G4", "G4"),                      # auto right
        rrow("m5", "review", "G5", "G5", "G8", ms="20000"),        # human fixed it
        rrow("m6", "review", "G6", "G0", "G0", ms="40000"),        # human kept a wrong pick
        rrow("m7", "spotcheck", "G7", "G7", "G7", ms="10000"),     # agrees with the AI
        rrow("m8", "spotcheck", "G8", "G8", "G5", ms="30000"),     # disagrees
        rrow("m9", "review", "G9", "", "G9", method="", ms=""),    # not yet reviewed
    ])


def test_review_summary_counts_routes():
    s = summarise_review(_review_df(), "umls")

    assert (s["n_auto"], s["n_review"], s["n_spotcheck"]) == (4, 3, 2)
    assert s["review_acc1"] == pytest.approx(50.0)           # m5 right, m6 wrong; m9 pending
    assert s["spotcheck_agreement"] == pytest.approx(50.0)   # m7 agrees, m8 does not


def test_auto_accuracy_uses_gold():
    s = summarise_review(_review_df(), "umls")

    assert s["auto_acc1"] == pytest.approx(75.0)


def test_minutes_saved_uses_median_human_time():
    s = summarise_review(_review_df(), "umls")

    # Human-saved queue rows took 20, 40, 10, 30 s -> median 25 s, total 100 s.
    assert s["human_minutes"] == pytest.approx(100 / 60)
    assert s["est_minutes_saved"] == pytest.approx(4 * 25 / 60)


def test_auto_accuracy_comes_from_the_preserved_ai_answer():
    df = _review_df()
    # m1 was auto-accepted (right). Even if its KB cell were ever edited (the
    # API now refuses human saves on auto rows), the AI's own answer in _llm_id
    # is what auto-accept quality measures.
    df.loc[df["mention_uid"] == "m1", ["umls", "_method", "_elapsed_ms"]] = ["G0", "user_override", "5000"]

    s = summarise_review(df, "umls")

    assert s["n_auto"] == 4                           # routing is unchanged
    assert s["auto_acc1"] == pytest.approx(75.0)      # m1, m3, m4 right; m2 wrong


def test_review_summary_tolerates_missing_optional_columns():
    df = _review_df().drop(columns=["_method", "_elapsed_ms", "_llm_id"])

    s = summarise_review(df, "umls")

    assert (s["n_auto"], s["n_review"], s["n_spotcheck"]) == (4, 3, 2)
    assert s["spotcheck_agreement"] == pytest.approx(0.0)
    assert s["human_minutes"] == pytest.approx(0.0)
    assert s["est_minutes_saved"] is None


def test_load_fills_columns_missing_from_some_sessions(tmp_path, monkeypatch):
    import eval.analyze_study as A
    for name, extra in (("p-1", {"_hint": "name_match"}), ("p-2", {})):
        sdir = tmp_path / "sessions" / name
        sdir.mkdir(parents=True)
        (sdir / "session.json").write_text('{"kbs": [{"name": "umls"}]}')
        pd.DataFrame([{"mention_uid": name, "umls": "C1", **extra}]).to_csv(
            sdir / "annotated.csv", index=False)
    gold = tmp_path / "gold.csv"
    pd.DataFrame({"mention_uid": ["p-1", "p-2"], "gold_cui": ["C1", "C1"]}).to_csv(gold, index=False)
    monkeypatch.setattr(A, "ROOT", tmp_path)
    monkeypatch.setattr(A, "GOLD_FILE", gold)

    df, kb = A.load("p")

    assert kb == "umls"
    assert list(df["_hint"]) == ["name_match", ""]


# ── same-word fills are counted apart from decisions ─────────────────────────

def _filled(uid, gold, pred, head="0"):
    r = row(uid, "C3", gold=gold, pred=pred, top1="", method="", ms="", rank="")
    r["_filled_from"] = head
    return r


def _person(uid, gold, pred, top1="X", **extra):
    r = row(uid, "C3", gold=gold, pred=pred, top1=top1)
    r["_filled_from"] = ""
    r.update(extra)
    return r


def test_filled_rows_are_left_out_of_every_decision_metric():
    df = pd.DataFrame([
        _person("m1", "D1", "D1"), _person("m2", "D2", "D9", _method="manual"),
        _filled("m3", "D1", "D1"), _filled("m4", "D2", "D9"),
    ])

    s = summarise(df, kb_col="umls")["C3"]

    assert s["n"] == 2
    assert s["filled"] == 2
    assert s["filled_acc1"] == pytest.approx(50.0)
    assert s["human_acc1"] == pytest.approx(50.0)
    assert s["methods"] == {"user_confirm": 1, "manual": 1}


def test_without_filled_column_filled_is_zero_and_numbers_are_unchanged():
    df = pd.DataFrame([row("m1", "C2", gold="C1", pred="C1", top1="C1"),
                       row("m2", "C2", gold="C2", pred="C2", top1="C9")])

    s = summarise(df, kb_col="umls")["C2"]

    assert s["n"] == 2 and s["filled"] == 0 and s["filled_acc1"] is None
    assert s["baseline_acc1"] == pytest.approx(50.0)
    assert s["suggestion_accepted"] is None


def test_suggestion_accepted_is_the_share_of_decisions_equal_to_the_suggestion():
    df = pd.DataFrame([
        _person("m1", "D1", "D1", _suggested_id="D1"),
        _person("m2", "D2", "D2", _suggested_id="D7"),
    ])

    assert summarise(df, kb_col="umls")["C3"]["suggestion_accepted"] == pytest.approx(50.0)


def test_suggestion_accepted_is_none_when_no_suggestion_was_recorded():
    df = pd.DataFrame([_person("m1", "D1", "D1", _suggested_id="")])

    assert summarise(df, kb_col="umls")["C3"]["suggestion_accepted"] is None


def test_a_condition_with_only_filled_rows_still_gets_an_entry():
    df = pd.DataFrame([_filled("m1", "D1", "D1"), _filled("m2", "D2", "D9")])

    s = summarise(df, kb_col="umls")["C3"]

    assert s["n"] == 0 and s["filled"] == 2
    assert s["filled_acc1"] == pytest.approx(50.0)
    assert s["human_acc1"] is None and s["methods"] == {}


def test_compare_leaves_out_filled_rows():
    human = pd.DataFrame([_person("m1", "D1", "D1"), _filled("m2", "D2", "D2")])
    ai = pd.DataFrame([
        arow("m1", "C3", "D1", "D1"),
        arow("m2", "C3", "D2", "D9"),
    ])

    s = compare_human_ai(human, ai, "umls")["C3"]

    assert s["n"] == 1
    assert s["ai_missing"] == 0
    assert s["human_acc1"] == pytest.approx(100.0)
    assert s["ai_only_right"] == 0 and s["human_only_right"] == 0
# -- what was stored since 2026-12-16: who decided, what was shown, where the time went ----------

def new_row(uid, cond, gold, pred, top1, method="user_confirm", **kw):
    shown = kw.pop("shown", [top1, "OTHER"])
    return {**row(uid, cond, gold, pred, top1, method=method), "_first_id": pred, "_auto_match_id": "",
            "_candidates": json.dumps([[c, 0.9] for c in shown]), "_search_ms": "500",
            "_docview_ms": "0", "_away_ms": "0", "_search_failed": "0", **kw}


def test_what_auto_match_fixed_is_not_credited_to_the_annotator():
    df = pd.DataFrame([
        new_row("m1", "C3", "G", "G", "T", method="graph_accept", _auto_match_id="G"),
        new_row("m2", "C3", "H", "H", "T", method="user_override", _auto_match_id="T"),
        new_row("m3", "C3", "T", "G", "T", method="graph_accept", _auto_match_id="G"),
    ])
    s = summarise(df, kb_col="umls")["C3"]
    assert (s["rescued"], s["rescued_by_graph"]) == (2, 1)
    assert (s["broken"], s["broken_by_graph"]) == (1, 1)


def test_rows_only_a_program_touched_are_reported_apart():
    df = pd.DataFrame([
        new_row("m1", "C3", "A", "A", "A"),
        new_row("m2", "C3", "B", "X", "B", method="auto_match", _auto_match_id="X", _elapsed_ms=""),
    ])
    s = summarise(df, kb_col="umls")["C3"]
    assert (s["n"], s["human_acc1"]) == (1, pytest.approx(100.0))
    assert (s["script_only"], s["n_final"], s["final_acc1"]) == (1, 2, pytest.approx(50.0))


def test_an_unreported_first_candidate_is_unknown_not_wrong():
    df = pd.DataFrame([
        new_row("m1", "C3", "A", "A", "A"),
        {**new_row("m2", "C3", "B", "NIL", ""), "_candidates": ""},       # never reported
        {**new_row("m3", "C3", "C", "NIL", ""), "_candidates": "[]"},     # the search found nothing
        {**new_row("m4", "C3", "D", "NIL", ""), "_candidates": "[]", "_search_failed": "1"},
    ])
    s = summarise(df, kb_col="umls")["C3"]
    assert (s["n"], s["unknown_top1"]) == (2, 2)
    assert s["baseline_acc1"] == pytest.approx(50.0)


def test_accuracy_is_split_by_whether_the_concept_was_offered():
    df = pd.DataFrame([
        new_row("m1", "C2", "A", "A", "A"),
        new_row("m2", "C2", "B", "X", "T", shown=["T", "B"]),
        new_row("m3", "C2", "C", "C", "T", shown=["T"]),
    ])
    s = summarise(df, kb_col="umls")["C2"]
    assert s["offered_share"] == pytest.approx(200 / 3)
    assert s["acc1_offered"] == pytest.approx(50.0)
    assert s["acc1_not_offered"] == pytest.approx(100.0)


def test_waiting_for_the_search_and_the_document_view_are_not_decision_time():
    df = pd.DataFrame([new_row("m1", "C3", "A", "A", "A", _elapsed_ms="65000", _search_ms="5000",
                               _docview_ms="50000", _away_ms="2000", _search_failed="1")])
    s = summarise(df, kb_col="umls")["C3"]
    assert (s["median_secs"], s["median_work_secs"]) == (pytest.approx(65.0), pytest.approx(10.0))
    assert (s["search_failed"], s["away_mins"]) == (1, pytest.approx(2 / 60))


def test_answers_changed_after_the_first_decision_are_counted():
    df = pd.DataFrame([new_row("m1", "C3", "A", "A", "A", _first_id="Z"), new_row("m2", "C3", "B", "B", "B")])
    assert summarise(df, kb_col="umls")["C3"]["changed_later"] == 1


def test_a_programs_rows_are_not_compared_with_the_ai_as_human():
    human = pd.DataFrame([new_row("m1", "C3", "A", "A", "A"), new_row("m2", "C3", "B", "B", "B", method="auto_match")])
    ai = pd.DataFrame([{"mention_uid": "m1", "umls": "A"}, {"mention_uid": "m2", "umls": "B"}])
    assert compare_human_ai(human, ai, "umls")["C3"]["n"] == 1


def _hosted(tmp_path, name, cond, layers):
    d = tmp_path / "sessions" / name
    (d / "annotations").mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"kbs": [{"name": "umls"}], "study_condition": cond}))
    for user, rows in layers.items():
        pd.DataFrame(rows).drop(columns=["gold_cui"]).to_csv(d / "annotations" / f"{user}.csv", index=False)


def test_the_hosted_servers_layers_are_read_one_per_annotator(tmp_path, monkeypatch):
    """User 8's answer has no method: only Auto-match ever left one blank, so it is not a
    human decision."""
    import eval.analyze_study as A
    gold = tmp_path / "gold.csv"
    pd.DataFrame({"mention_uid": ["m1"], "gold_cui": ["A"]}).to_csv(gold, index=False)
    monkeypatch.setattr(A, "GOLD_FILE", gold)
    _hosted(tmp_path, "p-1-c1", "C1", {7: [new_row("m1", "C1", "", "A", "A")]})
    _hosted(tmp_path, "p-1-c3", "C3", {8: [{**new_row("m1", "", "", "B", "A", method="")}],
                                      1: [new_row("m1", "C3", "", "A", "A")]})
    df, kb = A.load("p", tmp_path / "sessions", exclude_users=["1"])
    assert kb == "umls"
    assert df[["_session", "_user", "umls"]].values.tolist() == [["p-1-c1", "7", "A"], ["p-1-c3", "8", "B"]]
    assert df["_condition"].tolist() == ["C1", "C3"]      # an old blank is filled from the session
    assert A.coverage(df, "umls") == [
        {"session": "p-1-c1", "user": "7", "mentions": 1, "human": 1, "script_only": 0, "filled": 0},
        {"session": "p-1-c3", "user": "8", "mentions": 1, "human": 0, "script_only": 1, "filled": 0}]


def test_coverage_lists_same_word_fills_apart_from_program_rows():
    import eval.analyze_study as A
    rows = [{**new_row("m1", "C3", "", "A", "A"), "_filled_from": ""},
            {**new_row("m2", "C3", "", "A", "A", method=""), "_filled_from": "0"},   # a fill
            {**new_row("m3", "C3", "", "B", "A", method="auto_match"), "_filled_from": ""}]
    df = pd.DataFrame(rows).assign(_session="p-1-c3", _user="8")
    assert A.coverage(df, "umls") == [
        {"session": "p-1-c3", "user": "8", "mentions": 3, "human": 1, "script_only": 1, "filled": 1}]
