import pytest

from eltool.graph_client import Neo4jGraphClient
from eval.debate.analyze import (analyze_track, bootstrap, call_costs, correct, ece,
                                 exact_type_picks, holm, latex_table, mcnemar_p, rule_picks,
                                 sign_flip_p)
from eval.debate.data import Snapshot


def cand(cid, score):
    return {"id": cid, "label": cid, "aliases": [], "types": "", "definition": "", "score": score}


def snapshot():
    mentions = [
        {"id": "a", "doc": "d", "text": "alpha", "expanded": None,
         "cands": [cand("A1", 1.0), cand("A2", 1.0)]},
        {"id": "b", "doc": "d", "text": "beta", "expanded": None, "cands": [cand("B1", 1.0)]},
        {"id": "c", "doc": "e", "text": "gamma", "expanded": None, "cands": [cand("G1", 0.5)]},
    ]
    docs = [{"doc": "d", "relations": [["A2", "B1", ["RO"]]]}, {"doc": "e", "relations": []}]
    return Snapshot(mentions, docs)


GOLD = {"a": {"A2"}, "b": {"B1"}, "c": {"Z"}}


def test_any_part_of_a_composite_id_counts_and_nil_never_does():
    assert correct("OMIM1|D2", {"D2"}) and not correct("NIL", {"D2"}) and not correct("D3", {"D2"})


def test_exact_mcnemar_matches_known_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_p(10, 2) == pytest.approx(0.03857421875)
    assert mcnemar_p(3, 3) == 1.0


def test_sign_flip_test_counts_documents_not_mentions():
    assert sign_flip_p({"d": [1] * 40}) == 1.0                   # one document proves nothing
    assert sign_flip_p({f"d{i}": [1] for i in range(5)}) == pytest.approx(0.0625)
    assert sign_flip_p({"a": [1, 1], "b": [-1, -1], "c": [0]}) == 1.0
    assert sign_flip_p({}) == 1.0
    many = {f"d{i}": [1, 1] for i in range(200)}
    assert sign_flip_p(many) < 1e-50


def test_exact_type_baseline_prefers_the_given_type():
    def typed(cid, *names):
        return {**cand(cid, 1.0), "type_names": list(names)}

    snap = Snapshot([{"id": "x", "doc": "d", "text": "t", "type": "Cell",
                      "cands": [typed("A", "Cell Component"), typed("B", "Cell")]}], [])
    assert exact_type_picks(snap) == {"x": "B"}


def test_holm_is_monotone_and_capped():
    assert holm({"x": 0.01, "y": 0.04, "z": 0.03}) == pytest.approx(
        {"x": 0.03, "z": 0.06, "y": 0.06})


def test_bootstrap_resamples_documents_and_is_seeded():
    diffs = {"d1": [1, 1, 0], "d2": [0, 0], "d3": [-1]}
    first = bootstrap(diffs, seed=3, draws=500)
    assert first == bootstrap(diffs, seed=3, draws=500)
    assert first[0] <= 100 * 1 / 6 <= first[1]


def test_calibration_error():
    assert ece([(0.95, True)] * 19 + [(0.95, False)]) == pytest.approx(0.0, abs=1e-9)
    assert ece([(0.9, False), (0.9, False)]) == pytest.approx(0.9)


def test_the_rule_baseline_is_the_tools_rule():
    picks = rule_picks(snapshot())
    assert picks == {"a": "A2", "b": "B1", "c": "G1"}

    class Edges:
        def _edges_among(self, ids):
            return [("A2", "B1")]

    tool = Neo4jGraphClient.optimize_selection(
        Edges(), [(0, [("A1", 1.0), ("A2", 1.0)]), (1, [("B1", 1.0)])],
        labels={0: "alpha", 1: "beta"})
    assert tool["selections"] == {"0": "A2", "1": "B1"}


def record(mid, method, answer, basis="single", calls=(), **extra):
    return {"id": mid, "method": method, "answer": answer, "basis": basis, "confidence": 0.9,
            "calls": list(calls), **extra}


def decisions():
    out = []
    for mid, vote, debate in (("a", "A1", "A2"), ("b", "B1", "B1"), ("c", "G1", "NIL")):
        out.append(record(mid, "same-views:g1:vote", vote, "vote", ["k1"]))
        basis = "agreed" if mid == "b" else "judge_proposed"
        trace = {"start": {"V1": vote, "V2": debate}, "rounds": []}
        if mid != "b":
            trace["judge"] = debate
        out.append(record(mid, "same-views:g1:debate", debate, basis, ["k1", "k2"], trace=trace))
    out.append(record("a", "graph:V1", "A2", before="A1", calls=["k1", "k2"]))
    out.append(record("a", "single:V1", "A1", calls=["k1"]))
    return out


CALLS = {"k1": {"prompt_tokens": 100, "completion_tokens": 10, "latency_s": 2.0},
         "k2": {"prompt_tokens": 200, "completion_tokens": 20, "latency_s": 4.0}}


def test_track_report_scores_compares_and_describes():
    r = analyze_track(snapshot(), GOLD, decisions(), CALLS, seed=1)
    debate = r["methods"]["same-views:g1:debate"]
    assert debate["n"] == 3 and debate["acc1"] == pytest.approx(66.67, abs=0.01)
    assert debate["n_reachable"] == 2 and debate["acc1_reachable"] == 100.0
    assert debate["nil_share"] == pytest.approx(33.33, abs=0.01)
    assert debate["nil_on_unreachable"] == 100.0
    assert debate["calls_per_mention"] == 2.0 and debate["tokens_per_mention"] == 330
    assert r["methods"]["search"]["acc1"] == pytest.approx(33.33, abs=0.01)
    primary = r["comparisons"]["primary"]
    assert (primary["n"], primary["fixed"], primary["broke"]) == (3, 1, 0)
    assert r["debate"]["same-views:g1:debate"]["judged"] == 2
    assert r["debate"]["same-views:g1:debate"]["agreed_at_start"] == 1
    assert r["graph"]["graph:V1"] == {"reviewed": 1, "changed": 1, "fixed": 1, "broke": 0,
                                      "correct": 1, "rule_correct": 1}
    assert r["population"] == 3 and r["methods"]["graph:V1"]["partial"]
    assert primary["documents"] == 2 and primary["distinct_texts"] == 3
    assert r["primary_if_losses_count_against_debate"]["lost_by_debate"] == 0
    assert r["missing"]["graph:V1"] == 2


def test_paired_comparisons_use_only_shared_mentions():
    rows = [d for d in decisions()
            if not (d["method"] == "same-views:g1:vote" and d["id"] == "a")]
    r = analyze_track(snapshot(), GOLD, rows, CALLS, seed=1)
    assert r["comparisons"]["primary"]["n"] == 2 and r["comparisons"]["primary"]["fixed"] == 0
    assert r["methods"]["same-views:g1:debate"]["n"] == 2     # held to the primary pair
    assert r["comparisons"]["rule_vs_search"]["n"] == 2       # every comparison, one population
    assert r["population"] == 2 and r["debate"]["same-views:g1:debate"]["n"] == 2


def test_an_incomplete_test_run_is_marked():
    rows = [d for d in decisions()
            if not (d["method"] == "same-views:g1:vote" and d["id"] == "a")]
    r = analyze_track(snapshot(), GOLD, rows, CALLS, seed=1)
    assert "INCOMPLETE" in latex_table({"medmentions": r}, "test", {"medmentions": 1.0})


def test_the_call_log_is_reduced_to_what_scoring_needs(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text('{"key": "k", "answer": null, "error": "x", "user": "long"}\n'
                   '{"key": "k", "answer": {"id": "A"}, "error": null, "user": "long", '
                   '"prompt_tokens": 3, "completion_tokens": 2, "latency_s": 1.5}\n')
    calls, failed = call_costs(log)
    assert failed == 1
    assert calls == {"k": {"prompt_tokens": 3, "completion_tokens": 2, "latency_s": 1.5}}


def test_table_marks_development_results():
    r = analyze_track(snapshot(), GOLD, decisions(), CALLS, seed=1)
    tex = latex_table({"medmentions": r}, split="dev", holm_p={"medmentions": 0.5})
    assert "development set" in tex and "tab:debate" in tex and "66.7" in tex
