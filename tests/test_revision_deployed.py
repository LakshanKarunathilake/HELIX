"""Each test guards an error that would silently change the "HELIX as deployed" row (E9)."""
import itertools
import random
from types import SimpleNamespace as C

import numpy as np
import pytest

from eval.revision import core, deployed


@pytest.fixture(scope="module")
def api():
    return deployed.api_functions()


def test_the_released_code_is_what_runs_on_the_server():
    assert deployed.used_code(deployed.REV) == deployed.used_code(deployed.DEPLOYED)
    assert "results.sort(key=lambda x: x['similarity_score'], reverse=True)" in deployed.used_code(deployed.REV)


def test_pick_best_keeps_the_returned_order_of_equal_scores_and_prefers_the_type_within_the_threshold(api):
    dense = [C(id="new", score=0.9, semantic_groups="CHEM"), C(id="old", score=0.9, semantic_groups="DISO"),
             C(id="near", score=0.885, semantic_groups="DISO"), C(id="far", score=0.85, semantic_groups="DISO")]
    assert api["_pick_best"](dense, [], "", 0.02).id == "new"              # stable sort: the server's order wins
    assert api["_pick_best"](dense, [], "DISO", 0.02).id == "old"
    assert api["_pick_best"](dense[:1] + dense[2:], [], "DISO", 0.02).id == "near"   # within 0.02, not only ties
    assert api["_pick_best"](dense[:1] + dense[3:], [], "DISO", 0.02).id == "new"    # 0.05 away: no preference
    assert api["_pick_best"](dense, [], "T047", 0.02).id == "new"          # a TUI never equals a group code
    assert api["_pick_best"](dense, [], "Disease", 0.02).id == "new"       # nor does BC5CDR's type name
    assert api["_pick_best"]([], [], "DISO", 0.02) is None                 # empty list: nothing pre-selected


def test_fuse_keeps_the_best_score_of_an_id_and_the_order_of_equal_scores(api):
    out = api["_fuse_candidates"]([C(id="b", score=0.5), C(id="a", score=0.5), C(id="b", score=0.7)], [])
    assert [(c.id, c.score) for c in out] == [("b", 0.7), ("a", 0.5)]


def graph_client():
    cuis = {"A": {"C1"}, "B": {"C2"}, "X": {"C3"}, "Y": {"C4"}, "D1": {"C5"}, "D2": {"C6"}, "S": {"C1"}}
    rel = {"C1": {"C3"}, "C3": {"C1"}, "C5": {"C6"}, "C6": {"C5"}, "C2": {"C4"}, "C4": {"C2"}}
    return deployed.OfflineGraph(cuis, rel)


def test_offline_edges_link_through_id_parts_but_never_a_concept_to_itself():
    g = graph_client()
    assert g._edges_among(["A", "X", "B"]) == [("A", "X")]
    assert g._edges_among(["D1|D2", "D2"]) == []                          # shares the part D2: same concept
    assert g._edges_among(["D1|Q", "D2"]) == [("D1|Q", "D2")]             # linked through the part D1
    assert g._edges_among(["A", "S"]) == []                               # same CUI is not a relation


def test_graph_rule_breaks_a_tie_only_with_strictly_more_support_and_ignores_same_text_anchors():
    g = graph_client()
    tie = [("B", 0.95), ("A", 0.95)]
    res = g.optimize_selection([(0, tie), (1, [("X", 0.99)])], fixed={}, labels={0: "cold", 1: "fever"})
    assert res["selections"]["0"] == "A"                                  # A is linked to anchor X
    res = g.optimize_selection([(0, tie), (1, [("X", 0.99)])], fixed={}, labels={0: "cold", 1: "Cold"})
    assert res["selections"]["0"] == "B"                                  # same text: no anchor, order stays
    res = g.optimize_selection([(0, [("B", 0.95), ("A", 0.95)]), (1, [("Q", 0.99)])], fixed={}, labels={})
    assert res["selections"]["0"] == "B"                                  # no evidence: the returned order decides
    res = g.optimize_selection([(0, [("B", 0.95), ("A", 0.90)])], fixed={2: "X"}, labels={})
    assert res["selections"]["0"] == "B"                                  # 0.95 >= pin 0.90 and no tie: pinned
    res = g.optimize_selection([(0, [("B", 0.85), ("A", 0.84)])], fixed={2: "X"}, labels={})
    assert res["selections"]["0"] == "A"                                  # near tie below the pin, saved anchor


def brute_force(cands, groups, etype, gold, api):
    """Average of _pick_best itself over every order of every tie."""
    ties = core.tie_groups(cands)
    total = n = 0
    for orders in itertools.product(*(itertools.permutations(g) for g in ties)):
        dense = [C(id=c, score=s, semantic_groups=groups.get(c, "")) for g in orders for c, s in g]
        total += core.correct(api["_pick_best"](dense, [], etype, 0.02).id, gold)
        n += 1
    return total / n


def test_expected_group_pick_equals_the_average_over_all_tie_orders(api):
    cands = [("a", 0.9), ("b", 0.9), ("c", 0.9), ("d", 0.89), ("e", 0.89), ("f", 0.5)]
    groups = {"a": "CHEM", "b": "DISO", "c": "DISO|CHEM", "d": "DISO", "e": "ANAT"}
    for etype, gold in [("DISO", {"b"}), ("DISO", {"d"}), ("ANAT", {"e"}), ("PHYS", {"a"}), ("", {"c"})]:
        assert deployed.expected_group_pick(cands, groups, etype, gold) == pytest.approx(
            brute_force(cands, groups, etype, gold, api))
    assert deployed.expected_group_pick([], groups, "DISO", {"a"}) == 0.0


def test_shuffle_only_reorders_inside_ties_and_degree_puts_the_largest_first():
    cands = [("a", 0.9), ("b", 0.9), ("c", 0.9), ("d", 0.8), ("e", 0.8), ("f", 0.7)]
    seen = set()
    for s in range(50):
        out = deployed.shuffled(cands, random.Random(s))
        assert sorted(out) == sorted(cands) and [x[1] for x in out] == [x[1] for x in cands]
        seen.add(out[0][0])
    assert seen == {"a", "b", "c"}
    deg = {"a": 1, "b": 5, "c": 5, "e": 9}
    firsts = {deployed.shuffled(cands, random.Random(s), lambda c: deg.get(c, 0))[0][0] for s in range(50)}
    assert firsts == {"b", "c"} and deployed.shuffled(cands, random.Random(0), lambda c: deg.get(c, 0))[3][0] == "e"


def test_offline_search_runs_the_released_server_code_names_not_concepts():
    faiss = pytest.importorskip("faiss")
    deployed.bind_searcher(faiss)
    v = np.eye(4, dtype=np.float32)
    names = np.vstack([v[0], v[0], v[0], v[1] * 0.6 + v[2] * 0.8, v[3]]).astype(np.float32)
    meta = [{"entity_id": e, "semantic_groups": g} for e, g in
            [("C1", "DISO"), ("C2", "CHEM"), ("C1", "DISO"), ("C3", ""), ("C4", "")]]
    index = faiss.IndexFlatIP(4)
    index.add(names)
    s = deployed.Searcher(index, meta, {"max_length": 25}, {"q": v[0] * 2})
    out = s.search("q", k=3, return_scores=True)
    # three names (two of them C1) give two concepts, best name each, score order kept
    assert [r["entity_id"] for r in out][:2] in (["C1", "C2"], ["C2", "C1"]) and len(out) == 2
    assert all(r["similarity_score"] == pytest.approx(1.0) for r in out)


def test_scoring_counts_an_empty_list_as_wrong():
    rows = [{"id": "m1", "doc": "d", "gold": {"G"}}, {"id": "m2", "doc": "d", "gold": {"G"}}]
    assert deployed.scored(rows, {"m1": "G", "m2": None}, "gold") == {"m1": 1.0, "m2": 0.0}
    assert deployed.accuracy(rows, {"m1": 1.0, "m2": 0.0})["acc"] == 50.0
