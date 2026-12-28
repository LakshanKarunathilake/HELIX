"""Each test guards an error that could silently change a number in the inventory."""
import numpy as np
import pytest

from eval.revision import inventory as inv


def test_norm_drops_case_and_punctuation():
    assert inv.norm("Alpha-1  Antitrypsin (A1AT)") == "alpha 1 antitrypsin a1at"


def test_ambiguity_bins_have_no_gaps():
    got = [inv.amb_bin(x) for x in (0, 1, 2, 3, 5, 6, 10, 11, 400)]
    assert got == ["0", "1", "2", "3-5", "3-5", "6-10", "6-10", ">10", ">10"]


def test_name_stats_counts_names_strings_and_sharing():
    entries = [("C1", "Cold"), ("C1", "cold!"), ("C1", "Common cold"), ("C2", "cold"), ("C3", "Flu")]
    s = inv.name_stats(entries)
    assert (s["concepts"], s["names"], s["distinct_strings"]) == (3, 5, 3)
    assert s["names_per_concept"]["max"] == 3 and s["one_name_share"] == pytest.approx(200 / 3)
    # "cold" is the name of C1 and C2; "common cold" and "flu" belong to one concept
    assert s["shared_string_share"] == pytest.approx(100 / 3)


def test_ambiguity_counts_concepts_not_names():
    s2c = {"cold": {"C1", "C2"}, "flu": {"C3"}}
    rows = [{"text": "Cold", "query": "flu", "gold": {"C2"}, "gold_old": {"C2"}},
            {"text": "Fever", "query": "Fever", "gold": {"C9"}, "gold_old": {"C9"}}]
    t = inv.ambiguity(rows, s2c, "text")
    assert t["bins"] == {"0": 50.0, "1": 0.0, "2": 50.0, "3-5": 0.0, "6-10": 0.0, ">10": 0.0}
    assert t["gold_has_exact_name"] == 50.0
    q = inv.ambiguity(rows, s2c, "query")
    assert q["bins"]["1"] == 50.0 and q["gold_has_exact_name"] == 0.0     # flu is a name of C3, not of the gold C2


def test_composite_ids_match_through_their_parts():
    s2c = {"x": {"D1|D2"}}
    rows = [{"text": "x", "query": "x", "gold": {"D2"}, "gold_old": {"D2"}}]
    assert inv.ambiguity(rows, s2c, "text")["gold_has_exact_name"] == 100.0


def test_unseen_uses_old_or_new_ids_and_wordings():
    train = [{"gold": {"OLD", "NEW"}, "text": "Cold"}]
    rows = [{"gold": {"NEW"}, "text": "cold."}, {"gold": {"OLD"}, "text": "flu"}, {"gold": {"Z"}, "text": "Cold"}]
    u = inv.unseen(train, rows)
    assert u["concept_not_in_train"] == pytest.approx(100 / 3)
    assert u["wording_not_in_train"] == pytest.approx(100 / 3)


def test_updated_concepts_replace_the_old_id():
    rows = [{"gold_old": {"OLD", "A"}}, {"gold_old": {"A"}}]
    assert inv.concepts(rows, {"OLD": {"NEW"}}) == {"NEW", "A"}
    assert inv.concepts(rows, {}) == {"OLD", "A"}


def test_links_are_undirected_distinct_and_without_self_loops():
    # 1-2 stored both ways and under two relation types, 2-3 once, 4-4 is a self loop
    a = np.array([1, 2, 2, 3, 4]); b = np.array([2, 1, 3, 2, 4]); r = np.array([0, 1, 0, 0, 0])
    s = inv.link_stats(a, b, r, ["RO", "SY"])
    assert s["distinct_links"] == 2 and s["linked_concepts"] == 3 and s["self_loops_dropped"] == 1
    assert s["links_per_relation"] == {"RO": 2, "SY": 1}
    assert s["largest_component_share"] == 100.0 and s["components"] == 1
    assert s["degree"]["max"] == 2 and s["degree"]["median"] == 1


def test_components_are_found():
    a = np.array([1, 3, 5]); b = np.array([2, 4, 6])
    s = inv.link_stats(a, b, np.zeros(3, int), ["RO"])
    assert s["components"] == 3 and s["largest_component_share"] == pytest.approx(100 / 3)


def test_induced_subgraph_and_degree_in_whole_graph_differ():
    a = np.array([1, 2, 1]); b = np.array([2, 3, 9]); r = np.zeros(3, int)
    s = inv.mesh_view({1, 2, 3, 4}, a, b, r, ["RO"], concepts={"m1": {1}, "m2": {2}, "m3": {3}, "m4": {4}})
    assert s["induced"]["distinct_links"] == 2                    # 1-2 and 2-3; 1-9 leaves the set
    assert s["links_touching"] == 3
    assert s["concepts_with_no_link_any"] == pytest.approx(25.0)  # only 4
    assert s["degree_in_umls"]["max"] == 2                        # 1 has neighbours 2 and 9; 2 has 1 and 3


def test_each_index_concept_is_counted_once_however_many_names_it_has():
    deg = np.zeros(10, np.int64); deg[2] = 5
    got = inv.indexed_degrees(["C0000001", "C0000001", "C0000002"], deg)   # one entry per name in the metadata
    assert got.tolist() == [0, 5]


def test_exact_name_of_an_updated_gold_is_found_only_with_updated_ids():
    s2c = {"x": {"NEW"}}
    rows = [{"text": "x", "query": "x", "gold": {"OLD", "NEW"}, "gold_old": {"OLD"}}]
    a = inv.ambiguity(rows, s2c, "text")
    assert (a["gold_has_exact_name"], a["gold_has_exact_name_old_ids"]) == (100.0, 0.0)
