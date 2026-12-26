"""Each test guards an error that could silently change a graph number in the paper."""
import itertools
from collections import Counter

import numpy as np
import pytest

from eval.revision import core, graph


def row(cands, gold=("G",), doc="d1", text="cold", expanded=None, mtype="T047", mid=None):
    return {"id": mid or f"{doc}:{text}", "doc": doc, "text": text, "expanded": expanded, "query": expanded or text,
            "type": mtype, "gold_old": set(gold), "gold": set(gold), "cands": cands}


KB = {"cuis": {"A": {"C1"}, "B": {"C2"}, "X": {"C3"}, "Y": {"C4"}, "AA": {"C1"}, "D1|D2": {"C5"}, "D2": {"C6"}},
      "rel": {"C1": {"C3": {"RO"}}, "C4": {"C2": {"RB"}}, "C5": {"C6": {"RN"}}}}


def test_graph_is_symmetric_and_never_links_a_concept_to_itself_or_a_shared_cui_or_id_part():
    adj = graph.concept_graph(KB)
    assert adj["A"] == {"X"} and adj["X"] == {"A", "AA"} and adj["B"] == {"Y"} and adj["Y"] == {"B"}
    assert "D2" not in adj.get("D1|D2", set())          # composite id shares the part D2
    assert "AA" not in adj["A"]                          # same CUI is the same concept


def test_anchors_leave_out_the_mention_itself_and_repeats_of_its_text_or_long_form():
    m = row([("A", 1.0), ("B", 1.0)], text="CF", expanded="cystic fibrosis", mid="m")
    same_text = row([("X", 1.0)], text="cf", mid="s1")                       # normalised text matches
    same_long = row([("X", 1.0)], text="Cystic fibrosis", mid="s2")          # matches the long form
    other = row([("Y", 0.9)], text="lung", mid="o")
    ctx = graph.Context([m, same_text, same_long, other])
    assert ctx.anchors(m) == {"Y"}


def test_soft_anchors_equal_enumeration_over_tie_orders():
    m = row([("A", 1.0)], text="m", mid="m")
    o1 = row([("X", 1.0), ("Y", 1.0)], text="o1", mid="o1")
    o2 = row([("X", 1.0), ("B", 1.0), ("Y", 1.0)], text="o2", mid="o2")
    o3 = row([("X", 1.0), ("Y", 1.0)], text="o1", mid="o3")   # repeated text: the same draw as o1
    o3["text"] = "o1 again"                                    # different surface, same query -> same order
    o3["query"] = "o1"
    ctx = graph.Context([m, o1, o2, o3])
    soft = ctx.soft_anchors(m)
    want = Counter()
    draws = list(itertools.product(["X", "Y"], ["X", "B", "Y"]))
    for a, b in draws:
        for c in {a, b}:
            want[c] += 1 / len(draws)
    assert soft == pytest.approx(dict(want))


def test_links_count_distinct_related_anchors_only():
    adj = {"A": {"X", "Y"}}
    assert graph.links("A", {"X", "Z"}, adj) == 1
    assert graph.links("A", {"X": 0.5, "Y": 0.25}, adj) == pytest.approx(0.75)
    assert graph.links("Q", {"X"}, adj) == 0


def test_other_document_partner_is_never_the_same_document_and_has_a_similar_size():
    rows = [row([("A", 1.0)], doc=f"d{d}", mid=f"d{d}:{i}") for d in range(57) for i in range(d % 13 + 1)]
    size = Counter(r["doc"] for r in rows)
    for seed in range(3):
        p = graph.partners(rows, seed)
        assert set(p) == set(size) and all(p[d] != d for d in p)
        assert max(abs(size[d] - size[p[d]]) for d in p) <= 3
    assert graph.partners(rows, 1) == graph.partners(rows, 1) != graph.partners(rows, 2)


def test_rewiring_keeps_every_degree_and_makes_no_loops_or_double_edges():
    rng = np.random.default_rng(0)
    adj = {}
    for a, b in rng.integers(0, 60, (200, 2)):
        if a != b:
            adj.setdefault(f"c{a}", set()).add(f"c{b}")
            adj.setdefault(f"c{b}", set()).add(f"c{a}")
    new, swaps = graph.rewire(adj, seed=1)
    assert {k: len(v) for k, v in new.items() if v} == {k: len(v) for k, v in adj.items()}
    assert all(k not in v and all(k in new[x] for x in v) for k, v in new.items())
    edges = sum(map(len, adj.values())) // 2
    assert swaps >= 10 * edges and new != adj


def test_conditional_logit_finds_the_useful_feature_and_ignores_noise():
    rng = np.random.default_rng(0)
    sets = []
    for _ in range(400):
        x = rng.normal(size=(4, 2))
        p = np.exp(2 * x[:, 0]) / np.exp(2 * x[:, 0]).sum()
        h = np.zeros(4, bool)
        h[rng.choice(4, p=p)] = True
        sets.append((x, h))
    w = graph.fit_logit(sets)
    assert 1.5 < w[0] < 2.6 and abs(w[1]) < 0.3


def test_pick_uses_the_neutral_order_only_for_remaining_ties():
    r = row([(c, 1.0) for c in "ABCDEF"] + [("Z", 0.5)])
    assert graph.pick(r, lambda c: c == "D") == "D"
    first = core.top(r, 1)[0][0]
    assert graph.pick(r, lambda c: 0) == first
    assert graph.pick(row([("A", 1.0), ("B", 0.9)]), lambda c: c == "B") == "A"   # no tie: first stays
    assert graph.pick(row([]), lambda c: 0) is None


def test_near_tie_rule_needs_strictly_more_links_and_respects_the_threshold():
    deg = {"A": 1, "B": 5, "C": 9, "D": 0}.get
    low = row([("A", 0.85), ("B", 0.84), ("C", 0.80)])
    assert graph.near_set(low) == ["A", "B"]                         # C is more than 0.02 below
    assert graph.near_tie_pick(low, {"A": 1, "B": 1}.get, deg) == "A"   # equal support: keep the first
    assert graph.near_tie_pick(low, {"A": 0, "B": 2}.get, deg) == "B"
    high = row([("A", 0.95), ("B", 0.945)])
    assert graph.near_set(high) == [] and graph.near_tie_pick(high, {"B": 9}.get, deg) == "A"
    tie = row([("A", 0.95), ("C", 0.95), ("B", 0.5)])
    assert graph.near_tie_pick(tie, {"A": 9}.get, deg) == "C"           # exact tie: degree decides
    two = row([("A", 0.85), ("B", 0.845), ("C", 0.845)])
    assert graph.near_tie_pick(two, {"B": 2, "C": 2}.get, deg) == "C"   # equal links: degree


def test_expected_accuracy_of_document_links_equals_the_rule_over_all_tie_orders():
    """Alg. 1 on an exact tie keeps the first unless another has strictly more links; averaged over all orders this is
    the 'document links, rest random' value used for the expected accuracy."""
    tied = ["A", "B", "G", "H"]
    support = {"A": 2, "B": 0, "G": 2, "H": 1}
    r = row([(c, 1.0) for c in tied], gold=("G",))
    hits = []
    for order in itertools.permutations(tied):
        best = max(order, key=lambda c: support[c])          # max keeps the earliest
        hits.append((best if support[best] > support[order[0]] else order[0]) == "G")
    assert core.expected_pick(r, support.get) == pytest.approx(sum(hits) / len(hits))
