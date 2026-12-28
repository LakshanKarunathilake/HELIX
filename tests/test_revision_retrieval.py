"""eval/revision/retrieval.py: expected MRR with ties, miss reasons, noisy types, dictionary samples."""
import itertools

import numpy as np
import pytest

from eval.revision import core
from eval.revision.retrieval import (REASONS, expected_rr, metrics, miss_reasons, noisy_types,
                                     sample_concepts)


def row(scores, good, gold=("G",)):
    """Candidates c0, c1, ... with the given scores; the ones in ``good`` are called G (correct)."""
    cands = [("G" if i in good else f"c{i}", s) for i, s in enumerate(scores)]
    return {"id": "m", "doc": "d", "query": "q", "type": "t", "cands": cands, "gold": set(gold), "gold_old": set(gold)}


def brute(r, k, fn):
    """Average of fn(order) over every order of the ties."""
    groups = core.tie_groups(r["cands"])
    vals = [fn([c for g in perm for c in g]) for perm in itertools.product(*(itertools.permutations(g) for g in groups))]
    return sum(vals) / len(vals)


def rr_of(order, k):
    for i, (c, _) in enumerate(order[:k]):
        if c == "G":
            return 1 / (i + 1)
    return 0.0


@pytest.mark.parametrize("scores,good", [
    ([0.9, 0.9, 0.9, 0.5], {2}),
    ([0.9, 0.9, 0.9, 0.9], {1, 3}),
    ([0.95, 0.9, 0.9, 0.9, 0.8], {3}),
    ([0.9] * 6, {5}),
    ([0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.9, 0.9, 0.9], {11}),   # tie across the cut at ten
    ([0.9, 0.8], set()),
])
def test_expected_rr_matches_every_tie_order(scores, good):
    r = row(scores, good)
    for k in (1, 3, 10):
        assert expected_rr(r, k) == pytest.approx(brute(r, k, lambda o: rr_of(o, k)))
        assert core.expected_hit(r, k) == pytest.approx(brute(r, k, lambda o: float(any(c == "G" for c, _ in o[:k]))))


def test_metrics_recall_is_monotone_and_acc_matches():
    rows = [row([0.9, 0.9, 0.8], {1}), row([0.9, 0.7], set()), row([0.9] + [0.5 - i / 100 for i in range(30)], {25})]
    m = metrics(rows)
    rec = [m["recall"][str(k)] for k in (1, 2, 3, 5, 10, 20, 50, 100)]
    assert rec == sorted(rec) and m["acc1"] == rec[0] and m["acc10"] == m["recall"]["10"]
    assert m["acc1"] == pytest.approx(100 * 0.5 / 3, abs=1e-3)
    assert m["tie_at_top"] == pytest.approx(100 / 3, abs=1e-3) and m["acc1_any_tied_counts"] == pytest.approx(100 / 3, abs=1e-3)
    assert m["n"] == 3 and m["documents"] == 1


def test_miss_reasons_fixed_order_and_sum():
    deep = row([0.9 - i / 100 for i in range(30)], {15})
    tie = row([0.99] * 2 + [0.9 - i / 100 for i in range(8)] + [0.5] * 4, {12})     # gold tied across ranks 11..14
    none = row([0.9, 0.8], set())
    for r in (deep, tie, none):
        for args in ((True, True, None), (True, True, none), (False, False, None), (True, False, None)):
            w = miss_reasons(r, *args)
            assert list(w) == list(REASONS)
            assert sum(w.values()) == pytest.approx(1 - core.expected_hit(r, 10))
    assert miss_reasons(none, False, True)["not_in_index"] == 1
    assert miss_reasons(none, True, False)["removed_by_type"] == 1
    assert miss_reasons(none, True, True)["not_in_first_100"] == 1
    ref = row([0.9], {0})
    assert miss_reasons(none, True, True, ref)["partial_search_missed"] == 1
    assert miss_reasons(deep, True, True, ref)["ranked_11_100"] == 1        # in the list: never "partial search"
    assert miss_reasons(deep, False, False)["ranked_11_100"] == 1           # in the list: not "removed"
    assert miss_reasons(row([0.9], {0}), True, True) == dict.fromkeys(REASONS, 0.0)


def test_noisy_types():
    types = ["A"] * 50 + ["B"] * 30 + ["C"] * 20
    for pct in (5, 10, 20):
        a = noisy_types(types, ["A", "B", "C"], pct, 0)
        changed = [i for i, (x, y) in enumerate(zip(types, a)) if x != y]
        assert len(changed) == pct and set(a) <= {"A", "B", "C"}
        assert a == noisy_types(types, ["A", "B", "C"], pct, 0)
        assert a != noisy_types(types, ["A", "B", "C"], pct, 1)
    assert noisy_types(["Disease"] * 40, ["Chemical", "Disease"], 10, 2).count("Chemical") == 4


def test_sample_concepts():
    gold = np.array([3, 7, 50])
    d = sample_concepts(1000, gold, 100, 0)
    assert len(d) == len(set(d)) == 100 and set(gold) <= set(d)
    assert (d == sample_concepts(1000, gold, 100, 0)).all() and not (d == sample_concepts(1000, gold, 100, 1)).all()
    first = np.arange(900, 1000)
    c = sample_concepts(1000, gold, 60, 0, first)
    assert set(gold) <= set(c) and len(c) == 60 and set(c) - set(gold) <= set(first)
    c = sample_concepts(1000, gold, 200, 0, np.array([5, 6, 7]))
    assert {5, 6} <= set(c) and len(c) == 200
