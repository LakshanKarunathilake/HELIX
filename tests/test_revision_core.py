"""Each test guards an error that could silently change a number in the paper."""
import itertools
import random

import pytest

from eval.revision import core


def row(cands, gold=("G",), doc="d1", text="cold", query=None, mtype="T047"):
    return {"id": f"{doc}:{text}", "doc": doc, "text": text, "query": query or text, "type": mtype,
            "gold_old": set(gold), "gold": set(gold), "cands": cands}


def test_tie_order_of_the_list_does_not_change_expected_accuracy():
    cands = [("A", 1.0), ("G", 1.0), ("B", 1.0), ("C", 0.8)]
    got = {round(core.expected_hit(row(list(p) + [("C", 0.8)]), 1), 12)
           for p in itertools.permutations(cands[:3])}
    assert got == {round(1 / 3, 12)}


def test_expected_hit_matches_enumeration_when_a_tie_crosses_the_cut():
    cands = [("A", 1.0), ("B", 0.9), ("G", 0.9), ("H", 0.9), ("C", 0.9), ("D", 0.5)]
    r = row(cands, gold=("G", "H"))
    for k in range(1, 7):
        hits = [any(c in r["gold"] for c in ("A", *p, "D")[:k]) for p in itertools.permutations("BGHC")]
        assert core.expected_hit(r, k) == pytest.approx(sum(hits) / len(hits))


def test_float_noise_still_counts_as_a_tie():
    assert [len(g) for g in core.tie_groups([("A", 1.0), ("B", 0.99999994), ("C", 0.9999)])] == [2, 1]


def test_neutral_order_is_repeatable_and_independent_of_the_input_order():
    cands = [(c, 1.0) for c in "ABCDEFGHIJKL"] + [("Z", 0.5)]
    shuffled = cands[:12]
    random.Random(3).shuffle(shuffled)
    a, b = core.neutral_order(row(cands)), core.neutral_order(row(shuffled + [("Z", 0.5)]))
    assert a == b and a[-1] == ("Z", 0.5) and a != cands
    assert core.neutral_order(row(cands, doc="d2")) != a


def test_repeated_text_in_a_document_gets_the_same_order_so_it_is_one_request():
    cands = [(c, 1.0) for c in "ABCDEFGH"]
    one, two = row(cands), row(cands)
    two["id"] = "other-position"
    assert core.neutral_order(one) == core.neutral_order(two)


def test_neutral_order_is_uniform_over_documents():
    first = [core.neutral_order(row([("A", 1.0), ("B", 1.0), ("C", 1.0)], doc=str(i)))[0][0] for i in range(3000)]
    assert all(900 < first.count(c) < 1100 for c in "ABC")


def test_the_cut_to_ten_comes_after_the_shuffle():
    cands = [(f"C{i:02d}", 1.0) for i in range(12)]
    kept = {c for i in range(200) for c, _ in core.top(row(cands, doc=str(i)), 10)}
    assert kept == {c for c, _ in cands}


def test_empty_list_is_wrong_and_has_no_gap():
    r = row([])
    assert core.expected_hit(r, 1) == 0 and core.gap(r) is None and core.top(r, 10) == []


def test_composite_ids_match_through_either_part():
    assert core.correct("601367|D002544", {"D002544"}) and core.correct("601367|D002544", {"601367"})
    assert not core.correct("601367|D002544", {"D00254"}) and not core.correct("NIL", {"NIL"})
    assert not core.correct(None, {"X"})


def test_updated_ids_accept_the_new_number_and_keep_the_old():
    new = core.update_gold({"C076029"}, {"C076029": {"D000077152"}})
    assert new == {"C076029", "D000077152"}
    assert core.correct("D000077152", new) and core.correct("C076029", new)
    assert core.update_gold({"D1"}, {"C076029": {"D000077152"}}) == {"D1"}


def test_gap_counts_concepts_and_is_zero_for_ties():
    assert core.gap(row([("A", 1.0), ("B", 1.0)])) == 0
    assert core.gap(row([("A", 1.0), ("B", 0.97)])) == pytest.approx(0.03)
    assert core.gap(row([("A", 1.0)])) is None


def test_prior_pick_averages_over_remaining_ties():
    r = row([("A", 1.0), ("G", 1.0), ("B", 1.0), ("G2", 0.9)], gold=("G",))
    assert core.expected_pick(r, {"A": 5, "G": 5, "B": 1}.get) == pytest.approx(0.5)
    assert core.expected_pick(r, {"A": 5, "G": 9, "B": 1}.get) == 1
    assert core.expected_pick(r, lambda c: 0) == pytest.approx(1 / 3)


def test_document_statistics():
    assert core.sign_flip({"a": [1.0], "b": [-1.0]}) == 1.0
    p = core.sign_flip({str(i): [1.0] for i in range(12)})
    assert p == pytest.approx(2 / 2 ** 12, rel=0.35, abs=3e-4)
    lo, hi = core.interval({str(i): [1.0, 0.0] for i in range(30)})
    assert lo == hi == pytest.approx(50)
    lo, hi = core.interval({"long": [1.0] * 90, **{f"s{i}": [0.0] for i in range(10)}})
    assert lo == 0 and hi > 90                     # weighted by mentions, resampled by document


def test_compare_reports_wrong_to_other_wrong_and_counts_missing_as_wrong():
    rows = [row([("A", 1.0)], doc=str(i)) for i in range(4)]
    for i, r in enumerate(rows):
        r["id"] = str(i)
    out = core.compare(rows, {"0": "G", "1": "X", "2": None, "3": "G"}, {"0": "A", "1": "A", "2": "G", "3": "G"})
    assert (out["fixed"], out["broken"], out["wrong_to_other_wrong"], out["n"]) == (1, 1, 1, 4)
    assert out["missing_a"] == 1
