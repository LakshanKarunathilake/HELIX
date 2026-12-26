"""Rules, sampling and context window of the error sample (eval/revision/errors.py), on hand-made cases."""
import random
from collections import Counter


from eval.revision import core, errors as E


def row(cands, gold=("G",), doc="d", rid="r"):
    return {"id": rid, "doc": doc, "text": "t", "query": "t", "type": "X", "gold": set(gold), "cands": cands}


def ties(n, score=0.9):
    return [(f"T{i}", score) for i in range(n)]


def lab(r, pick="P", in_index=True, type_ok=True, same=False, rel=False):
    return E.label(r, pick, in_index, type_ok, same, rel)[0]


def test_first_match_wins_in_the_order_of_the_brief():
    near = row([("P", 1.0), ("G", 0.9)])
    gone = row([("P", 1.0), ("X", 0.9)])
    assert lab(gone, in_index=False, type_ok=False) == "gold_not_in_index"     # beats the filter
    assert lab(gone, type_ok=False) == "gold_removed_by_type_filter"
    assert lab(gone) == "gold_not_in_first_100"
    assert lab(near, same=True, rel=True) == "same_name_tie"                   # beats the neighbour rule
    assert lab(near, rel=True) == "parent_child_neighbour"
    assert lab(near) == "other_in_top10"


def test_gold_position_decides_between_the_rank_classes():
    far = row([(f"C{i}", 1 - i / 1000) for i in range(100)])
    assert lab(far) == "gold_not_in_first_100"                                 # gold absent from a full list
    for rank, expected in ((1, "other_in_top10"), (10, "other_in_top10"), (11, "gold_rank_11_100"), (100, "gold_rank_11_100")):
        cands = [(f"C{i}", 1 - i / 1000) for i in range(100)]
        cands[rank - 1] = ("G", cands[rank - 1][1])
        assert lab(row(cands)) == expected, rank
    assert lab(row([])) == "gold_not_in_first_100"                             # empty list
    assert lab(row([("P", 1.0)]), pick=None) == "gold_not_in_first_100"


def test_rank_uses_the_seeded_order_inside_a_tie_that_crosses_the_cut():
    r = row(ties(30) + [("G", 0.5)])
    assert E.gold_rank(r) == 31 and lab(r) == "gold_rank_11_100"
    r = row([("G", 0.9)] + ties(30))                                           # gold in a tie of 31: rank is the drawn one
    assert E.gold_rank(r) == [c for c, _ in core.neutral_order(r)].index("G") + 1


def test_gold_found_through_any_id_part():
    r = row([("P", 1.0), ("601367|D002544", 0.9)], gold=("D002544",))
    assert E.gold_rank(r) == 2


def test_allocation_is_proportional_with_a_floor_and_sums_to_the_total():
    a = E.allocate({"a": 1000, "b": 100, "c": 12, "d": 3, "e": 0}, 200, 10)
    assert sum(a.values()) == 200 and a["d"] == 3 and a["c"] >= 10 and a["b"] >= 10 and "e" not in a
    assert a["a"] > a["b"] > a["c"]
    assert E.allocate({"a": 50, "b": 40}, 200, 10) == {"a": 50, "b": 40}      # fewer errors than the sample: take all
    big = E.allocate({"a": 5000, "b": 4000, "c": 90}, 200, 10)
    assert sum(big.values()) == 200 and big["c"] == 10 or big["c"] >= 10


def test_sample_respects_label_quota_document_cap_and_seed():
    items = [{"id": f"m{i}", "doc": f"d{i % 30}", "label": "a" if i < 300 else "b"} for i in range(330)]
    got = E.sample(items, 40, 10, random.Random(1), 3)
    assert len(got) == 40 and Counter(g["doc"] for g in got).most_common(1)[0][1] <= 3
    assert sum(g["label"] == "b" for g in got) >= 10
    assert [g["id"] for g in got] == [g["id"] for g in E.sample(items, 40, 10, random.Random(1), 3)]
    assert [g["id"] for g in got] != [g["id"] for g in E.sample(items, 40, 10, random.Random(2), 3)]


def test_context_marks_the_mention_and_keeps_about_300_characters():
    text = "".join(f"word{i} " for i in range(400))
    start = text.index("word200")
    c = E.context(text, f"{start}-{start + 7}", "word200")
    assert "[[word200]]" in c and 280 <= len(c) <= 330 and c.startswith("…") and c.endswith("…")
    assert E.context("Dubutamine is.", "0-10", "Dubutamine") == "[[Dubutamine]] is."
    assert isinstance(E.context("short text", "0-3", "zzz"), str)             # a mention that is not there must not crash
    text = "a\nb  c dobutamine"
    s = text.index("dob")
    assert E.context(text, f"{s}-{s + 10}", "dobutamine") == "a b c [[dobutamine]]"
    assert E.context("liver, blood and skin disorders are rare", "0-31", "liver disorders|skin disorders") \
        == "[[liver, blood and skin disorders]] are rare"                          # split mention: the whole stretch
    assert "[[dobutamine]]" in E.context("xx dobutamine yy", "0-4", "dobutamine")    # wrong offset: nearest copy


def test_repeats_come_from_other_halves_and_are_marked_only_in_the_key():
    rows = [{"mention_id": f"m{i}"} for i in range(200)]
    order, repeat_of = E.with_repeats(rows, 13, random.Random(5))
    assert len(order) == 213 and len(repeat_of) == 13
    pos = {id(r): i for i, r in enumerate(order)}
    for dup, orig in repeat_of.items():                                       # indexes into ``order``
        assert order[dup]["mention_id"] == order[orig]["mention_id"] and dup != orig
        assert abs(dup - orig) > 50
    assert sorted(Counter(r["mention_id"] for r in order).values())[-1] == 2
