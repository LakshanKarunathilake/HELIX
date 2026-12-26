"""Each test guards an error that would silently change which scenario the paper calls best, or its numbers."""
import json

import pytest

from eval.revision import core
from eval.revision import scenarios as S


def row(mid, cands, gold=("G",), doc="d1", text=None):
    return {"id": mid, "doc": doc, "text": text or mid, "query": text or mid, "type": "T1",
            "gold_old": set(gold), "gold": set(gold), "cands": cands}


# m1 exact tie (G, X); m2 gap 0.01; m3 gap 0.10 below 0.90; m4 clear leader.
ROWS = [row("m1", [("G", 1.0), ("X", 1.0)]), row("m2", [("G", 0.95), ("Y", 0.94)]),
        row("m3", [("Y", 0.80), ("G", 0.70)], doc="d2"), row("m4", [("G", 0.99), ("Y", 0.5)], doc="d2")]
PICKS = {t: {"m1": "X", "m2": "G", "m3": "Y", "m4": "G"} for t in S.TS[1:]}
PICKS["degree"] = {"m1": "G", "m2": "G", "m3": "G", "m4": "G"}
RUN = {"answer": {"m1": "G", "m2": "NIL", "m4": "Y"},                 # m3 never answered
       "key": {"m1": "k1", "m2": "k2", "m3": "k3", "m4": "k2"},
       "tokens": {"k1": (100, 10), "k2": (200, 20), "k3": (300, 0)}}


def split():
    return S.Split(ROWS, PICKS, RUN)


def acc(t, p, n):
    return round(100 * split().values(t, p, n).mean(), 6)


def test_policies_send_the_right_mentions():
    s = split()
    got = {p: [i for i, r in zip(s.ids, s.send[p]) if r] for p in S.PS}
    assert got == {"never": [], "always": ["m1", "m2", "m3", "m4"], "tie": ["m1"], "gap02": ["m1", "m2"],
                   "gap05": ["m1", "m2"], "tie_or_below90": ["m1", "m3"]}


def test_empty_and_single_lists_are_not_sent_and_empty_is_wrong():
    empty, one = row("e", []), row("o", [("G", 0.5)])
    assert not any(S.sends(p, empty) for p in S.PS)
    assert [p for p in S.PS if S.sends(p, one)] == ["always"]
    assert S.sends("tie_or_below90", one, single=True)              # only for the old replay
    s = S.Split([empty, one], {t: {"o": "G"} for t in S.TS[1:]}, {"answer": {"o": "G"}, "key": {}, "tokens": {}})
    assert list(s.values("random", "always", "keep")) == [0.0, 1.0]
    assert "" not in s.requests("always") and len(s.requests("always")) == 1


def test_hand_computed_accuracy_of_every_policy_and_nil_handling():
    assert acc("random", "never", "keep") == 62.5                 # 0.5 + 1 + 0 + 1, tie at its expected value
    assert acc("names", "never", "keep") == 50.0                  # names picks X in the tie
    assert acc("random", "always", "keep") == 25.0                # only m1 right; NIL and missing wrong
    assert acc("random", "always", "forced") == 50.0              # NIL on m2 -> T's pick (right)
    assert acc("names", "always", "forced") == 50.0
    assert acc("random", "tie", "keep") == 75.0
    assert acc("random", "gap02", "keep") == 50.0 and acc("random", "gap02", "forced") == 75.0
    assert acc("random", "gap05", "forced") == 75.0
    assert acc("random", "tie_or_below90", "keep") == 75.0        # m3 sent and missing: wrong


def test_a_missing_answer_is_wrong_only_where_the_policy_sends_the_mention():
    s = split()
    assert s.values("random", "always", "keep")[2] == 0.0
    assert s.values("degree", "never", "keep")[2] == 1.0          # not sent: T decides
    assert s.metrics("random", "always", "keep")["missing_sent"] == 1
    assert s.metrics("random", "gap02", "keep")["missing_sent"] == 0


def test_requests_count_distinct_keys_among_sent_mentions_and_tokens_once_per_key():
    s = split()
    assert s.metrics("random", "always", "keep")["requests"] == 3   # m2 and m4 share k2; m3's tried key counts
    assert s.metrics("random", "gap02", "keep")["requests"] == 2
    assert s.metrics("random", "tie_or_below90", "keep")["requests"] == 2
    m = s.metrics("random", "always", "keep")
    assert m["prompt_tokens_per_mention"] == 150 and m["output_tokens_per_mention"] == 7.5
    assert s.metrics("random", "never", "keep")["requests"] == 0


def test_realised_picks_and_fixed_broken_against_the_first_candidate():
    s = split()
    first = s.first()
    assert first["m1"] in ("G", "X") and first["m2"] == "G"
    p = s.picks_of("names", "always", "forced")
    assert p == {"m1": "G", "m2": "G", "m3": None, "m4": "Y"}
    m = s.metrics("names", "always", "forced", full=True)["against_first_candidate"]
    assert m["broken"] == 1 and m["fixed"] == (first["m1"] == "X") and m["missing_a"] == 1   # m4: G -> Y


def test_selection_keeps_scenarios_within_a_tenth_then_fewest_requests_then_simpler_t():
    c = lambda t, p, a, req, n="keep": {"T": t, "P": p, "N": n, "acc": a, "requests": req}
    grid = [c("random", "always", 70.00, 100), c("degree", "gap02", 69.95, 50), c("names", "gap05", 69.95, 50),
            c("random", "tie", 69.85, 10)]
    assert (S.choose(grid)["T"], S.choose(grid)["P"]) == ("names", "gap05")
    grid.append(c("doclinks", "tie", 69.90, 40))                   # exactly 0.10 below: still inside
    assert S.choose(grid)["T"] == "doclinks"
    same = [c("random", "never", 62.0, 0, "forced"), c("random", "never", 62.0, 0, "keep")]
    assert S.choose(same)["N"] == "keep"


def test_common_scenario_uses_the_mean_accuracy_and_summed_requests():
    g1 = [{"T": "random", "P": "never", "N": "keep", "acc": 60.0, "requests": 0},
          {"T": "random", "P": "always", "N": "keep", "acc": 70.0, "requests": 100}]
    g2 = [{"T": "random", "P": "never", "N": "keep", "acc": 90.0, "requests": 0},
          {"T": "random", "P": "always", "N": "keep", "acc": 80.0, "requests": 10}]
    com = S.common_grid({"a": g1, "b": g2})
    assert [x["acc"] for x in com] == [75.0, 75.0] and com[1]["requests"] == 110
    assert S.choose(com)["P"] == "never"


def test_gap_bins():
    bins = [S.gap_bin(r) for r in ROWS + [row("o", [("G", 0.5)]), row("e", []),
                                             row("b", [("G", 0.9), ("Y", 0.86)]), row("c", [("G", 0.9), ("Y", 0.75)])]]
    assert bins == ["tie", "gap<=0.02", "0.05<gap<=0.10", "gap>0.10", "one candidate", None,
                    "0.02<gap<=0.05", "gap>0.10"]


def test_a_tie_breaker_without_a_pick_is_an_error_not_a_silent_wrong():
    bad = {t: dict(v) for t, v in PICKS.items()}
    del bad["doclinks"]["m3"]
    with pytest.raises(ValueError, match="doclinks"):
        S.Split(ROWS, bad, RUN)


def test_read_run_takes_v1_answers_keys_and_tokens(tmp_path):
    dec = [{"id": "m1", "method": "single:V1", "answer": "G", "calls": ["k1"]},
           {"id": "m2", "method": "single:V1", "answer": "nil", "calls": ["k2"]},
           {"id": "m1", "method": "single:V2", "answer": "X", "calls": ["z"]}]
    calls = [{"key": "k1", "meta": {"stage": "answer", "mention": "m1", "view": "V1"}, "answer": None,
              "prompt_tokens": 5, "completion_tokens": 0},
             {"key": "k1", "meta": {"stage": "answer", "mention": "m1", "view": "V1"}, "answer": {"id": "G"},
              "prompt_tokens": 100, "completion_tokens": 10},
             {"key": "k3", "meta": {"stage": "answer", "mention": "m3", "view": "V1"}, "answer": None,
              "prompt_tokens": None, "completion_tokens": None}]
    for name, recs in (("decisions.jsonl", dec), ("calls.jsonl", calls)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in recs))
    run = S.read_run(tmp_path)
    assert run["answer"] == {"m1": "G", "m2": "NIL"}
    assert run["key"] == {"m1": "k1", "m2": "k2", "m3": "k3"}
    assert run["tokens"] == {"k1": (100, 10), "k3": (0, 0)}


# -- the select / test commands on a tiny world ------------------------------------------------------------------------

@pytest.fixture
def world(tmp_path, monkeypatch):
    data = {("a", sp): [row(f"{sp}{i}", [("G", 1.0), ("X", 1.0)] if i % 3 == 0 else [("G", 0.95), ("Y", 0.6)],
                            doc=f"{sp}d{i % 4}") for i in range(12)] for sp in ("train", "dev", "test")}
    data |= {("b", sp): [row(f"b{sp}{i}", [("G", 0.85), ("Y", 0.84)], doc=f"b{sp}d{i % 3}") for i in range(9)]
             for sp in ("train", "dev", "test")}
    monkeypatch.setattr(core, "load", lambda d, sp: [dict(r) for r in data[d, sp]])
    monkeypatch.setattr(core, "LISTS", tmp_path / "lists")
    (tmp_path / "lists").mkdir()
    results, runs = tmp_path / "results", tmp_path / "runs"
    results.mkdir()
    for (d, sp), rows in data.items():
        (tmp_path / "lists" / f"{d}.{sp}.pkl").write_text("x")
        if sp != "train":
            (results / f"tiebreak_picks.{d}.{sp}.json").write_text(json.dumps(S.random_picks(rows)))
            S.simulate(rows, runs / "R" / f"{d}.{sp}", missing=0.0)
    return runs, results


def test_select_then_test_and_every_refusal(world):
    runs, results = world
    with pytest.raises(SystemExit, match="select"):
        S.test("R", runs, results, datasets=("a", "b"))              # no selection yet
    sel = S.select("R", runs, results, datasets=("a", "b"))
    assert set(sel["best"]) == {"a", "b"} and sel["split"] == "dev"
    with pytest.raises(SystemExit, match="once"):
        S.select("R", runs, results, datasets=("a", "b"))
    path = results / S.SELECTED
    good = path.read_text()
    tampered = json.loads(good)
    tampered["common"]["P"] = "always" if tampered["common"]["P"] != "always" else "never"
    path.write_text(json.dumps(tampered))
    with pytest.raises(SystemExit, match="checksum"):
        S.test("R", runs, results, datasets=("a", "b"))
    path.write_text(good)
    out = S.test("R", runs, results, datasets=("a", "b"))
    fa = out["family_a"]["a"]
    assert fa["b"][1] == "always" and "p_holm" in fa and fa["p_holm"] >= fa["p"]
    assert fa["non_inferior"] == (fa["ci95"][0] > -0.5)
    with pytest.raises(SystemExit, match="once"):
        S.test("R", runs, results, datasets=("a", "b"))
    rows = out["corpora"]["a"]["rows"]
    assert rows["search, ties at random"]["requests"] == 0
    assert rows["always (random, NIL kept)"]["requests"] == out["corpora"]["a"]["distinct_requests_all"]


def test_old_replay_reproduces_the_known_numbers():
    if not (S.OLD / "runs/full-test/bc5cdr-dis.test/decisions.jsonl").exists():
        pytest.skip("old runs not on this machine")
    got = S.replay_old()
    want = {"medmentions": (67.03, 66.74, 67.52), "bc5cdr-dis": (79.51, 78.75, 80.82), "bc5cdr-chem": (89.47, 88.44, 89.36)}
    for d, (always, tie, low) in want.items():
        assert [round(got[d][p]["acc_old"], 2) for p in ("always", "tie", "tie_or_below90")] == [always, tie, low]
    mm = got["medmentions"]
    assert round(mm["tie"]["share_of_all_requests"], 1) == 14.8
    assert round(mm["tie_or_below90"]["share_of_all_requests"], 1) == 39.4


def test_tables_without_inputs_wait_and_never_print_a_number(tmp_path):
    from eval.revision import make_tables as M
    out = tmp_path / "tex"
    M.write(out, M.Inputs(tmp_path / "empty"), sim=False)
    for name in M.PARTS:
        text = (out / f"{name}.tex").read_text()
        assert "waits for" in text and "SIMULATED" not in text, name
    M.write(out, M.Inputs(tmp_path / "empty", simulate_missing=True), sim=True)
    assert all("SIMULATED" in (out / f"{n}.tex").read_text() for n in M.PARTS)


def test_frontier_keeps_only_choices_nothing_beats():
    from eval.revision.make_tables import frontier
    pts = [(0.1, 70.0), (0.2, 72.0), (0.25, 71.0), (0.6, 72.0), (0.3, 73.0)]
    assert [p[:2] for p in frontier(pts)] == [(0.1, 70.0), (0.2, 72.0), (0.3, 73.0)]
