"""Scenarios of the journal revision: which combination of tie-breaker, call policy and NIL handling is best (E5, E8).

Rules: eval/revision/PROTOCOL.md ("Scenarios", "Selection on dev", "Tests on test"). A scenario is
  T  the tie-breaker, used for every mention the model is not asked about (random = expected value over the tied set),
  P  the call policy: which mentions are sent to the model,
  N  what a NIL answer becomes: kept (wrong), or T's pick ("forced").
Every scenario is scored from the same saved answers (method single:V1 of eval/debate, one call per distinct prompt).

    python -m eval.revision.scenarios select --run A     dev only; writes results/scenarios.selected.json once
    python -m eval.revision.scenarios test --run B       test once, with the frozen selection
    python -m eval.revision.scenarios rehearse           simulated answers in a temporary folder, deleted afterwards
    python -m eval.revision.scenarios replay-old         old lists and old runs, to check the counting against known numbers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from eval.revision import core

TS = ("random", "names", "degree", "doclinks", "names_degree", "names_degree_links", "near_tie_rule")   # simpler first
PS = ("never", "always", "tie", "gap02", "gap05", "tie_or_below90")
NS = ("keep", "forced")
METHOD = "single:V1"
WITHIN = 0.10                     # points
MARGIN = 0.5                      # non-inferiority margin, points
EPS = 1e-9                        # float noise when comparing a gap with 0.02, 0.05, 0.10
BINS = ("tie", "gap<=0.02", "0.02<gap<=0.05", "0.05<gap<=0.10", "gap>0.10", "one candidate")
RUNS = core.OUT / "llm/runs"
RESULTS = core.OUT / "results"
SELECTED = "scenarios.selected.json"


# -- the three parts of a scenario --------------------------------------------------------------------------------------

def sends(policy: str, row: dict, single: bool = False) -> bool:
    """Does the policy ask the model? Never with an empty list; with one candidate only under "always" (protocol:
    "one candidate = no call"). ``single=True`` lets "tied or below 0.90" send one low candidate, as the old replay did."""
    if not row["cands"] or policy == "never":
        return False
    if policy == "always":
        return True
    g = core.gap(row)
    if g is None:                                          # one candidate = no call
        return single and policy == "tie_or_below90" and row["cands"][0][1] < 0.90
    return {"tie": g == 0, "gap02": g <= 0.02 + EPS, "gap05": g <= 0.05 + EPS,
            "tie_or_below90": g == 0 or row["cands"][0][1] < 0.90}[policy]


def choice(row: dict, t: str, picks: dict) -> list[str]:
    """T's pick as a list of equally likely concepts: the tied leaders for random, else the saved pick."""
    if t == "random":
        return core.leaders(row)
    p = picks[t].get(row["id"])
    return [p] if p and row["cands"] else []


def expected(concepts: list[str], gold: set) -> float:
    return sum(core.correct(c, gold) for c in concepts) / len(concepts) if concepts else 0.0


def gap_bin(row: dict) -> str | None:
    g = core.gap(row)
    if g is None:
        return "one candidate" if row["cands"] else None
    return next(b for b, hi in zip(BINS, (0.0, 0.02, 0.05, 0.10, float("inf"))) if g <= hi + EPS)


# -- saved model answers ------------------------------------------------------------------------------------------------

def read_run(folder: Path) -> dict:
    """{answer: {mention: id or NIL}, key: {mention: request key}, tokens: {key: (prompt, output)}} of method single:V1.
    A mention without a decision has no answer (missing); its key comes from calls.jsonl when the call was tried."""
    answer, key, tokens, tried = {}, {}, {}, {}
    with open(folder / "decisions.jsonl", encoding="utf-8") as f:
        for line in f:
            if f'"{METHOD}"' not in line:
                continue
            d = json.loads(line)
            if d["method"] != METHOD:
                continue
            if d["calls"]:
                key[d["id"]] = d["calls"][0]
            if d.get("answer"):
                answer[d["id"]] = core.NIL if str(d["answer"]).upper() == core.NIL else d["answer"]
    with open(folder / "calls.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            meta = c.get("meta") or {}
            if meta.get("stage", "answer") != "answer" or meta.get("view", "V1") != "V1":
                continue
            tried.setdefault(meta.get("mention"), c["key"])
            if c.get("answer") or c["key"] not in tokens:      # the reply that was used, else the last try
                tokens[c["key"]] = (c.get("prompt_tokens") or 0, c.get("completion_tokens") or 0)
    for mid, k in tried.items():
        key.setdefault(mid, k)
    return {"answer": answer, "key": key, "tokens": tokens}


def read_picks(path: Path) -> dict[str, dict[str, str]]:
    """results/tiebreak_picks.<dataset>.<split>.json -> {T: {mention: concept}}."""
    raw = json.loads(Path(path).read_text())
    out = {t: {} for t in TS[1:]}
    for mid, by_t in raw.items():
        for t in TS[1:]:
            if by_t.get(t):
                out[t][mid] = by_t[t]
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# -- one corpus and split, prepared once --------------------------------------------------------------------------------

class Split:
    """Rows, T's picks and the model's answers, as arrays over mentions, so every scenario is a few vector operations."""

    def __init__(self, rows: list[dict], picks: dict, run: dict, ts=TS, single: bool = False):
        self.rows, self.picks, self.run, self.ts = rows, picks, run, ts
        self.n = len(rows)
        self.ids = [r["id"] for r in rows]
        has = np.array([bool(r["cands"]) for r in rows])
        for t in ts[1:]:
            lacking = [r["id"] for r in rows if r["cands"] and r["id"] not in picks[t]]
            if lacking:
                raise ValueError(f"tie-breaker {t} has no pick for {len(lacking)} mentions, e.g. {lacking[0]}")
        self.outside = {t: sum(picks[t][r["id"]] not in {c for c, _ in r["cands"]} for r in rows if r["cands"])
                        for t in ts[1:]}
        ans = run["answer"]
        self.state = np.array([-1 if not r["cands"] else 2 if ans.get(r["id"]) not in (None, core.NIL)
                               else 1 if ans.get(r["id"]) == core.NIL else 0 for r in rows])
        self.ok = {g: np.array([float(core.correct(ans.get(r["id"]), r[g])) for r in rows]) for g in ("gold", "gold_old")}
        self.et = {(g, t): np.array([expected(choice(r, t, picks), r[g]) for r in rows])
                   for g in ("gold", "gold_old") for t in ts}
        self.send = {p: np.array([sends(p, r, single) for r in rows], bool) for p in PS}
        self.keys = np.array([run["key"].get(r["id"], "missing:" + r["id"]) if r["cands"] else "" for r in rows], object)
        self.has = has
        self.out_of_list = sum(ans[r["id"]] not in {c for c, _ in r["cands"]} for r, s in zip(rows, self.state) if s == 2)

    def values(self, t: str, p: str, n: str, gold: str = "gold") -> np.ndarray:
        """Chance that each mention is right under the scenario (0/1 where the model decides)."""
        e = self.et[gold, t]
        llm = np.where(self.state == 2, self.ok[gold], np.where((self.state == 1) & (n == "forced"), e, 0.0))
        return np.where(self.send[p], llm, e)

    def requests(self, p: str) -> set[str]:
        return set(self.keys[self.send[p]])

    def picks_of(self, t: str, p: str, n: str) -> dict[str, str | None]:
        """One realised answer per mention (random = the first of the seeded order), for fixed/broken counts."""
        out = {}
        for i, r in enumerate(self.rows):
            if not r["cands"]:
                out[r["id"]] = None
                continue
            own = core.top(r, 1)[0][0] if t == "random" else self.picks[t][r["id"]]
            a = self.run["answer"].get(r["id"]) if self.send[p][i] else own
            out[r["id"]] = own if (self.send[p][i] and a == core.NIL and n == "forced") else a
        return out

    def first(self) -> dict[str, str | None]:
        return {r["id"]: (core.top(r, 1)[0][0] if r["cands"] else None) for r in self.rows}

    def metrics(self, t: str, p: str, n: str, full: bool = False) -> dict:
        v, keys, sent = self.values(t, p, n), self.requests(p), self.send[p]
        out = {"T": t, "P": p, "N": n, "acc": 100 * v.mean(), "acc_old": 100 * self.values(t, p, n, "gold_old").mean(),
               "requests": len(keys), "requests_per_mention": len(keys) / self.n,
               "prompt_tokens_per_mention": sum(self.run["tokens"].get(k, (0, 0))[0] for k in keys) / self.n,
               "output_tokens_per_mention": sum(self.run["tokens"].get(k, (0, 0))[1] for k in keys) / self.n,
               "sent_share": 100 * sent.mean(), "missing_sent": int((sent & (self.state == 0)).sum()),
               "nil_sent": int((sent & (self.state == 1)).sum())}
        if full:
            out["ci95"] = list(core.interval(core.by_doc(self.rows, dict(zip(self.ids, v)))))
            vo = self.values(t, p, n, "gold_old")
            out["ci95_old"] = list(core.interval(core.by_doc(self.rows, dict(zip(self.ids, vo)))))
            c = core.compare(self.rows, self.picks_of(t, p, n), self.first())
            out["against_first_candidate"] = {k: c[k] for k in ("fixed", "broken", "wrong_to_other_wrong", "missing_a")}
        return out

    def grid(self) -> list[dict]:
        return [self.metrics(t, p, n) for t in self.ts for p in PS for n in NS]

    def compare(self, a: tuple, b: tuple, mask: np.ndarray | None = None) -> dict:
        """Scenario a against b (as (T, P, N)), document intervals, on all mentions or a subset."""
        keep = np.ones(self.n, bool) if mask is None else mask
        rows = [r for r, k in zip(self.rows, keep) if k]
        va, vb = (dict(zip(self.ids, self.values(*s))) for s in (a, b))
        return core.compare_values(rows, va, vb) if rows else {"n": 0}


# -- selection on dev ---------------------------------------------------------------------------------------------------

def order(c: dict) -> tuple:
    """Fewest requests, then the simpler T; the protocol says no more, so then higher accuracy, P, N (keep first)."""
    return c["requests"], TS.index(c["T"]), -c["acc"], PS.index(c["P"]), NS.index(c["N"])


def choose(cands: list[dict]) -> dict:
    best = max(c["acc"] for c in cands)
    near = [c for c in cands if c["acc"] >= best - WITHIN - 1e-9]
    return {**min(near, key=order), "best_acc_in_grid": best, "within": len(near)}


def common_grid(grids: dict[str, list[dict]]) -> list[dict]:
    """Mean Acc@1 over the corpora and summed distinct requests, per scenario."""
    out = []
    for i, c in enumerate(next(iter(grids.values()))):
        same = [g[i] for g in grids.values()]
        assert all((s["T"], s["P"], s["N"]) == (c["T"], c["P"], c["N"]) for s in same)
        out.append({"T": c["T"], "P": c["P"], "N": c["N"], "acc": float(np.mean([s["acc"] for s in same])),
                    "requests": sum(s["requests"] for s in same)})
    return out


# -- what is reported ---------------------------------------------------------------------------------------------------

def gain_by_gap(s: Split) -> dict:
    """LLM (always, NIL kept) against random order and against degree, by size of the gap."""
    bins = np.array([gap_bin(r) for r in s.rows], object)
    out = {}
    for b in BINS:
        mask = bins == b
        if not mask.any():
            out[b] = {"n": 0, "documents": 0}
            continue
        vs_r = s.compare(("random", "always", "keep"), ("random", "never", "keep"), mask)
        vs_d = s.compare(("degree", "always", "keep"), ("degree", "never", "keep"), mask)
        out[b] = {"n": int(mask.sum()), "documents": vs_r["documents"], "llm": vs_r["acc_a"], "random": vs_r["acc_b"],
                  "degree": vs_d["acc_b"], "llm_minus_random": vs_r["difference"], "ci95_random": vs_r["ci95"],
                  "p_random": vs_r["p"], "llm_minus_degree": vs_d["difference"], "ci95_degree": vs_d["ci95"],
                  "p_degree": vs_d["p"], "missing": int((mask & (s.state == 0)).sum())}
    return out


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def unseen(s: Split, train: list[dict], scenarios: dict[str, tuple]) -> dict:
    """Acc@1 on mentions whose concept (old or updated id) or wording is not in train."""
    concepts = set().union(*(r["gold"] | r["gold_old"] for r in train))
    words = {norm(r["text"]) for r in train}
    masks = {"concept not in train": np.array([not (r["gold"] | r["gold_old"]) & concepts for r in s.rows]),
             "wording not in train": np.array([norm(r["text"]) not in words for r in s.rows])}
    masks |= {k.replace("not in", "in"): ~m for k, m in list(masks.items())}
    out = {}
    for name, mask in masks.items():
        rows = [r for r, k in zip(s.rows, mask) if k]
        out[name] = {"n": len(rows), "documents": len({r["doc"] for r in rows}), "share": 100 * mask.mean()}
        for label, sc in scenarios.items():
            v = s.values(*sc)[mask]
            ci = core.interval(core.by_doc(rows, dict(zip([r["id"] for r in rows], v)))) if rows else (0, 0)
            out[name][label] = {"acc": 100 * v.mean() if rows else None, "ci95": list(ci)}
    return out


def standard(s: Split, best: tuple, common: tuple, alone: str | None = None) -> dict:
    """The rows every corpus reports, with intervals and fixed/broken against the first candidate."""
    sc = {"search, ties at random": ("random", "never", "keep")}
    sc |= {f"{t} alone": (t, "never", "keep") for t in TS[1:]}
    if alone:
        sc["best tie-breaker alone (dev)"] = (alone, "never", "keep")
    sc |= {"always (random, NIL kept)": ("random", "always", "keep"),
           "always (random, NIL forced)": ("random", "always", "forced"),
           "always (common T and N)": (common[0], "always", common[2]),
           "best scenario": best, "common scenario": common}
    return {label: s.metrics(*x, full=True) for label, x in sc.items()}


def describe(s: Split, best: tuple, common: tuple, train: list[dict], alone: str | None = None) -> dict:
    curve = lambda t, n: [s.metrics(t, p, n, full=True) for p in PS]
    return {"n": s.n, "documents": len({r["doc"] for r in s.rows}), "empty_lists": int((~s.has).sum()),
            "missing_answers": int((s.state == 0).sum()), "nil_answers": int((s.state == 1).sum()),
            "answers_outside_list": int(s.out_of_list), "picks_outside_list": s.outside,
            "distinct_requests_all": len(s.requests("always")),
            "rows": standard(s, best, common, alone),
            "policy_curve_common": curve(common[0], common[2]), "policy_curve_best": curve(best[0], best[2]),
            "gain_by_gap": gain_by_gap(s),
            "unseen": unseen(s, train, {"random": ("random", "never", "keep"), "degree": ("degree", "never", "keep"),
                                        "always": ("random", "always", "keep"), "best": best, "common": common})}


STAMP = {"lists": "strong lists (PROTOCOL rule 1)", "ties": "seeded random order; no-model methods as expected value",
         "id_scoring": "acc = updated ids, acc_old = old ids", "model_method": METHOD}


def prepare(dataset: str, split: str, run_dir: Path, picks_dir: Path, rows=None) -> Split:
    rows = rows if rows is not None else core.load(dataset, split)
    picks = read_picks(picks_dir / f"tiebreak_picks.{dataset}.{split}.json")
    folder = run_dir / f"{dataset}.{split}"
    if not (folder / "decisions.jsonl").exists():
        raise SystemExit(f"no answers in {folder}")
    return Split(rows, picks, read_run(folder))


def inputs_of(dataset: str, split: str, run_dir: Path, picks_dir: Path) -> dict:
    folder = run_dir / f"{dataset}.{split}"
    paths = [folder / "decisions.jsonl", folder / "calls.jsonl", picks_dir / f"tiebreak_picks.{dataset}.{split}.json",
             core.LISTS / f"{dataset}.{split}.pkl"]
    return {str(p): sha256(p) for p in paths}


def checksum(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def write_once(path: Path, data: dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists; it is written once. Remove it by hand only if a bug was fixed, and say so.")
    path.write_text(json.dumps(data, indent=1, default=float))


def select(run: str, run_dir: Path = RUNS, results: Path = RESULTS, picks_dir: Path | None = None,
           datasets=core.DATASETS, simulated: bool = False) -> dict:
    """Dev only: the best scenario per corpus and the common one. Writes the selection once, with a checksum."""
    picks_dir = picks_dir or results
    target = results / SELECTED
    if target.exists():
        raise SystemExit(f"{target} exists; the selection is made once.")
    splits = {d: prepare(d, "dev", run_dir / run, picks_dir) for d in datasets}
    grids = {d: s.grid() for d, s in splits.items()}
    best = {d: choose(g) for d, g in grids.items()}
    common = choose(common_grid(grids))
    alone = {d: max((c for c in g if c["P"] == "never" and c["N"] == "keep"), key=lambda c: (c["acc"], -TS.index(c["T"])))["T"]
             for d, g in grids.items()}
    pick = lambda c: {k: c[k] for k in ("T", "P", "N")}
    body = {"split": "dev", "run": run, "simulated": simulated, **STAMP,
            "rule": f"within {WITHIN} points of the best dev Acc@1 (updated ids); fewest distinct requests; then simpler T "
                    f"in the order {list(TS)}; then higher Acc@1, P in the order {list(PS)}, N keep before forced",
            "protocol_sha256": sha256(core.OUT / "PROTOCOL.md") if (core.OUT / "PROTOCOL.md").exists() else None,
            "inputs": {d: inputs_of(d, "dev", run_dir / run, picks_dir) for d in datasets},
            "best": {d: {**pick(b), "dev_acc": b["acc"], "dev_requests": b["requests"], "dev_best_acc": b["best_acc_in_grid"],
                         "candidates_within": b["within"], "n": splits[d].n} for d, b in best.items()},
            "best_tiebreaker_alone": alone,
            "common": {**pick(common), "dev_mean_acc": common["acc"], "dev_requests": common["requests"],
                       "dev_best_mean_acc": common["best_acc_in_grid"], "candidates_within": common["within"]}}
    selected = {**body, "checksum": checksum(body)}
    dev = {"split": "dev", "run": run, "simulated": simulated, **STAMP, "selection": selected,
           "grid": {d: g for d, g in grids.items()}, "common_grid": common_grid(grids),
           "corpora": {d: describe(s, tuple(pick(best[d]).values()), tuple(pick(common).values()), core.load(d, "train"),
                                   alone[d]) for d, s in splits.items()}}
    write_once(target, selected)
    (results / "scenarios.dev.json").write_text(json.dumps(dev, indent=1, default=float))
    return selected


def frozen(results: Path) -> dict:
    path = results / SELECTED
    if not path.exists():
        raise SystemExit(f"{path} is missing: run 'select' on dev first. Test is not read without a frozen selection.")
    sel = json.loads(path.read_text())
    body = {k: v for k, v in sel.items() if k != "checksum"}
    if sel.get("checksum") != checksum(body) or sel.get("split") != "dev":
        raise SystemExit(f"{path} does not match its checksum: the selection was changed after it was made.")
    return sel


def test(run: str, run_dir: Path = RUNS, results: Path = RESULTS, picks_dir: Path | None = None, name: str = "",
         datasets=core.DATASETS, simulated: bool = False) -> dict:
    """Test, once: every reported row, Family A with Holm, the non-inferiority check."""
    picks_dir = picks_dir or results
    sel = frozen(results)
    target = results / f"scenarios.test{'.' + name if name else ''}.json"
    if target.exists():
        raise SystemExit(f"{target} exists; test is scored once.")
    as_tuple = lambda c: (c["T"], c["P"], c["N"])
    common = as_tuple(sel["common"])
    out = {"split": "test", "run": run, "simulated": simulated, **STAMP, "selection_checksum": sel["checksum"],
           "selection": {k: sel[k] for k in ("best", "common", "best_tiebreaker_alone")}, "corpora": {}, "family_a": {}}
    for d in datasets:
        s = prepare(d, "test", run_dir / run, picks_dir)
        out["corpora"][d] = describe(s, as_tuple(sel["best"][d]), common, core.load(d, "train"), sel["best_tiebreaker_alone"][d])
        out["corpora"][d]["inputs"] = inputs_of(d, "test", run_dir / run, picks_dir)
        c = s.compare(common, (common[0], "always", common[2]))
        out["family_a"][d] = {**c, "a": list(common), "b": [common[0], "always", common[2]],
                              "non_inferior": c["ci95"][0] > -MARGIN, "margin": MARGIN}
    adj = core.holm({d: v["p"] for d, v in out["family_a"].items()})
    for d, v in out["family_a"].items():
        v["p_holm"] = adj[d]
    write_once(target, out)
    return out


# -- rehearsal with simulated answers -----------------------------------------------------------------------------------

def simulate(rows: list[dict], folder: Path, accuracy: float = 0.75, missing: float = 0.002, seed: int = 7) -> None:
    """A fake model: right with the given chance when the gold is in the first ten, one answer per distinct prompt."""
    folder.mkdir(parents=True, exist_ok=True)
    decisions, calls, done = [], [], {}
    for r in rows:
        if not r["cands"]:
            decisions.append({"id": r["id"], "method": METHOD, "answer": core.NIL, "calls": []})
            continue
        ids = [c for c, _ in core.top(r, 10)]
        key = hashlib.sha256(json.dumps([r["doc"], r["query"], r["type"], ids]).encode()).hexdigest()
        if key not in done:
            rng = random.Random(f"{seed}|{key}")
            good = [c for c in ids if core.correct(c, r["gold"])]
            if rng.random() < missing:
                done[key] = None
            elif good and rng.random() < accuracy:
                done[key] = good[0]
            else:
                bad = [c for c in ids if c not in good]
                done[key] = core.NIL if rng.random() < 0.1 or not bad else rng.choice(bad)
            calls.append({"key": key, "meta": {"stage": "answer", "mention": r["id"], "agent": "V1", "view": "V1"},
                          "answer": {"id": done[key]} if done[key] else None, "error": None if done[key] else "simulated",
                          "prompt_tokens": 1500 + rng.randrange(600), "completion_tokens": 100 + rng.randrange(60)})
        if done[key]:
            decisions.append({"id": r["id"], "method": METHOD, "answer": done[key], "basis": "single", "calls": [key]})
    for name, records in (("decisions.jsonl", decisions), ("calls.jsonl", calls)):
        with open(folder / name, "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in records)


def random_picks(rows: list[dict], seed: int = 11) -> dict:
    """Stand-in tie-breaker picks (a random leader per T) until the graph agent's files exist."""
    out = {}
    for r in rows:
        if r["cands"]:
            lead = core.leaders(r)
            out[r["id"]] = {t: random.Random(f"{seed}|{t}|{r['id']}").choice(lead) for t in TS[1:]}
    return out


def rehearse(keep_inputs: Path | None = None) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="rehearsal-"))
    try:
        runs, results = tmp / "runs", tmp / "results"
        results.mkdir(parents=True)
        for d in core.DATASETS:
            for split in ("dev", "test"):
                rows = core.load(d, split)
                real = RESULTS / f"tiebreak_picks.{d}.{split}.json"
                dest = results / real.name
                if real.exists():
                    shutil.copy(real, dest)
                else:
                    dest.write_text(json.dumps(random_picks(rows)))
                simulate(rows, runs / "rehearsal" / f"{d}.{split}")
        print("picks:", "real" if all((RESULTS / f"tiebreak_picks.{d}.dev.json").exists() for d in core.DATASETS)
              else "random stand-ins")
        sel = select("rehearsal", runs, results, simulated=True)
        print("selected (simulated):", json.dumps({"best": sel["best"], "common": sel["common"]}, indent=1))
        res = test("rehearsal", runs, results, simulated=True)
        for again in (select, test):                       # both must refuse a second time
            try:
                again("rehearsal", runs, results)
                raise AssertionError(f"{again.__name__} ran twice")
            except SystemExit as e:
                print(f"{again.__name__} again: refused ({e})")
        for d, v in res["family_a"].items():
            print(f"family A {d}: {v['acc_a']:.2f} vs {v['acc_b']:.2f} diff {v['difference']:+.2f} "
                  f"[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] p_holm={v['p_holm']:.3g} non-inferior={v['non_inferior']}")
        if keep_inputs:
            keep_inputs.mkdir(parents=True, exist_ok=True)
            for f in ("scenarios.dev.json", "scenarios.test.json", SELECTED):
                shutil.copy(results / f, keep_inputs / f)
    finally:
        shutil.rmtree(tmp)
        print("removed", tmp)


# -- the earlier replay, through an adapter -----------------------------------------------------------------------------

OLD = core.MAIN / "eval/out/debate"


def old_rows(dataset: str) -> list[dict]:
    """Old test lists as rows (old ids; candidates in the order saved, newest concept first in a tie)."""
    folder = OLD / f"snapshots/{dataset}.test"
    gold = {}
    with open(folder / "gold.jsonl") as f:
        for line in f:
            g = json.loads(line)
            gold[g["id"]] = set(g["gold"])
    rows = []
    with open(folder / "mentions.jsonl") as f:
        for line in f:
            m = json.loads(line)
            rows.append({"id": m["id"], "doc": m["doc"], "text": m["text"], "query": m.get("expanded") or m["text"],
                         "type": m["type"], "gold": gold[m["id"]], "gold_old": gold[m["id"]],
                         "cands": [(c["id"], c["score"]) for c in m["cands"]]})
    return rows


def replay_old(datasets=core.DATASETS, single: bool = True) -> dict:
    """always / exact ties / tied or below 0.90 with the newest-first first candidate, NIL kept, old ids.
    The old replay sent a single candidate below 0.90 (``single``); the new lists have no single candidates."""
    out = {}
    for d in datasets:
        rows = old_rows(d)
        first = {"first": {r["id"]: r["cands"][0][0] for r in rows if r["cands"]}}
        s = Split(rows, first, read_run(OLD / f"runs/full-test/{d}.test"), ts=("random", "first"), single=single)
        out[d] = {p: s.metrics("first", p, "keep") for p in ("never", "always", "tie", "tie_or_below90")}
        out[d]["distinct_requests_all"] = len(s.requests("always"))
        for p in ("tie", "tie_or_below90"):
            out[d][p]["share_of_all_requests"] = 100 * out[d][p]["requests"] / out[d]["distinct_requests_all"]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("select", "test", "rehearse", "replay-old"))
    ap.add_argument("--run")
    ap.add_argument("--name", default="", help="suffix of the test output, e.g. medgemma for run C")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--results", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    start = time.time()
    if a.command in ("select", "test") and not a.run:
        ap.error("--run is required")
    if a.command == "select":
        print(json.dumps(select(a.run, a.runs, a.results), indent=1))
    elif a.command == "test":
        res = test(a.run, a.runs, a.results, name=a.name)
        print(json.dumps(res["family_a"], indent=1, default=float))
    elif a.command == "rehearse":
        rehearse(core.OUT / "tex/rehearsal/inputs")
    else:
        for d, v in replay_old().items():
            print(d, {p: (round(m["acc_old"], 2), m["requests"], round(m.get("share_of_all_requests", 100), 1))
                      for p, m in v.items() if isinstance(m, dict)}, "all requests", v["distinct_requests_all"])
    print(f"{time.time() - start:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
