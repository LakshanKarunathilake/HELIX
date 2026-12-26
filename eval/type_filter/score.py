"""Step 4: score every run of a dataset, plus the sanity checks.

  python score.py <dataset> [...]     -> results/<dataset>.runs.tsv, results/<dataset>.types.tsv,
                                         results/<dataset>.checks.json
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict


from common import (OUT, TYPESCOPE, SPLITS, Net, Schemes, gold_ids, gold_tui_map, id_parts,
                    load_mentions, load_run, load_types, DATASETS)

KS = (1, 10, 64, 100)


def scheme_of(run: str) -> str:
    m = re.search(r"\.(S\d)", run)
    return m.group(1)


def rank_of(ids: list[str], gold: set) -> int | None:
    for r, cid in enumerate(ids, 1):
        if id_parts(cid) & gold:
            return r
    return None


def metrics(recs: list[dict]) -> dict:
    n = len(recs)
    out = {"n": n}
    for k in KS:
        out[f"acc@{k}"] = round(100 * sum(1 for r in recs if r["rank"] and r["rank"] <= k) / n, 2)
    out["mrr"] = round(100 * sum(1 / r["rank"] for r in recs if r["rank"]) / n, 2)
    out["empty"] = sum(1 for r in recs if r["n"] == 0)
    out["gold_excluded"] = sum(1 for r in recs if r["excluded"])
    return out


def score_dataset(ds: str) -> None:
    net = Net()
    rows = [r for r in load_mentions(ds) if gold_ids(r["gold"])]
    gt = gold_tui_map(ds, net, rows)
    schemes = Schemes(ds, net, gt)
    concepts, _, _ = load_types(DATASETS[ds])
    runs = sorted(p.name[len(ds) + 1:-4] for p in (OUT / "runs").glob(f"{ds}.*.pkl"))
    table, per_type, ranks = [], [], {}
    for run in runs:
        R = load_run(ds, run)
        scheme = scheme_of(run)
        row = {k: i for i, k in enumerate(map(tuple, R["keys"]))}
        by_split, by_type = defaultdict(list), defaultdict(list)
        rk = []
        for r in rows:
            key = schemes.key(scheme, r)
            i = row[(r["entity_text"], key)]
            cs = R["concepts"][i]
            ids = [concepts[c] for c in cs if c >= 0]
            gold = gold_ids(r["gold"])
            allowed = schemes.allowed(key)
            g_t = set().union(*(gt.get(g, set()) for g in gold))
            rec = {"rank": rank_of(ids, gold), "n": len(ids),
                   "excluded": bool(allowed is not None and g_t and not (g_t & allowed))}
            by_split[r["split"]].append(rec)
            by_type[(r["split"], r["entity_type"])].append(rec)
            rk.append(rec["rank"])
        ranks[run] = rk
        for split in SPLITS:
            table.append({"run": run, "scheme": scheme, "split": split, **metrics(by_split[split])})
        for (split, t), recs in sorted(by_type.items()):
            per_type.append({"run": run, "split": split, "type": t, **metrics(recs)})
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    for name, data in (("runs", table), ("types", per_type)):
        with open(OUT / f"results/{ds}.{name}.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), delimiter="\t")
            w.writeheader()
            w.writerows(data)
    checks = sanity(ds, rows, runs, table, ranks)
    json.dump(checks, open(OUT / f"results/{ds}.checks.json", "w"), indent=1)
    print(f"\n=== {ds} ===")
    print(f"{'run':24} {'split':5} {'n':>6} {'@1':>6} {'@10':>6} {'@64':>6} {'@100':>6} {'mrr':>6} {'empty':>6} {'gold excl':>9}")
    for t in table:
        print(f"{t['run']:24} {t['split']:5} {t['n']:6} {t['acc@1']:6} {t['acc@10']:6} {t['acc@64']:6} "
              f"{t['acc@100']:6} {t['mrr']:6} {t['empty']:6} {t['gold_excluded']:9}")
    print(json.dumps(checks, indent=1))


def sanity(ds, rows, runs, table, ranks) -> dict:
    out = {}
    tab = {(t["run"], t["split"]): t for t in table}
    # 1. encoding parity: nprobe 1, no filter, top-1 equals the cached server pool
    if "ivf.np1.S0" in runs:
        cached = {}
        for line in open(TYPESCOPE / f"{ds}.pool.jsonl", encoding="utf-8"):
            rec = json.loads(line)
            cached[rec["label"]] = [c[0].replace("UMLS:", "") for c in rec["cands"]]
        R = load_run(ds, "ivf.np1.S0")
        concepts = load_types(DATASETS[ds])[0]
        same = n = 0
        for (text, _), cs in zip(R["keys"], R["concepts"]):
            if text in cached and cached[text]:
                n += 1
                same += concepts[cs[0]] == cached[text][0]
        out["1_parity_top1_equal_pct"] = round(100 * same / max(n, 1), 2)
    # 2. filter-after at nprobe 1 from 100 names reproduces the type-scoped baseline
    base = json.load(open(TYPESCOPE / f"{ds}.summary.json"))["by_split"]
    if "ivf.np1.S1after100" in runs:
        out["2_typescope_reproduction"] = {
            s: {"acc@1 here": tab[("ivf.np1.S1after100", s)]["acc@1"], "acc@1 baseline": base[s]["acc1_scoped"],
                "acc@10 here": tab[("ivf.np1.S1after100", s)]["acc@10"], "acc@10 baseline": base[s]["acck_scoped"]}
            for s in SPLITS if s in base}
    # 3. ID filter at nprobe 1,000 equals exact
    if "ivf.np1000.S1before" in runs and "exact.S1" in runs:
        a, b = ranks["ivf.np1000.S1before"], ranks["exact.S1"]
        out["3_ivf_full_scan_vs_exact"] = {
            "same_gold_rank_pct": round(100 * sum(x == y for x, y in zip(a, b)) / len(a), 2),
            "acc@10": [tab[("ivf.np1000.S1before", s)]["acc@10"] for s in SPLITS] +
                      [tab[("exact.S1", s)]["acc@10"] for s in SPLITS]}
    return out


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        score_dataset(ds)
