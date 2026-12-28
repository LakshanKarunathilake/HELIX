"""TRAIN/DEV ONLY. Headroom for a graph re-ranker over the frozen abbrev top-10.

For each mention whose gold is offered but not top-1 ("fixable"), does any graph evidence
separate gold from the wrong top-1? Anchor sets (other mentions of the same document that do
not share the mention's surface text):
  P  their predicted top-1 (what a deployed system has)
  C  all of their candidates (what a GNN over the document candidate graph sees)
  G  their gold (ceiling only, not available at inference)
Relation filters: all REL (no SIB), named (RELA not in '', isa, inverse_isa), and the full
directed (side, REL, RELA) feature vector.
Usage: python -m eval.link_counts.headroom medmentions dev
"""
import json
import pickle
import sys
from collections import Counter, defaultdict

from eval import paths

D = paths.OUT / "trained-graph"
ds, split = sys.argv[1], sys.argv[2]
assert split in ("train", "dev")
pool = pickle.load(open(D / f"{ds}.{split}.pool.pkl", "rb"))
rows, cuis, nnames = pool["rows"], pool["kb"]["cuis"], pool["kb"]["nnames"]
R = pickle.load(open(D / "rel_rela.pkl", "rb"))
adj = defaultdict(dict)
for (c1, c2), labs in R["edges"].items():
    adj[c1][c2] = labs
GENERIC = {"", "isa", "inverse_isa"}
HIER = {"PAR", "CHD", "RB", "RN"}


def parts(c):
    return {p for p in c.split("|") if p}


def hit(c, gold):
    return bool(parts(c) & gold)


_same = {}


def same(a, b):
    k = (a, b)
    if k not in _same:
        _same[k] = _same_raw(a, b)
    return _same[k]


def _same_raw(a, b):
    return a == b or bool(parts(a) & parts(b)) or bool(cuis.get(a, set()) & cuis.get(b, set()))


FILTERS = {
    "all": lambda labs: bool(labs),
    "named": lambda labs: any(rela not in GENERIC for _, _, rela in labs),
    "named-nonhier": lambda labs: any(rela not in GENERIC and rel not in HIER for _, rel, rela in labs),
}

by_doc = defaultdict(list)
for i, m in enumerate(rows):
    by_doc[m["doc"]].append(i)

stats = Counter()
cmp = {f"{A}{x}/{F}": Counter() for A in "PCG" for x in ("", "-x") for F in list(FILTERS) + ["vector"]}
risk = Counter()
enrich = {"gold": Counter(), "wrong": Counter()}
n_gold_c = n_wrong_c = 0
gap_hist = Counter()

for doc, idxs in by_doc.items():
    ids = {c for i in idxs for c, _ in rows[i]["cands"]} | {g for i in idxs for g in rows[i]["gold"]}
    cui2ids = defaultdict(set)
    for c in ids:
        for x in cuis.get(c, ()):
            cui2ids[x].add(c)
    link = defaultdict(lambda: defaultdict(set))   # a -> b -> {(side, REL, RELA)} as seen from a
    for x, aset in cui2ids.items():
        nb = adj.get(x, {})
        if len(nb) < len(cui2ids):
            it = ((y, l) for y, l in nb.items() if y in cui2ids)
        else:
            it = ((y, nb[y]) for y in cui2ids if y in nb)
        for y, labs in it:
            for a in aset:
                for b in cui2ids[y]:
                    if a == b:
                        continue
                    # row c1=x(a) .. c2=y(b): b --RELA--> a
                    link[a][b] |= {("in", r, ra) for r, ra in labs}
                    link[b][a] |= {("out", r, ra) for r, ra in labs}
    ment_of = defaultdict(set)
    for i in idxs:
        for c, _ in rows[i]["cands"]:
            ment_of[c].add(i)
    for i in idxs:
        m = rows[i]
        cands = [c for c, _ in m["cands"]]
        if not cands:
            stats["empty pool"] += 1
            continue
        others = [j for j in idxs if j != i and not (rows[j]["surf"] & m["surf"])]
        P = {rows[j]["cands"][0][0] for j in others if rows[j]["cands"]}
        G = {g for j in others for g in rows[j]["gold"]}
        oset = set(others)

        def labs_to(c, anchors, excl=()):
            out = []
            for a in anchors:
                if not same(c, a) and not any(same(a, e) for e in excl):
                    out.append(link[c].get(a, set()))
            return out

        def support(c, A, F, excl=()):
            if A == "C":
                js = set()
                for d, l in link[c].items():
                    if FILTERS[F](l) and not same(c, d) and not any(same(d, e) for e in excl):
                        js |= ment_of[d]
                return len(js & oset)
            return sum(1 for l in labs_to(c, P if A == "P" else G, excl) if FILTERS[F](l))

        def vector(c, A, excl=()):
            if A == "C":
                per = defaultdict(set)
                for d, l in link[c].items():
                    if not same(c, d) and not any(same(d, e) for e in excl):
                        for j in ment_of[d] & oset:
                            per[j] |= l
                v = Counter()
                for l in per.values():
                    v.update(l)
                return v
            v = Counter()
            for l in labs_to(c, P if A == "P" else G, excl):
                v.update(l)
            return v

        stats["n"] += 1
        gpos = next((k for k, c in enumerate(cands) if hit(c, m["gold"])), None)
        if gpos is None:
            stats["gold not offered"] += 1
            continue
        stats["acc10"] += 1
        # relation enrichment on predicted anchors (learned-weight signal)
        for k, c in enumerate(cands):
            v = vector(c, "P")
            if k == gpos:
                n_gold_c += 1
                enrich["gold"].update(v.keys())
            else:
                n_wrong_c += 1
                enrich["wrong"].update(v.keys())
        if gpos == 0:
            stats["acc1"] += 1
            sc = [s for _, s in m["cands"]]
            near = [k for k in range(1, len(cands)) if sc[0] - sc[k] <= 0.02]
            g0 = support(cands[0], "P", "all")
            for A in "PC":
                for F in ("all", "named"):
                    g0 = support(cands[0], A, F)
                    sup = [support(cands[k], A, F) for k in range(1, len(cands))]
                    risk[f"{A}/{F}: wrong cand in top-10 has more"] += any(x > g0 for x in sup)
                    risk[f"{A}/{F}: wrong cand within 0.02 has more"] += any(sup[k - 1] > g0 for k in near)
            continue
        stats["fixable"] += 1
        t, g = cands[0], cands[gpos]
        gap = m["cands"][0][1] - m["cands"][gpos][1]
        stats["fixable exact tie"] += gap == 0
        stats["fixable gap<=0.02"] += gap <= 0.02
        gap_hist["0" if gap == 0 else "<=.02" if gap <= .02 else "<=.05" if gap <= .05 else "<=.10" if gap <= .1 else ">.10"] += 1
        stats["fixable gold rank 2"] += gpos == 1
        rel_gt = link[t].get(g, set())
        stats["fixable gold & top1 directly related"] += bool(rel_gt)
        stats["fixable gold & top1 hierarchical (PAR/CHD/RB/RN/isa)"] += any(r in HIER or ra in ("isa", "inverse_isa") for _, r, ra in rel_gt)
        stats["fixable gold more KB names"] += nnames.get(g, 0) > nnames.get(t, 0)
        stats["fixable gold exact type, top1 not"] += m["exact_type"][gpos] > m["exact_type"][0]
        stats["fixable no independent other mention"] += not others
        for A, x in [(A, x) for A in "PCG" for x in ("", "-x")]:
            ex = (g, t) if x else ()
            for F in FILTERS:
                sg, st = support(g, A, F, ex), support(t, A, F, ex)
                c = cmp[f"{A}{x}/{F}"]
                c["gold more"] += sg > st
                c["equal, both 0"] += sg == st == 0
                c["equal, >0"] += sg == st > 0
                c["gold fewer"] += sg < st
            if F == "named-nonhier":
                names_more = nnames.get(g, 0) > nnames.get(t, 0)
                sg, st = support(g, A, "all", ex), support(t, A, "all", ex)
                stats[f"sep {A}{x}/all gold more & names do not prefer gold"] += sg > st and not names_more
                stats[f"sep {A}{x}/all gold more & gap>0.02"] += sg > st and gap > 0.02
            vg, vt = vector(g, A, ex), vector(t, A, ex)
            c = cmp[f"{A}{x}/vector"]
            c["both empty"] += not vg and not vt
            c["identical non-empty"] += bool(vg) and vg == vt
            c["differ"] += vg != vt
            c["gold has a key top1 lacks"] += bool(set(vg) - set(vt))

n = stats["n"]
out = {"dataset": ds, "split": split, "stats": dict(stats),
       "acc1": round(100 * stats["acc1"] / n, 2), "acc10": round(100 * stats["acc10"] / n, 2),
       "gap_hist": dict(gap_hist), "cmp": {k: dict(v) for k, v in cmp.items()}, "risk": dict(risk)}
lift = []
for key in set(enrich["gold"]) | set(enrich["wrong"]):
    a, b = enrich["gold"][key], enrich["wrong"][key]
    if a + b >= 30:
        pg, pw = a / n_gold_c, b / n_wrong_c
        lift.append((key, a, b, round(pg / pw, 2) if pw else None))
lift.sort(key=lambda x: (-(x[1] + x[2]), x[0]))
out["enrich_top"] = [[list(k), a, b, l] for k, a, b, l in lift[:25]]
out["enrich_n"] = [n_gold_c, n_wrong_c]
json.dump(out, open(D / f"{ds}.{split}.headroom.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("acc1", "acc10", "stats", "gap_hist", "risk")}, indent=1))
for k, v in out["cmp"].items():
    print(k, v)
print("enrichment (side, REL, RELA): gold-cands-with-key, wrong-cands-with-key, lift  [n gold, n wrong]", out["enrich_n"])
for r in out["enrich_top"]:
    print("  ", r)
