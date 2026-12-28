"""TRAIN/DEV ONLY. Wrong-document control: does graph support prefer gold over the wrong top-1
as often when the anchors come from a DIFFERENT document of the same split? If yes, the
'separation' is a concept prior (gold concepts are better connected), not document context.
Usage: python -m eval.link_counts.shuffle_ctl medmentions dev
"""
import pickle
import random
import sys
from collections import Counter, defaultdict

from eval import paths

D = paths.OUT / "trained-graph"
ds, split = sys.argv[1], sys.argv[2]
assert split in ("train", "dev")
pool = pickle.load(open(D / f"{ds}.{split}.pool.pkl", "rb"))
rows, cuis = pool["rows"], pool["kb"]["cuis"]
R = pickle.load(open(D / "rel_rela.pkl", "rb"))
adj = defaultdict(dict)
for (c1, c2), labs in R["edges"].items():
    adj[c1][c2] = labs


def parts(c):
    return {p for p in c.split("|") if p}


def same(a, b):
    return a == b or bool(parts(a) & parts(b)) or bool(cuis.get(a, set()) & cuis.get(b, set()))


def related(a, b):
    return any(y in adj.get(x, {}) for x in cuis.get(a, ()) for y in cuis.get(b, ()))


by_doc = defaultdict(list)
for i, m in enumerate(rows):
    by_doc[m["doc"]].append(i)
docs = sorted(by_doc)
rng = random.Random(0)
res = {k: Counter() for k in ("own P-x", "other-doc P-x", "own C-x", "other-doc C-x")}
for d in docs:
    partner = rng.choice([x for x in rng.sample(docs, 5) if x != d] or [docs[0]])
    for i in by_doc[d]:
        m = rows[i]
        cands = [c for c, _ in m["cands"]]
        gpos = next((k for k, c in enumerate(cands) if parts(c) & m["gold"]), None)
        if not gpos:
            continue
        t, g = cands[0], cands[gpos]
        own = [j for j in by_doc[d] if j != i and not (rows[j]["surf"] & m["surf"])]
        oth = [j for j in by_doc[partner] if not (rows[j]["surf"] & m["surf"])]
        for name, js in (("own", own), ("other-doc", oth)):
            P = {rows[j]["cands"][0][0] for j in js if rows[j]["cands"]}
            ok = lambda a: not same(a, g) and not same(a, t)
            sP = {c: sum(1 for a in P if ok(a) and related(c, a)) for c in (g, t)}
            sC = {c: sum(1 for j in js if any(ok(a) and related(c, a) for a, _ in rows[j]["cands"])) for c in (g, t)}
            for key, s in ((f"{name} P-x", sP), (f"{name} C-x", sC)):
                r = res[key]
                r["gold more"] += s[g] > s[t]
                r["gold fewer"] += s[g] < s[t]
                r["both 0"] += s[g] == s[t] == 0
                r["n"] += 1
for k, v in res.items():
    print(ds, split, k, dict(v))
