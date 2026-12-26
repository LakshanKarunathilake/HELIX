"""Read MRREL once: every row between two candidate CUIs (train+dev pools of all three datasets),
keeping REL, RELA and direction. Row c1|..|REL|c2|..|RELA reads  c2 --RELA--> c1."""
import pickle
from collections import Counter, defaultdict

from eval import paths

D = paths.OUT / "trained-graph"
MRREL = paths.UMLS_META / "MRREL.RRF"
W = set()
for f in D.glob("*.pool.pkl"):
    assert ".test." not in f.name
    kb = pickle.load(open(f, "rb"))["kb"]
    for s in kb["cuis"].values():
        W |= s
print("candidate CUIs", len(W), flush=True)
edges = defaultdict(set)   # (c1, c2) -> {(REL, RELA)}
deg = Counter()
lab = {}
n = 0
with open(MRREL, encoding="utf-8") as fh:
    for line in fh:
        n += 1
        c1, _, _, rel, c2, _, _, rela = line.split("|", 8)[:8]
        if c1 not in W or rel == "SIB" or c1 == c2:
            continue
        deg[c1] += 1
        if c2 in W:
            k = (rel, rela)
            edges[(c1, c2)].add(lab.setdefault(k, k))
print("rows", n, "edges", len(edges), flush=True)
pickle.dump({"edges": {k: frozenset(v) for k, v in edges.items()}, "deg": dict(deg)},
            open(D / "rel_rela.pkl", "wb"))
