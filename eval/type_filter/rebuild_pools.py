"""TRAIN/DEV ONLY. Rebuild the trained re-ranker's candidate lists (the frozen 'abbrev' top-10:
abbreviation-expanded query, type-scoped, full index) with exact search restricted to the
mention's dataset type BEFORE ranking, instead of nprobe-1 search filtered afterwards.

The old lists in eval/out/trained-graph/ are left untouched; the new ones go to
eval/out/trained-graph-exact/ in the same format (plus candidate names in kb["names"], since the
old name cache in typescope/ only covers the old candidates).

Run from the repository root, each step in its own process (faiss and torch crash together):
  python eval/type_filter/rebuild_pools.py queries      # mentions + query texts (no torch/faiss)
  python eval/type_filter/encode.py --pools             # query vectors (torch)
  python eval/type_filter/rebuild_pools.py search       # exact type-filtered top 100 (faiss)
  python eval/type_filter/rebuild_pools.py dump         # pool files + comparison (no torch/faiss)
"""
from __future__ import annotations

import json
import pickle
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import META, OUT, OUT_ROOT, SEMGROUPS, TYPESCOPE, paths  # noqa: E402
PW = OUT / "pools"
NEW = OUT_ROOT / "trained-graph-exact"
OLD = OUT_ROOT / "trained-graph"
DATASETS = ("bc5cdr-chem", "bc5cdr-dis", "medmentions")
SPLITS = ("train", "dev")
K = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def queries():
    """Same mentions, gold and abbreviation expansions as the old dump (dump_pools.py)."""
    from eval.run_hint_analysis import prepare
    PW.mkdir(parents=True, exist_ok=True)
    meta = str(META)
    for ds in DATASETS:
        texts = set()
        for split in SPLITS:
            assert split != "test"
            a = SimpleNamespace(dataset=ds, split=split, index="full", k=K, umls_meta=meta,
                                semgroups=str(SEMGROUPS),
                                bc5cdr_pubtator=str(paths.CDR_PUBTATOR))
            p = prepare(a)
            rows = []
            for m, surf in zip(p["ms"], p["surfaces"]):
                r = m["row"]
                q = m["expanded"] or r["entity_text"]
                texts.add(q)
                rows.append(dict(doc=r["document_id"], span=r["entity_span"], text=r["entity_text"],
                                 type=r["entity_type"], expanded=m["expanded"], gold=m["gold"],
                                 old_cands=m["abbrev"], surf=surf, query=q))
            pickle.dump(rows, open(PW / f"{ds}.{split}.mentions.pkl", "wb"))
            log(f"{ds} {split}: {len(rows)} mentions, {sum(1 for r in rows if r['expanded'])} expanded, "
                f"{p['unfetched']} expansions had no old pool (old list fell back to the raw text)")
        json.dump(sorted(texts), open(PW / f"{ds}.texts.json", "w"))
        log(f"{ds}: {len(texts)} query texts")


def search():
    import faiss
    import numpy as np
    sys.path.insert(0, str(HERE))
    from common import INDEX, Net, Schemes, dedupe, load_types
    from search import reconstruct_all
    net = Net()
    for ds in DATASETS:
        kb = "umls" if ds == "medmentions" else "mesh"
        rows = [r for s in SPLITS for r in pickle.load(open(PW / f"{ds}.{s}.mentions.pkl", "rb"))]
        sch = Schemes(ds, net, {})
        concepts, vec_concept, cbits = load_types(kb)
        name_bits = cbits[vec_concept]
        z = np.load(OUT / f"vectors/{ds}.pools.npz", allow_pickle=True)
        row_of = {t: i for i, t in enumerate(z["texts"].tolist())}
        Q = np.ascontiguousarray(z["vecs"], dtype=np.float32)
        index = faiss.read_index(f"{INDEX[kb]}.faiss")
        X = reconstruct_all(faiss.extract_index_ivf(index))
        del index
        pairs = sorted({(r["query"], sch.key("S1", {"entity_type": r["type"]})) for r in rows})
        groups = {}
        for i, (_, key) in enumerate(pairs):
            groups.setdefault(key, []).append(i)
        out, t = {}, time.time()
        for key, idx in groups.items():
            if key:
                sub = np.flatnonzero(net_mask(net, sch, key, name_bits))
                Xs = X[sub]
            else:
                sub, Xs = None, X
            D, I = faiss.knn(Q[[row_of[pairs[i][0]] for i in idx]], Xs, 300, metric=faiss.METRIC_INNER_PRODUCT)
            if sub is not None:
                I = np.where(I >= 0, sub[np.maximum(I, 0)], -1)
            c, s = dedupe(I, D, vec_concept)
            for j, i in enumerate(idx):
                out[pairs[i]] = [(str(concepts[cc]), float(ss)) for cc, ss in zip(c[j], s[j]) if cc >= 0]
        pickle.dump(out, open(PW / f"{ds}.exact100.pkl", "wb"))
        log(f"{ds}: {len(pairs)} query+type pairs, {len(groups)} types, {time.time() - t:.0f}s")
        del X


def net_mask(net, sch, key, name_bits):
    from common import mask_for
    return mask_for(net.bits(sch.allowed(key)), name_bits)


def norm(s: str) -> str:            # as eval/run_hint_analysis.norm
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def kb_slice(ids_umls: set, ids_mesh: set) -> tuple[dict, dict]:
    """names and CUIs per id, read from MRCONSO the way run_hint_analysis.load_kb does."""
    meta = META
    parts = lambda c: {p for p in c.split("|") if p}
    pu = {p for c in ids_umls for p in parts(c)}
    pm = {p for c in ids_mesh for p in parts(c)}
    names = {"umls": {}, "mesh": {}}
    cuis = {"umls": {}, "mesh": {}}
    with open(meta / "MRCONSO.RRF", encoding="utf-8") as f:
        for line in f:
            cols = line.split("|")
            if cols[1] == "ENG" and cols[0] in pu:
                names["umls"].setdefault(cols[0], set()).add(norm(cols[14]))
                cuis["umls"].setdefault(cols[0], set()).add(cols[0])
            if cols[11] in ("MSH", "OMIM") and cols[13] in pm:
                names["mesh"].setdefault(cols[13], set()).add(norm(cols[14]))
                cuis["mesh"].setdefault(cols[13], set()).add(cols[0])
    for kb, ids in (("umls", ids_umls), ("mesh", ids_mesh)):
        for c in ids:
            if "|" in c:
                names[kb][c] = set().union(*(names[kb].get(p, set()) for p in parts(c)))
                cuis[kb][c] = set().union(*(cuis[kb].get(p, set()) for p in parts(c)))
    return names, cuis


def dump():
    sys.path.insert(0, str(HERE))
    from common import META, Net, load_cui_tuis
    NEW.mkdir(parents=True, exist_ok=True)
    net = Net()
    mentions = {(ds, s): pickle.load(open(PW / f"{ds}.{s}.mentions.pkl", "rb")) for ds in DATASETS for s in SPLITS}
    exact = {ds: pickle.load(open(PW / f"{ds}.exact100.pkl", "rb")) for ds in DATASETS}
    key = lambda ds, t: ("T:" + t) if ds == "medmentions" else ("G:CHEM" if t == "Chemical" else "G:DISO")
    for (ds, s), rows in mentions.items():
        for r in rows:
            r["cands"] = exact[ds][(r["query"], key(ds, r["type"]))][:K]
    ids = {kb: set() for kb in ("umls", "mesh")}
    for (ds, s), rows in mentions.items():
        kb = "umls" if ds == "medmentions" else "mesh"
        for r in rows:
            ids[kb] |= {c for c, _ in r["cands"]} | set(r["gold"])
    log("reading MRCONSO for names and CUIs...")
    names, cuis = kb_slice(ids["umls"], ids["mesh"])
    tuis = load_cui_tuis(META / "MRSTY.RRF", ids["umls"])
    mesh_t = json.load(open(TYPESCOPE / "mesh_tuis.json"))
    report = {}
    for (ds, s), rows in mentions.items():
        kb = "umls" if ds == "medmentions" else "mesh"
        out = []
        for r in rows:
            def tu(c):
                return tuis.get(c, set()) if kb == "umls" else set().union(*(set(mesh_t.get(p, ())) for p in c.split("|")))
            out.append(dict(doc=r["doc"], span=r["span"], text=r["text"], type=r["type"], expanded=r["expanded"],
                            gold=r["gold"], cands=r["cands"], surf=r["surf"],
                            exact_type=[int(r["type"] in tu(c)) for c, _ in r["cands"]]))
        need = {c for r in out for c, _ in r["cands"]} | {g for r in out for g in r["gold"]}
        sub = {"cuis": {i: cuis[kb].get(i, set()) for i in need},
               "nnames": {i: len(names[kb].get(i, ())) for i in need},
               "names": {i: names[kb].get(i, set()) for i in need}}
        pickle.dump({"rows": out, "kb": sub}, open(NEW / f"{ds}.{s}.pool.pkl", "wb"))
        report[f"{ds}.{s}"] = compare(rows)
        log(f"{ds} {s}: {json.dumps(report[f'{ds}.{s}'])}")
    json.dump(report, open(NEW / "rebuild_comparison.json", "w"), indent=1)


def compare(rows) -> dict:
    parts = lambda c: {p for p in c.split("|") if p}

    def rank(cands, gold):
        for i, (c, _) in enumerate(cands, 1):
            if parts(c) & gold:
                return i
        return None
    n = len(rows)
    ro = [rank(r["old_cands"], r["gold"]) for r in rows]
    rn = [rank(r["cands"], r["gold"]) for r in rows]
    pct = lambda xs, k: round(100 * sum(1 for x in xs if x and x <= k) / n, 2)
    return {"n": n, "old_acc1": pct(ro, 1), "new_acc1": pct(rn, 1), "old_acc10": pct(ro, 10), "new_acc10": pct(rn, 10),
            "gained_in_top10": sum(1 for a, b in zip(ro, rn) if not a and b),
            "lost_from_top10": sum(1 for a, b in zip(ro, rn) if a and not b),
            "old_short_lists": sum(1 for r in rows if len(r["old_cands"]) < K),
            "new_short_lists": sum(1 for r in rows if len(r["cands"]) < K),
            "same_list": sum(1 for r in rows if [c for c, _ in r["old_cands"]] == [c for c, _ in r["cands"]])}


if __name__ == "__main__":
    {"queries": queries, "search": search, "dump": dump}[sys.argv[1]]()
