"""E2: the strong candidate lists of every split (full search inside the given type, abbreviation long form as query).

Train and dev reuse eval/out/type-filter/pools (built 2026-12-13 by rebuild_pools.py); test is built here the same way.
Each step is its own process, because faiss and torch crash together:
  python -m eval.revision.build_lists queries   # test mentions and query texts
  python -m eval.revision.build_lists encode    # query vectors (torch)
  python -m eval.revision.build_lists search    # top 100 concepts (faiss, about 45 GB of memory)
  python -m eval.revision.build_lists dump      # lists/<dataset>.<split>.pkl
  python -m eval.revision.build_lists kb        # names, CUIs, distinct neighbours and relations of the candidates
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np

from eval import paths

from . import core

TF = core.MAIN / "eval/out/type-filter"
TF_CODE = paths.ROOT / "eval/type_filter"
WORK = core.LISTS / "work"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def type_key(dataset: str, mtype: str) -> str:
    return f"T:{mtype}" if dataset == "medmentions" else ("G:CHEM" if mtype == "Chemical" else "G:DISO")


def queries():
    os.chdir(core.MAIN)
    from eval.run_hint_analysis import prepare
    WORK.mkdir(parents=True, exist_ok=True)
    for ds in core.DATASETS:
        p = prepare(SimpleNamespace(
            dataset=ds, split="test", index="full", k=10, umls_meta=str(core.META),
            semgroups=str(paths.SEMGROUPS),
            bc5cdr_pubtator=str(paths.CDR_PUBTATOR)))
        rows = [dict(doc=m["row"]["document_id"], span=m["row"]["entity_span"], text=m["row"]["entity_text"],
                     type=m["row"]["entity_type"], expanded=m["expanded"], gold=m["gold"], old_cands=m["abbrev"],
                     query=m["expanded"] or m["row"]["entity_text"]) for m in p["ms"]]
        pickle.dump(rows, open(WORK / f"{ds}.test.mentions.pkl", "wb"))
        texts = sorted({r["query"] for r in rows})
        (WORK / f"{ds}.texts.json").write_text(json.dumps(texts))
        acc = 100 * sum(bool(r["old_cands"]) and core.correct(r["old_cands"][0][0], r["gold"]) for r in rows) / len(rows)
        log(f"{ds}: {len(rows)} mentions, {len(texts)} texts, {sum(bool(r['expanded']) for r in rows)} expanded, "
            f"old-list Acc@1 {acc:.2f}")


def encode():
    sys.path.insert(0, str(TF_CODE))
    from encode import INDEX, embed, load_model
    loaded = {}
    for ds in core.DATASETS:
        config = json.load(open(f"{INDEX[ds]}_config.json"))
        key = (config["model_name"], config["adapter_path"])
        if key not in loaded:
            loaded[key] = load_model(config)
        texts = json.loads((WORK / f"{ds}.texts.json").read_text())
        vecs = embed(texts, *loaded[key], config["max_length"])
        np.savez(WORK / f"{ds}.vectors.npz", texts=np.array(texts, dtype=object), vecs=vecs)
        log(f"{ds}: encoded {len(texts)}")


def search():
    import faiss
    sys.path.insert(0, str(TF_CODE))
    from common import INDEX, Net, Schemes, dedupe, load_types, mask_for
    from search import reconstruct_all
    net = Net()
    for kb, datasets in (("mesh", ("bc5cdr-dis", "bc5cdr-chem")), ("umls", ("medmentions",))):
        concepts, vec_concept, cbits = load_types(kb)
        name_bits = cbits[vec_concept]
        index = faiss.read_index(f"{INDEX[kb]}.faiss")
        X = reconstruct_all(faiss.extract_index_ivf(index))
        del index
        for ds in datasets:
            rows = pickle.load(open(WORK / f"{ds}.test.mentions.pkl", "rb"))
            z = np.load(WORK / f"{ds}.vectors.npz", allow_pickle=True)
            row_of = {t: i for i, t in enumerate(z["texts"].tolist())}
            Q = np.ascontiguousarray(z["vecs"], dtype=np.float32)
            sch = Schemes(ds, net, {})
            groups: dict[str, list[str]] = {}
            for query, mtype in sorted({(r["query"], r["type"]) for r in rows}):
                key = sch.key("S1", {"entity_type": mtype})
                assert key in (type_key(ds, mtype), ""), (key, mtype)
                groups.setdefault(key, []).append(query)
            out, t = {}, time.time()
            for key, texts in groups.items():
                texts = sorted(set(texts))
                sub = np.flatnonzero(mask_for(net.bits(sch.allowed(key)), name_bits)) if key else None
                D, I = faiss.knn(Q[[row_of[x] for x in texts]], X if sub is None else X[sub], 300,
                                 metric=faiss.METRIC_INNER_PRODUCT)
                if sub is not None:
                    I = np.where(I >= 0, sub[np.maximum(I, 0)], -1)
                c, s = dedupe(I, D, vec_concept)
                for x, cc, ss in zip(texts, c, s):
                    out[(x, key)] = [(str(concepts[i]), float(v)) for i, v in zip(cc, ss) if i >= 0]
            pickle.dump(out, open(WORK / f"{ds}.exact100.pkl", "wb"))
            log(f"{ds}: {len(out)} query and type pairs, {len(groups)} types, {time.time() - t:.0f}s")
        del X


def dump():
    for ds in core.DATASETS:
        for split in core.SPLITS:
            folder = WORK if split == "test" else TF / "pools"
            rows = pickle.load(open(folder / f"{ds}.{split}.mentions.pkl", "rb"))
            exact = pickle.load(open(folder / f"{ds}.exact100.pkl", "rb"))
            # ids as in eval/debate/snapshot.py: by position in the document, a repeated span gets "#2"
            ids, seen = {}, Counter()
            for i in sorted(range(len(rows)), key=lambda i: int(rows[i]["span"].split("-")[0])):
                mid = f"{ds}:{rows[i]['doc']}:{rows[i]['span']}"
                seen[mid] += 1
                ids[i] = mid if seen[mid] == 1 else f"{mid}#{seen[mid]}"
            out = [{"id": ids[i], "doc": r["doc"], "span": r["span"], "text": r["text"], "type": r["type"],
                    "expanded": r["expanded"], "query": r["query"], "gold_old": set(r["gold"]),
                    "cands": exact[(r["query"], type_key(ds, r["type"]))]} for i, r in enumerate(rows)]
            assert len({r["id"] for r in out}) == len(out)
            pickle.dump(out, open(core.LISTS / f"{ds}.{split}.pkl", "wb"))
            first = 100 * sum(bool(r["cands"]) and core.correct(r["cands"][0][0], r["gold_old"]) for r in out) / len(out)
            loaded = core.load(ds, split)
            exp = lambda k, g: 100 * sum(core.expected_hit(r, k, g) for r in loaded) / len(loaded)
            log(f"{ds:12} {split:5} n={len(out):6} empty={sum(not r['cands'] for r in out)} ties={sum(len(core.leaders(r)) > 1 for r in out):5}"
                f" | old ids: newest first {first:.2f}, random {exp(1, 'gold_old'):.2f}, @10 {exp(10, 'gold_old'):.2f}"
                f" | updated ids: random {exp(1, 'gold'):.2f}, @10 {exp(10, 'gold'):.2f}, @100 {exp(100, 'gold'):.2f}")


def kb():
    from eval.run_hint_analysis import norm
    ids = {"umls": set(), "mesh": set()}
    for ds in core.DATASETS:
        for split in core.SPLITS:
            for r in core.load(ds, split):
                n = 0
                for g in core.tie_groups(r["cands"]):      # every concept that some tie order puts in the first ten
                    if n >= 10:
                        break
                    ids["umls" if ds == "medmentions" else "mesh"] |= {c for c, _ in g}
                    n += len(g)
    parts = {k: {p for c in v for p in core.id_parts(c)} for k, v in ids.items()}
    names, cuis = ({"umls": {}, "mesh": {}} for _ in range(2))
    with open(core.META / "MRCONSO.RRF", encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            if c[1] == "ENG" and c[0] in parts["umls"]:
                names["umls"].setdefault(c[0], set()).add(norm(c[14]))
                cuis["umls"].setdefault(c[0], set()).add(c[0])
            if c[11] in ("MSH", "OMIM") and c[13] in parts["mesh"]:
                names["mesh"].setdefault(c[13], set()).add(norm(c[14]))
                cuis["mesh"].setdefault(c[13], set()).add(c[0])
    log("names read")
    wanted = {x for k in cuis.values() for v in k.values() for x in v}
    near: dict[str, set] = {}
    rel: dict[str, dict[str, set]] = {}
    with open(core.META / "MRREL.RRF", encoding="utf-8") as f:
        for line in f:
            a, _, _, r, b = line.split("|", 5)[:5]
            if r == "SIB" or a == b or a not in wanted:
                continue
            near.setdefault(a, set()).add(b)
            if b in wanted:
                rel.setdefault(a, {}).setdefault(b, set()).add(r)
    log("relations read")
    for k in ids:
        N, C = {}, {}
        for cid in ids[k]:
            N[cid] = len(set().union(*(names[k].get(p, set()) for p in core.id_parts(cid))))
            C[cid] = set().union(*(cuis[k].get(p, set()) for p in core.id_parts(cid)))
        D = {cid: len(set().union(*(near.get(x, set()) for x in C[cid])) - C[cid]) for cid in ids[k]}
        mine = set().union(*C.values())
        R = {a: {b: t for b, t in rel[a].items() if b in mine} for a in mine if a in rel}
        pickle.dump({"names": N, "cuis": C, "degree": D, "rel": R}, open(core.LISTS / f"{k}.kb.pkl", "wb"))
        log(f"{k}: {len(ids[k])} concepts, {sum(not v for v in C.values())} without a CUI, {sum(not v for v in D.values())} without a link")


if __name__ == "__main__":
    {"queries": queries, "encode": encode, "search": search, "dump": dump, "kb": kb}[sys.argv[1]]()
