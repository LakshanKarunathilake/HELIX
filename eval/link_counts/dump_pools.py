"""TRAIN/DEV ONLY. Dump the frozen 'abbrev' top-10 pools (type-scoped, abbreviation-expanded,
full index) with gold, for the headroom analysis. Run from the root of the repository: python -m eval.link_counts.dump_pools"""
import os
import pickle
from types import SimpleNamespace

from eval import paths
from eval.run_hint_analysis import prepare

OUT = paths.OUT / "trained-graph"
OUT.mkdir(parents=True, exist_ok=True)
META = str(paths.UMLS_META)
os.chdir(paths.DATA_ROOT)               # the loaders read eval/out/ relative to it

for ds in ("bc5cdr-chem", "bc5cdr-dis", "medmentions"):
    for split in ("train", "dev"):
        assert split != "test"
        a = SimpleNamespace(dataset=ds, split=split, index="full", k=10, umls_meta=META,
                            semgroups=str(paths.SEMGROUPS),
                            bc5cdr_pubtator=str(paths.CDR_PUBTATOR))
        p = prepare(a)
        ms, kb, tuis_of = p["ms"], p["kb"], p["tuis_of"]
        rows = []
        for m, surf in zip(ms, p["surfaces"]):
            r = m["row"]
            rows.append(dict(doc=r["document_id"], span=r["entity_span"], text=r["entity_text"],
                             type=r["entity_type"], expanded=m["expanded"], gold=m["gold"],
                             cands=m["abbrev"], surf=surf,
                             exact_type=[int(r["entity_type"] in tuis_of.get(c, ())) for c, _ in m["abbrev"]]))
        ids = {c for m in rows for c, _ in m["cands"]} | {g for m in rows for g in m["gold"]}
        sub = {"cuis": {i: kb["cuis"].get(i, set()) for i in ids},
               "nnames": {i: len(kb["names"].get(i, ())) for i in ids}}
        pickle.dump({"rows": rows, "kb": sub}, open(OUT / f"{ds}.{split}.pool.pkl", "wb"))
        print(ds, split, len(rows), "mentions", flush=True)
