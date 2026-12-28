"""Write next to a debate snapshot what the relation experiments need from UMLS and the search
encoder: named, directed relations and the concepts the graph could add. Runs on the machine
with UMLS; eval.debate.relexp then needs only these files.

  python -m eval.debate.relsnap --data-root . --snapshots S... --umls-meta "$UMLS_META" \\
      --semgroups SemGroups.txt --adapter sapbert-mesh-adapter
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

from .data import Snapshot, id_parts, independent, same_concept, write_jsonl

TOP_PER_ANCHOR = 3          # the best 3 overall are always among each anchor's best 3
MAX_NAMES_PER_LINK = 4
REL_WORDS = {"PAR": "is parent of", "CHD": "is child of", "RB": "is broader than",
             "RN": "is narrower than", "SY": "is a synonym of"}


def relation_name(rel: str, rela: str) -> str:
    """How MRREL's second concept relates to its first."""
    return rela.replace("_", " ") if rela else REL_WORDS.get(rel, "is related to")


def read_links(lines, wanted: set[str]) -> dict[tuple[str, str], set]:
    """{(subject CUI, object CUI): {(name, code)}}. An MRREL row reads CUI2 -> CUI1."""
    out: dict[tuple[str, str], set] = {}
    for line in lines:
        c = line.split("|", 8)
        obj, rel, subject, rela = c[0], c[3], c[4], c[7]
        if rel != "SIB" and obj != subject and obj in wanted and subject in wanted:
            out.setdefault((subject, obj), set()).add((relation_name(rel, rela), rel))
    return out


def concept_links(ids: list[str], cuis_of, links: dict) -> list[list]:
    """[[subject id, object id, [names], [codes]]] among concept ids."""
    holders: dict[str, set[str]] = {}
    for cid in set(ids):
        for cui in cuis_of(cid):
            holders.setdefault(cui, set()).add(cid)
    cuis = {cid: cuis_of(cid) for cid in set(ids)}
    found: dict[tuple[str, str], set] = {}
    for (x, y), pairs in links.items():
        for a in holders.get(x, ()):
            for b in holders.get(y, ()):
                if not same_concept(a, b, cuis):
                    found.setdefault((a, b), set()).update(pairs)
    out = []
    for (a, b), pairs in sorted(found.items()):
        # "is related to" says nothing beside a more specific relation
        names = sorted({n for n, _ in pairs} - {"is related to"}) or ["is related to"]
        out.append([a, b, names[:MAX_NAMES_PER_LINK], sorted({code for _, code in pairs})])
    return out


def build(data_root: Path, folders: list[Path], meta: Path, semgroups: Path, adapter: str,
          report=print) -> None:
    from eval.run_graph_expansion import Encoder, read_names, read_relations
    from eval.run_type_scoped_baseline import build_scope, load_rows

    from .snapshot import concept_texts, definitions, semantic_types

    os.chdir(data_root)
    tracks = []
    for folder in folders:
        snap = Snapshot.load(folder)
        track, split = folder.name.rsplit(".", 1)
        rows = load_rows(track)
        scope, cand_tuis, _ = build_scope(track, rows, meta, semgroups)
        type_of = {f"{track}:{r['document_id']}:{r['entity_span']}": r["entity_type"] for r in rows}
        kb = pickle.load(open(f"eval/out/typescope/{track}.full.{split}.kb.pkl", "rb"))
        tracks.append((folder, track, snap, scope, cand_tuis, type_of, kb["cuis"]))

    def of_candidate(cid: str, kb_cuis: dict) -> set[str]:
        got = set(kb_cuis.get(cid, ()))
        for p in id_parts(cid):
            got |= set(kb_cuis.get(p, ()))
        return got

    seeds = {c for _, _, snap, *_, kb in tracks for m in snap.mentions.values()
             for x in m["cands"] for c in of_candidate(x["id"], kb)}
    report(f"reading relations of {len(seeds)} candidate concepts")
    related = read_relations(meta / "MRREL.RRF", seeds)
    near = set().union(*related.values()) if related else set()
    report(f"reading names of {len(near)} neighbouring concepts")
    umls_names, cui_codes, mesh_names = read_names(meta / "MRCONSO.RRF", near | seeds)
    code_cuis: dict[str, set] = {}
    for cui, codes in cui_codes.items():
        for code in codes:
            code_cuis.setdefault(code, set()).add(cui)
    encoder = Encoder(adapter)

    for folder, track, snap, scope, cand_tuis, type_of, kb_cuis in tracks:
        is_umls = track == "medmentions"
        names_of = umls_names if is_umls else mesh_names

        def cuis_of(cid, kb_cuis=kb_cuis, is_umls=is_umls):
            got = of_candidate(cid, kb_cuis)
            if not got:
                got = {cid} if is_umls else set(code_cuis.get(cid, ()))
            return got

        neighbour_cache: dict[tuple[str, str], set] = {}

        def neighbours(anchor: str, mtype: str, is_umls=is_umls, names_of=names_of,
                       scope=scope, cand_tuis=cand_tuis, cuis_of=cuis_of):
            key = (anchor, mtype)
            if key not in neighbour_cache:
                cuis = set().union(set(), *(related.get(x, set()) for x in cuis_of(anchor)))
                ids = cuis if is_umls else set().union(set(), *(cui_codes.get(c, set()) for c in cuis))
                neighbour_cache[key] = {i for i in ids if i in names_of
                                        and scope.compatible(mtype, cand_tuis(i, ""))}
            return neighbour_cache[key]

        added, wanted_ids = [], set()
        n_docs = len(snap.by_doc)
        for n, (doc, mids) in enumerate(snap.by_doc.items(), 1):
            plans = []
            for mid in mids:
                m = snap.mentions[mid]
                label = m.get("expanded") or m["text"]
                have = set().union(set(), *(id_parts(c["id"]) for c in m["cands"]))
                anchors = {c["id"] for o in mids if o != mid and independent(m, snap.mentions[o])
                           for c in snap.mentions[o]["cands"]}
                mtype = type_of[mid.split("#")[0]]
                plans.append((mid, label, {a: neighbours(a, mtype) - have for a in anchors}))
            encoder.embed({label for _, label, _ in plans}
                          | {name for *_, found in plans for ids in found.values()
                             for i in ids for name in names_of[i].values()})
            for mid, label, found in plans:
                pool = set().union(set(), *found.values())
                score = dict(encoder.rank(label, {i: list(names_of[i].values()) for i in pool}))
                best = {a: [[i, round(float(score[i]), 4)] for i in
                            sorted(ids, key=lambda i: (-score[i], i))[:TOP_PER_ANCHOR]]
                        for a, ids in sorted(found.items()) if ids}
                added.append({"mention": mid, "anchors": best})
                wanted_ids |= {i for got in best.values() for i, _ in got}
            if n % 50 == 0 or n == n_docs:
                report(f"[{track}] neighbours ranked for {n}/{n_docs} documents")

        report(f"[{track}] describing {len(wanted_ids)} concepts that could be added")
        umls_ids = {i for i in wanted_ids if i.startswith("C") and i[1:].isdigit() and len(i) == 8}
        lookup = concept_texts(meta / "MRCONSO.RRF", umls_ids, wanted_ids - umls_ids)
        add_cuis = {c for i in wanted_ids for c in cuis_of(i)}
        defs = definitions(meta / "MRDEF.RRF", add_cuis)
        type_names, cui_types = semantic_types(meta / "MRSTY.RRF")
        concepts = []
        for cid in sorted(wanted_ids):
            mine = sorted(cuis_of(cid))
            tuis = sorted({t for c in mine for t in cui_types.get(c, ())})
            label, aliases = lookup.get(cid, (cid, []))
            concepts.append({"id": cid, "label": label, "aliases": aliases,
                             "types": ", ".join(type_names.get(t, t) for t in tuis),
                             "type_names": [type_names.get(t, t) for t in tuis],
                             "definition": next((defs[c] for c in mine if c in defs), "")})

        pools = {}
        for doc, mids in snap.by_doc.items():
            ids = [c["id"] for mid in mids for c in snap.mentions[mid]["cands"]]
            extra = [i for r in added if r["mention"] in set(mids)
                     for got in r["anchors"].values() for i, _ in got]
            pools[doc] = (set(ids), set(extra))
        all_cuis = {c for own, extra in pools.values() for i in own | extra for c in cuis_of(i)}
        report(f"[{track}] reading named relations of {len(all_cuis)} concepts")
        with open(meta / "MRREL.RRF", encoding="utf-8") as f:
            named = read_links(f, all_cuis)
        by_subject: dict[str, list] = {}
        for pair in named:
            by_subject.setdefault(pair[0], []).append(pair)
        docs = []
        for doc, (own, extra) in pools.items():
            ids = own | extra
            local = {p: named[p] for i in ids for c in cuis_of(i) for p in by_subject.get(c, ())}
            # only pairs touching a candidate the document already has are ever shown
            docs.append({"doc": doc, "links": [l for l in concept_links(list(ids), cuis_of, local)
                                               if l[0] in own or l[1] in own]})
        write_jsonl(folder / "links.jsonl", docs)
        write_jsonl(folder / "added.jsonl", added)
        write_jsonl(folder / "concepts.jsonl", concepts)
        report(f"[{track}] wrote links, added and concepts to {folder}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.debate.relsnap")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--snapshots", nargs="+", required=True)
    ap.add_argument("--umls-meta", required=True)
    ap.add_argument("--semgroups", required=True)
    ap.add_argument("--adapter", required=True)
    a = ap.parse_args(argv)
    build(Path(a.data_root).resolve(), [Path(s).resolve() for s in a.snapshots],
          Path(a.umls_meta).resolve(), Path(a.semgroups).resolve(),
          str(Path(a.adapter).resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
