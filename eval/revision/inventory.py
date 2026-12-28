"""E10: corpora, indexes and graph inventory (descriptive statistics, no models).

Each part is its own process (the UMLS name table and the 63 million relation rows are large):
  python -m eval.revision.inventory corpora   # corpora, generalisation, Table 1 check (needs the lists)
  python -m eval.revision.inventory index     # UMLS and MeSH indexes, gold coverage, ambiguity
  python -m eval.revision.inventory graph     # MRREL 2025AA: UMLS and the MeSH part
Results are merged into results/inventory.json.
"""
from __future__ import annotations

import csv
import json
import pickle
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval import paths

from . import core

RESULT = core.OUT / "results" / "inventory.json"
METADATA = {kb: Path(f"{p}_metadata.pkl") for kb, p in paths.INDEX.items()}
KB_OF = {"medmentions": "umls", "bc5cdr-chem": "mesh", "bc5cdr-dis": "mesh"}
BASE = 10 ** 7                      # CUIs are C + 7 digits, so a pair fits in one int64
META_NOTE = dict(lists="strong lists (eval/out/revision/lists)", id_scoring="updated ids (old or new matches), old reported beside",
                 tie_handling="not applicable (no candidate lists are scored)", unlinked="mentions without a gold id are excluded; none exist in the lists")


def norm(s: str) -> str:
    """Lower-case, punctuation to spaces."""
    return " ".join(re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", s).casefold()).split())


def amb_bin(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else ">10"


BINS = ("0", "1", "2", "3-5", "6-10", ">10")


def summary(v) -> dict:
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def pct(x, n) -> float:
    return 100.0 * x / n


def concepts(rows: list[dict], mapping: dict[str, set[str]]) -> set[str]:
    """Distinct concepts with every retired id replaced by its current one (kept as it is when there is none)."""
    return {n for r in rows for g in r["gold_old"] for n in mapping.get(g, {g})}


# -- corpora ----------------------------------------------------------------------------------------------------------

def unseen(train: list[dict], rows: list[dict]) -> dict:
    """Share of mentions whose concept (old or new id) or normalized wording is absent from train."""
    seen_c = set().union(*(r["gold"] for r in train))
    seen_w = {norm(r["text"]) for r in train}
    n = len(rows)
    return {"concept_not_in_train": pct(sum(not (r["gold"] & seen_c) for r in rows), n),
            "wording_not_in_train": pct(sum(norm(r["text"]) not in seen_w for r in rows), n),
            "concept_or_wording_not_in_train": pct(sum(not (r["gold"] & seen_c) or norm(r["text"]) not in seen_w for r in rows), n)}


def corpus_stats(rows: list[dict], mapping: dict[str, set[str]]) -> dict:
    per_doc = Counter(r["doc"] for r in rows)
    length = [len(r["text"].split()) for r in rows]
    n = len(rows)
    return {"mentions": n, "documents": len(per_doc),
            "concepts_updated": len(concepts(rows, mapping)), "concepts_old": len(set().union(*(r["gold_old"] for r in rows))),
            "wordings": len({norm(r["text"]) for r in rows}),
            "mentions_per_document": {k: v for k, v in summary(list(per_doc.values())).items() if k in ("mean", "median", "p25", "p75", "max")},
            "mention_length_words": {k: v for k, v in summary(length).items() if k in ("mean", "median", "p25", "p75", "max")},
            "abbreviation_long_form_share": pct(sum(bool(r["expanded"]) for r in rows), n),
            "several_gold_ids_share": pct(sum(len(r["gold_old"]) > 1 for r in rows), n)}


def corpora() -> dict:
    out = {"corpora": {}, "generalisation": {}, "table1_check": {}}
    for ds in core.DATASETS:
        mapping = core.id_mapping(ds)
        rows = {sp: core.load(ds, sp) for sp in core.SPLITS}
        out["corpora"][ds] = {sp: corpus_stats(r, mapping) for sp, r in rows.items()}
        out["generalisation"][ds] = {sp: unseen(rows["train"], rows[sp]) for sp in ("dev", "test")}
        out["table1_check"][ds] = table1_check(ds, rows)
    return out


def table1_check(ds: str, rows: dict) -> dict:
    """The counts of paper/journal/tables/tab-datasets.tex, and the same counts recomputed from the raw mention
    files of the earlier checks (a different source: eval/out/typescope/<dataset>.mentions.tsv)."""
    paper = {"medmentions": (122241, 40884, 40157), "bc5cdr-chem": (5159, 5304, 5355), "bc5cdr-dis": (4150, 4228, 4363)}[ds]
    csv.field_size_limit(10 ** 9)
    with open(core.MAIN / f"eval/out/typescope/{ds}.mentions.tsv", encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    linked = lambda r: any(i.replace("UMLS:", "").strip() not in ("", "-1") for i in (r["gold"] or "").split("|"))
    from_raw = tuple(sum(r["split"] == sp and linked(r) for r in raw) for sp in core.SPLITS)
    unlinked = tuple(sum(r["split"] == sp and not linked(r) for r in raw) for sp in core.SPLITS)
    docs_raw = tuple(len({r["document_id"] for r in raw if r["split"] == sp and linked(r)}) for sp in core.SPLITS)
    from_lists = tuple(len(rows[sp]) for sp in core.SPLITS)
    return {"paper_table": paper, "from_lists": from_lists, "from_raw_mentions_file": from_raw,
            "unlinked_in_raw_file": unlinked, "documents_lists": tuple(len({r["doc"] for r in rows[sp]}) for sp in core.SPLITS),
            "documents_raw": docs_raw, "equal": paper == from_lists == from_raw}


# -- indexes ----------------------------------------------------------------------------------------------------------

def name_stats(entries) -> dict:
    """entries: (entity id, name) per index entry. Concept = entity id as stored (a composite id is one concept)."""
    raw, strings = Counter(), defaultdict(set)
    for cid, text in entries:
        raw[cid] += 1
        strings[norm(text)].add(cid)
    r = np.array(list(raw.values()))
    shared = sum(len(v) > 1 for v in strings.values())
    return {"concepts": len(raw), "names": int(r.sum()), "distinct_strings": len(strings),
            "names_per_concept": {k: v for k, v in summary(r).items() if k in ("mean", "median", "p95", "max")},
            "one_name_share": pct((r == 1).sum(), len(r)), "shared_string_share": pct(shared, len(strings)),
            "shared_string_count": shared, "max_concepts_per_string": max(len(v) for v in strings.values())}


def ambiguity(rows: list[dict], s2c: dict[str, set[str]], field: str) -> dict:
    """field = "text" (the mention as written) or "query" (long form if the document defines one)."""
    n = len(rows)
    found = [s2c.get(norm(r[field]), set()) for r in rows]
    bins = Counter(amb_bin(len(c)) for c in found)
    has = [any(core.id_parts(c) & r["gold"] for c in cs) for r, cs in zip(rows, found)]
    has_old = [any(core.id_parts(c) & r["gold_old"] for c in cs) for r, cs in zip(rows, found)]
    return {"bins": {k: pct(bins[k], n) for k in BINS}, "gold_has_exact_name": pct(sum(has), n),
            "gold_has_exact_name_old_ids": pct(sum(has_old), n),
            "matches_two_or_more": pct(sum(len(c) >= 2 for c in found), n)}


def coverage(rows: list[dict], inv: set[str], mapping: dict[str, set[str]]) -> dict:
    n = len(rows)
    old, new = {g for r in rows for g in r["gold_old"]}, concepts(rows, mapping)
    return {"mentions_old_ids": pct(sum(bool(r["gold_old"] & inv) for r in rows), n),
            "mentions_updated_ids": pct(sum(bool(r["gold"] & inv) for r in rows), n),
            "concepts_old_ids": pct(len(old & inv), len(old)), "concepts_updated_ids": pct(len(new & inv), len(new)),
            "n_concepts_old": len(old), "n_concepts_updated": len(new)}


def index() -> dict:
    out = {}
    for kb, path in METADATA.items():
        with open(path, "rb") as f:
            meta = pickle.load(f)
        meta = meta if isinstance(meta, list) else [meta[i] for i in range(len(meta))]
        key = next(k for k in ("processed_text", "primary_alias") if k in meta[0])
        entries = [(str(e["entity_id"]), str(e[key])) for e in meta]
        del meta
        s2c = defaultdict(set)
        for cid, text in entries:
            s2c[norm(text)].add(cid)
        inv = {p for cid, _ in entries for p in core.id_parts(cid)}
        res = {"index": name_stats(entries), "composite_ids": sum("|" in c for c in {c for c, _ in entries}),
               "index_ids_including_parts": len(inv), "gold_coverage": {}, "ambiguity": {}}
        for ds in [d for d in core.DATASETS if KB_OF[d] == kb]:
            mapping = core.id_mapping(ds)
            res["gold_coverage"][ds], res["ambiguity"][ds] = {}, {}
            for sp in core.SPLITS:
                rows = core.load(ds, sp)
                res["gold_coverage"][ds][sp] = coverage(rows, inv, mapping)
                res["ambiguity"][ds][sp] = {f: ambiguity(rows, s2c, f) for f in ("text", "query")}
                res["ambiguity"][ds][sp]["n"] = len(rows)
        out[kb] = res
        del entries, s2c
    return {"indexes": out}


# -- graph ------------------------------------------------------------------------------------------------------------

DEGREE_BINS = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 100), (101, 1000), (1001, 10 ** 9))


def degree_summary(deg: np.ndarray) -> dict:
    s = {k: v for k, v in summary(deg).items() if k in ("mean", "median", "p95", "max")}
    s["bins"] = {f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 10 ** 9 else f">{lo - 1}": pct(((deg >= lo) & (deg <= hi)).sum(), len(deg))
                 for lo, hi in DEGREE_BINS}
    return s


def components(x: np.ndarray, y: np.ndarray) -> tuple[int, float, int]:
    """(number, share of nodes in the largest, nodes) of the undirected graph with edges x[i]-y[i]."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nodes, ix = np.unique(np.concatenate([x, y]), return_inverse=True)
    n = len(nodes)
    m = coo_matrix((np.ones(len(x), np.int8), (ix[:len(x)], ix[len(x):])), shape=(n, n))
    k, lab = connected_components(m, directed=False)
    return int(k), pct(np.bincount(lab).max(), n), n


def link_stats(a, b, rel, rel_names) -> dict:
    """Distinct undirected links, per relation type, degree (distinct neighbours) and components. a, b: id arrays."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    rel = np.asarray(rel)
    loops = a == b
    lo, hi = np.minimum(a, b)[~loops], np.maximum(a, b)[~loops]
    rel = rel[~loops]
    key = np.unique(lo * BASE + hi)
    x, y = key // BASE, key % BASE
    nodes = np.unique(np.concatenate([x, y]))
    deg = np.bincount(np.searchsorted(nodes, np.concatenate([x, y])), minlength=len(nodes))
    k, share, n = components(x, y)
    per = {name: int(len(np.unique(lo[rel == i] * BASE + hi[rel == i]))) for i, name in enumerate(rel_names)}
    return {"distinct_links": int(len(key)), "linked_concepts": int(len(nodes)), "self_loops_dropped": int(loops.sum()),
            "links_per_relation": per, "degree": degree_summary(deg), "components": k, "largest_component_share": share}


def read_mrrel() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], int]:
    from array import array
    a, b, r, names, rows = array("i"), array("i"), array("b"), {}, 0
    with open(core.META / "MRREL.RRF", "rb") as f:
        for line in f:
            p = line.split(b"|", 5)
            rows += 1
            a.append(int(p[0][1:])); b.append(int(p[4][1:])); r.append(names.setdefault(p[3].decode(), len(names)))
    return np.frombuffer(a, np.int32), np.frombuffer(b, np.int32), np.frombuffer(r, np.int8), list(names), rows


def indexed_degrees(entity_ids, deg: np.ndarray) -> np.ndarray:
    """Degree of each distinct indexed concept (the metadata has one entry per name, so repeats are dropped)."""
    return np.array([deg[int(c[1:])] for c in sorted(set(map(str, entity_ids)))])


def mesh_view(cuis: set[int], a, b, rel, rel_names, concepts: dict[str, set[int]]) -> dict:
    """The MeSH part of the graph. A MeSH concept is an index concept; it is linked through its CUIs.
    induced: links with both ends among MeSH CUIs. touching: links with at least one such end (ends anywhere in UMLS).
    degree_in_umls: distinct neighbours of a MeSH CUI in all of UMLS; degree_induced: neighbours that are also MeSH CUIs."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    inset = np.zeros(max(int(a.max()), int(b.max()), max(cuis)) + 1, bool)
    inset[list(cuis)] = True
    keep = a != b
    a, b, rel = a[keep], b[keep], np.asarray(rel)[keep]
    both, touch = inset[a] & inset[b], inset[a] | inset[b]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = np.unique(lo[touch] * BASE + hi[touch])
    x, y = key // BASE, key % BASE
    ids = np.array(sorted(cuis))
    deg_all = np.zeros(len(ids), np.int64)
    for end in (x, y):
        m = inset[end]
        deg_all += np.bincount(np.searchsorted(ids, end[m]), minlength=len(ids))
    ind = inset[x] & inset[y]
    deg_in = np.zeros(len(ids), np.int64)
    for end in (x[ind], y[ind]):
        deg_in += np.bincount(np.searchsorted(ids, end), minlength=len(ids))
    dall = dict(zip(ids.tolist(), deg_all.tolist()))
    din = dict(zip(ids.tolist(), deg_in.tolist()))
    isolated = lambda d: pct(sum(all(d[c] == 0 for c in cs) for cs in concepts.values()), len(concepts))
    return {"mesh_cuis": len(cuis), "mesh_concepts": len(concepts),
            "induced": link_stats(a[both], b[both], rel[both], rel_names),
            "links_touching": int(len(key)),
            "degree_in_umls": degree_summary(deg_all), "degree_induced": degree_summary(deg_in),
            "concepts_with_no_link_any": isolated(dall), "concepts_with_no_link_induced": isolated(din)}


def graph() -> dict:
    a, b, r, names, rows = read_mrrel()
    out = {"mrrel_rows": rows, "relations": names, "umls": link_stats(a, b, r, names)}
    with open(METADATA["umls"], "rb") as f:
        meta = pickle.load(f)
    pairs = np.unique(np.minimum(a, b).astype(np.int64)[a != b] * BASE + np.maximum(a, b).astype(np.int64)[a != b])
    deg = np.zeros(BASE + 1, np.int64)
    for end in (pairs // BASE, pairs % BASE):
        deg += np.bincount(end, minlength=len(deg))
    d = indexed_degrees((e["entity_id"] for e in (meta if isinstance(meta, list) else meta.values())), deg)
    del meta
    out["umls"]["indexed_concepts"] = len(d)
    out["umls"]["indexed_isolated_share"] = pct((d == 0).sum(), len(d))
    out["umls"]["indexed_degree"] = degree_summary(d)
    # MeSH index concept -> CUIs through MRCONSO (source MSH or OMIM, code = id), any language
    mesh = pickle.load(open(METADATA["mesh"], "rb"))
    mesh_ids = {str(e["entity_id"]) for e in (mesh if isinstance(mesh, list) else mesh.values())}
    del mesh
    parts = {p for c in mesh_ids for p in core.id_parts(c)}
    cui_of: dict[str, set[int]] = defaultdict(set)
    with open(core.META / "MRCONSO.RRF", encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            if c[11] in ("MSH", "OMIM") and c[13] in parts:
                cui_of[c[13]].add(int(c[0][1:]))
    concepts_ = {cid: set().union(*(cui_of.get(p, set()) for p in core.id_parts(cid))) for cid in mesh_ids}
    nocui = [c for c, v in concepts_.items() if not v]
    cuis = set().union(*concepts_.values())
    view = mesh_view(cuis, a, b, r, names, {c: v for c, v in concepts_.items() if v})
    view["mesh_concepts_without_cui"] = len(nocui)
    view["definition"] = ("MeSH index concept (entity id, composite ids kept whole) -> CUIs from MRCONSO rows with SAB MSH or OMIM "
                          "whose CODE is one of its id parts; unit of the graph is the CUI; concepts without a CUI are left out")
    out["mesh"] = view
    return {"graph": out}


# -- run ----------------------------------------------------------------------------------------------------------------

def save(part: dict) -> None:
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    old.update(part)
    old["meta"] = META_NOTE
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(old, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))


if __name__ == "__main__":
    part = {"corpora": lambda: corpora(), "index": index, "graph": graph}[sys.argv[1]]()
    save(part)
    print(json.dumps(part, indent=1, default=str)[:6000])
