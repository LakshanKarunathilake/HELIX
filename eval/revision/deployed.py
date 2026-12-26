"""E9: "HELIX as deployed". Acc@1 of the released tool's pre-selection when nobody reviews it (test split).

The tool's own functions are taken from git (``REV``) and run offline: the KB server's search (``search`` and
``_neighbours`` of ``kb/search_sapbert_index.py``, ``_result_to_eltool`` of ``kb/server.py``), the API's
``_fuse_candidates`` and ``_pick_best`` (``api/main.py``) and the graph rule ``optimize_selection`` with ``_IdMap``
(``eltool/graph_client.py``). Only the model and Neo4j are replaced: query vectors come from
eval/out/type-filter/vectors (encoded as the server does), relations from MRREL 2025AA (the live graph is the 2020AA
build). No service is started or called. Steps, one process each (faiss and torch never meet):
  python -m eval.revision.deployed encode   # the few test texts without a stored vector (torch, as encode.py)
  python -m eval.revision.deployed search   # the server's search on the IVF indexes, mmap (takes the .heavy lock)
  python -m eval.revision.deployed graph    # MRCONSO/MRREL for the returned concepts
  python -m eval.revision.deployed run      # scores -> results/deployed.json
Intermediate files go to WORK (scratch, rebuilt by the first two steps).
"""
from __future__ import annotations

import ast
import json
import logging
import os
import pickle
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from eval import paths

from . import core

REV = "2c5ca98"        # main on 2026-12-16; the files used here are the same in d97e7b8, the version in use then
DEPLOYED = "d97e7b8"
WORK = Path(os.environ.get("DEPLOYED_WORK", core.OUT / "work/deployed"))
INDEX = {"medmentions": paths.INDEX["umls"],
         "bc5cdr-chem": paths.INDEX["mesh"],
         "bc5cdr-dis": paths.INDEX["mesh"]}
VECTORS = core.MAIN / "eval/out/type-filter/vectors"
POOLS = core.MAIN / "eval/out/typescope"                    # the server's own answers, top_k=100, cached 2026-11
SEMGROUPS = paths.SEMGROUPS
TOP_K = 10             # KBConfig.top_k default; every repo session uses 10
TIE_THRESHOLD = 0.02   # SessionConfig.score_tie_threshold
PIN, MARGIN = 0.90, 0.02
TOP_N = 10             # max(5, llm_top_n=10) in _graph_optimize
DRAWS = 50             # tie orders for the graph rule's expected value (Monte Carlo)
BC5CDR_GROUP = {"Chemical": "CHEM", "Disease": "DISO"}
FILES = {"search": "kb/search_sapbert_index.py", "server": "kb/server.py", "api": "api/main.py",
         "graph": "eltool/graph_client.py"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -- the released code ------------------------------------------------------------------------------------------------

def source(path: str, rev: str = REV) -> str:
    return subprocess.run(["git", "-C", str(paths.ROOT), "show", f"{rev}:{path}"], check=True, capture_output=True,
                          text=True).stdout


USED = (("search", ("_neighbours", "search"), "SAPBERTIndexSearcher"), ("server", ("_result_to_eltool",), None),
        ("api", ("_fuse_candidates", "_pick_best"), None),
        ("graph", ("_NON_ALNUM", "_norm_label", "id_parts", "_IdMap"), None),
        ("graph", ("optimize_selection",), "Neo4jGraphClient"))


def _nodes(path: str, names: tuple[str, ...], cls: str | None, rev: str) -> list:
    tree = ast.parse(source(path, rev))
    body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else tree.body
    name = lambda n: n.targets[0].id if isinstance(n, ast.Assign) else getattr(n, "name", None)
    nodes = [n for n in body if name(n) in names]
    assert sorted(map(name, nodes)) == sorted(names), (path, names)
    return nodes


def used_code(rev: str) -> str:
    """The source of every released function, class and constant this module runs, at ``rev``."""
    return "\n".join(ast.unparse(n) for key, names, cls in USED for n in _nodes(FILES[key], names, cls, rev))


def released(path: str, names: tuple[str, ...], cls: str | None = None, rev: str = REV, **env) -> dict:
    """The named top-level functions, classes and constants of a file at ``rev`` (or methods of ``cls``), executed
    on their own. ``env`` supplies the module globals they use."""
    ns = {"Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "np": np, "defaultdict": defaultdict,
          "time": time, "logger": logging.getLogger("released"), "re": __import__("re"), **env}
    exec(compile(ast.Module(body=_nodes(path, names, cls, rev), type_ignores=[]), f"{rev}:{path}", "exec"), ns)
    return {n: ns[n] for n in names}


def api_functions() -> dict:
    return released(FILES["api"], ("_fuse_candidates", "_pick_best"))


class OfflineGraph:
    """The tool's graph client with Neo4j replaced by MRREL: ``optimize_selection`` and ``_IdMap`` are the released
    code; ``_edges_among`` asks the same question (edges among the given ids, linked through any id part, never
    between ids that share a part) of a node graph whose nodes are id parts."""

    def __init__(self, cuis: dict[str, set], rel: dict[str, set]):
        g = released(FILES["graph"], ("_NON_ALNUM", "_norm_label", "id_parts", "_IdMap"))
        self.IdMap = g["_IdMap"]
        self._optimize = released(FILES["graph"], ("optimize_selection",), cls="Neo4jGraphClient",
                                  _norm_label=g["_norm_label"])["optimize_selection"]
        self.cuis, self.rel, self._cache = cuis, rel, {}

    def related(self, p: str, q: str) -> bool:
        a, b = self.cuis.get(p, set()), self.cuis.get(q, set())
        return p != q and not a & b and any(y in self.rel.get(x, ()) for x in a for y in b)

    def _edges_among(self, ids: list[str]) -> list[tuple[str, str]]:
        key = tuple(sorted(ids))
        if key not in self._cache:
            m = self.IdMap(ids)
            rows = [{"source": p, "target": q} for i, p in enumerate(m.keys) for q in m.keys[i + 1:]
                    if self.related(p, q)]
            self._cache[key] = sorted({(min(r["source"], r["target"]), max(r["source"], r["target"]))
                                       for r in m.lift(rows)})
        return self._cache[key]

    def optimize_selection(self, *args, **kw) -> dict:
        return self._optimize(self, *args, **kw)


# -- step 1: the KB server's search, offline ---------------------------------------------------------------------------

def stored_vectors(ds: str) -> dict[str, np.ndarray]:
    z = np.load(VECTORS / f"{ds}.npz", allow_pickle=True)
    vecs = dict(zip(z["texts"].tolist(), z["vecs"]))
    extra = WORK / f"{ds}.extra.npz"
    if extra.exists():
        z = np.load(extra, allow_pickle=True)
        vecs.update(zip(z["texts"].tolist(), z["vecs"]))
    return vecs


def encode():
    """Texts with a quote character were stored in CSV-quoted form by the type-filter run; encode them as written,
    with that run's own functions (PubMedBERT + adapter, CLS, padded to max_length, L2-normalised)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tf_encode", VECTORS.parent / "encode.py")
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    WORK.mkdir(parents=True, exist_ok=True)
    for ds in core.DATASETS:
        z = np.load(VECTORS / f"{ds}.npz", allow_pickle=True)
        missing = sorted({r["text"] for r in core.load(ds, "test")} - set(z["texts"].tolist()))
        log(ds, len(missing), "texts to encode", missing[:3])
        if missing:
            config = json.load(open(f"{INDEX[ds]}_config.json"))
            tok, model, dev = enc.load_model(config)
            vecs = enc.embed(missing, tok, model, dev, config["max_length"])
            np.savez(WORK / f"{ds}.extra.npz", texts=np.array(missing, dtype=object), vecs=vecs)


class Searcher:
    """SAPBERTIndexSearcher with the model replaced by stored query vectors; ``search``/``_neighbours`` are released."""

    def __init__(self, index, metadata, config, vecs: dict[str, np.ndarray]):
        self.index, self.metadata, self.index_config, self.vecs = index, metadata, config, vecs

    def _load_model(self):
        pass

    def _generate_single_embedding(self, text, max_length=16):
        return self.vecs[text].copy()


def bind_searcher(faiss) -> None:
    fns = released(FILES["search"], ("_neighbours", "search"), cls="SAPBERTIndexSearcher", faiss=faiss)
    Searcher._neighbours, Searcher.search = fns["_neighbours"], fns["search"]


def to_candidate(item: dict) -> SimpleNamespace:
    """What KBClient.query makes of one server result (after the JSON round trip, a float score)."""
    return SimpleNamespace(id=str(item["id"]), score=float(item["score"]) if item["score"] is not None else None,
                           semantic_groups=str(item.get("semantic_groups") or ""))


def search():
    import faiss
    WORK.mkdir(parents=True, exist_ok=True)
    bind_searcher(faiss)
    to_eltool = released(FILES["server"], ("_result_to_eltool",))["_result_to_eltool"]
    lock = core.OUT / ".heavy"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            log("waiting for .heavy")
            time.sleep(60)
    try:
        for path in dict.fromkeys(INDEX.values()):
            index = faiss.read_index(f"{path}.faiss", faiss.IO_FLAG_MMAP)
            assert faiss.extract_index_ivf(index).nprobe == 1 and faiss.extract_index_ivf(index).nlist == 1000
            metadata = pickle.load(open(f"{path}_metadata.pkl", "rb"))
            config = json.load(open(f"{path}_config.json"))
            log(path.name, len(metadata), "names, groups:", [m.get("semantic_groups") for m in metadata[:200000:20000]])
            for ds in [d for d, p in INDEX.items() if p == path]:
                vecs = stored_vectors(ds)
                texts = sorted({r["text"] for r in core.load(ds, "test")})
                missing = [t for t in texts if t not in vecs]
                assert not missing, missing[:5]
                s = Searcher(index, metadata, config, vecs)
                out = {t: [to_eltool(r) for r in s.search(t, k=TOP_K, return_scores=True)] for t in texts}
                out = {t: [{"id": c["id"], "score": c["score"], "semantic_groups": c["semantic_groups"]} for c in v]
                       for t, v in out.items()}
                pickle.dump(out, open(WORK / f"{ds}.tool.pkl", "wb"))
                log(ds, len(texts), "texts,", sum(map(len, out.values())) / len(out), "concepts per text")
            del metadata, index
    finally:
        lock.rmdir()


def tool_lists(ds: str) -> dict[str, list]:
    return pickle.load(open(WORK / f"{ds}.tool.pkl", "rb"))


# -- step 2: relations of the returned concepts ------------------------------------------------------------------------

def kind(ds: str) -> str:
    return "umls" if ds == "medmentions" else "mesh"


def graph():
    """Per index: {id part: CUIs} (a UMLS id is its CUI; a MeSH id through MRCONSO, SAB MSH or OMIM, as in the
    revision KB), undirected CUI relations (MRREL without SIB) and the degree of every returned concept."""
    ids = {k: set() for k in ("umls", "mesh")}
    for ds in core.DATASETS:
        ids[kind(ds)] |= {c["id"] for v in tool_lists(ds).values() for c in v}
    parts = {k: {p for c in v for p in core.id_parts(c)} for k, v in ids.items()}
    cuis = {"umls": {p: {p} for p in parts["umls"]}, "mesh": {}}
    with open(core.META / "MRCONSO.RRF", encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            if c[11] in ("MSH", "OMIM") and c[13] in parts["mesh"]:
                cuis["mesh"].setdefault(c[13], set()).add(c[0])
    for k in ids:
        log(k, len(ids[k]), "concepts,", len(parts[k]), "id parts,", len(cuis[k]), "with a CUI")
    wanted = set().union(*cuis["umls"].values(), *cuis["mesh"].values())
    rel: dict[str, set] = defaultdict(set)
    near: dict[str, set] = defaultdict(set)
    with open(core.META / "MRREL.RRF", encoding="utf-8") as f:
        for line in f:
            a, _, _, r, b = line.split("|", 5)[:5]
            if r == "SIB" or a == b or a not in wanted:
                continue
            near[a].add(b)
            if b in wanted:
                rel[a].add(b)
                rel[b].add(a)
    tuis: dict[str, set] = defaultdict(set)
    with open(core.META / "MRSTY.RRF", encoding="utf-8") as f:
        for line in f:
            c = line.split("|", 2)
            if c[0] in wanted:
                tuis[c[0]].add(c[1])
    sg = semgroups()
    out = {}
    for k in ids:
        degree, groups = {}, {}
        for c in ids[k]:
            mine = set().union(*(cuis[k].get(p, set()) for p in core.id_parts(c)))
            degree[c] = len(set().union(*(near.get(x, set()) for x in mine)) - mine)
            groups[c] = "|".join(sorted({sg[t] for x in mine for t in tuis.get(x, ()) if t in sg}))
        out[k] = {"cuis": cuis[k], "degree": degree, "groups": groups}
    out["rel"] = dict(rel)
    pickle.dump(out, open(WORK / "graph.pkl", "wb"))
    log("relations among", len(rel), "CUIs")


# -- step 3: scoring ---------------------------------------------------------------------------------------------------

def semgroups() -> dict[str, str]:
    with open(SEMGROUPS, encoding="utf-8") as f:
        return {p[2]: p[0] for p in (line.rstrip("\n").split("|") for line in f) if len(p) > 2}


def group_of(ds: str, mtype: str, groups: dict[str, str]) -> str:
    return groups.get(mtype, "") if ds == "medmentions" else BC5CDR_GROUP[mtype]


def shuffled(cands: list, rng: random.Random, value=None) -> list:
    """The list with every tie (core.tie_groups) in random order, or by ``value`` (largest first, rest random)."""
    out = []
    for g in core.tie_groups(cands):
        g = list(g)
        rng.shuffle(g)
        if value:
            g.sort(key=lambda c: -value(c[0]))
        out += g
    return out


def expected_group_pick(cands: list, groups: dict[str, str], etype: str, gold: set, threshold: float = TIE_THRESHOLD):
    """Chance that _pick_best is right when ties are in random order: the first tie group within ``threshold`` that
    holds a candidate of the type gives a uniform pick among those candidates; none, a uniform pick of the leaders."""
    if not cands:
        return 0.0
    top = cands[0][1]
    for g in core.tie_groups(cands):
        if top - g[0][1] > threshold:
            break
        match = [c for c, _ in g if etype and etype in groups.get(c, "").replace(",", "|").split("|")]
        if match:
            return sum(core.correct(c, gold) for c in match) / len(match)
    first = core.tie_groups(cands)[0]
    return sum(core.correct(c, gold) for c, _ in first) / len(first)


def graph_picks(rows: list[dict], lists: dict[str, list], client: OfflineGraph, margin: float = MARGIN) -> dict:
    """Auto-match over every document with nothing saved: the released optimize_selection on the fused top TOP_N."""
    picks, stats = {}, defaultdict(int)
    by_doc = defaultdict(list)
    for i, r in enumerate(rows):
        by_doc[r["doc"]].append(i)
    for doc, idxs in by_doc.items():
        mc = [(i, lists[rows[i]["id"]][:TOP_N]) for i in idxs if lists[rows[i]["id"]]]
        res = client.optimize_selection(mc, fixed={}, pin_threshold=PIN, switch_margin=margin,
                                        labels={i: rows[i]["text"] for i in idxs})
        for i in idxs:
            picks[rows[i]["id"]] = res["selections"].get(str(i))
        for k in ("changed", "free"):
            stats[k] += res.get(k, 0)
    return {"picks": picks, **stats}


def accuracy(rows: list[dict], values: dict[str, float]) -> dict:
    lo, hi = core.interval(core.by_doc(rows, values))
    return {"acc": round(100 * sum(values[r["id"]] for r in rows) / len(rows), 2), "ci95": [round(lo, 2), round(hi, 2)]}


def scored(rows, picks: dict, gold: str) -> dict[str, float]:
    return {r["id"]: float(core.correct(picks.get(r["id"]), r[gold])) for r in rows}


def tie_facts(rows: list[dict], lists: dict[str, list], pool: dict[str, list]) -> dict:
    tied = [r for r in rows if len(core.leaders({"cands": lists[r["id"]]})) > 1]
    num = lambda c: int("".join(ch for ch in c.split("|")[-1] if ch.isdigit()) or 0)
    newest = sum(core.leaders({"cands": lists[r["id"]]})[0] ==
                 max(core.leaders({"cands": lists[r["id"]]}), key=num) for r in tied)
    cut = sum(len(core.leaders({"cands": pool[r["text"]]})) > len(core.leaders({"cands": lists[r["id"]]}))
              for r in tied if r["text"] in pool)
    return {"mentions": len(rows), "empty_lists": sum(not lists[r["id"]] for r in rows), "tied_at_top": len(tied),
            "tied_first_is_highest_id_number": newest,
            "tied_top_group_cut_by_10_names (vs the server's 100-name answer)": cut,
            "mean_concepts_per_list": round(sum(len(lists[r["id"]]) for r in rows) / len(rows), 2)}


def server_pool(ds: str) -> dict[str, list]:
    """The server's own cached answers (top_k=100 names), {text: [(id, score)]}: an independent route to the lists."""
    out = {}
    with open(POOLS / f"{ds}.pool.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["label"]] = [(c[0], c[1]) for c in d["cands"]]
    return out


HYPO = "group preference if the index carried MRSTY groups and the type column the group code (not deployed)"


def evaluate(ds: str, api: dict, client: OfflineGraph, degree: dict, groups: dict, mrsty: dict) -> dict:
    rows = core.load(ds, "test")
    raw = tool_lists(ds)
    dense = {r["id"]: [to_candidate(c) for c in raw[r["text"]]] for r in rows}
    fused = {k: api["_fuse_candidates"](v, []) for k, v in dense.items()}
    lists = {k: [(c.id, c.score) for c in v] for k, v in fused.items()}
    regrouped = {k: [SimpleNamespace(id=c.id, score=c.score, semantic_groups=mrsty.get(c.id, "")) for c in v]
                 for k, v in dense.items()}
    pool = server_pool(ds)
    prefix = sum([c for c, _ in pool.get(r["text"], [])[:len(lists[r["id"]])]] == [c for c, _ in lists[r["id"]]]
                 for r in rows)

    first = {k: (v[0][0] if v else None) for k, v in lists.items()}
    pick_as_configured = {r["id"]: getattr(api["_pick_best"](dense[r["id"]], [], r["type"], TIE_THRESHOLD), "id", None)
                          for r in rows}
    pick_group = {r["id"]: getattr(api["_pick_best"](regrouped[r["id"]], [], group_of(ds, r["type"], groups),
                                                     TIE_THRESHOLD), "id", None) for r in rows}
    g = graph_picks(rows, lists, client)
    g10 = graph_picks(rows, lists, client, margin=0.10)

    def draws(value=None) -> dict[str, dict]:
        """Graph rule with the ties of the tool's input re-ordered; chance of a right pick over DRAWS orders."""
        tot = {gold: defaultdict(float) for gold in ("gold", "gold_old")}
        for d in range(DRAWS):
            rng = random.Random(core.SEED + d)
            relist = {r["id"]: [(c.id, c.score) for c in api["_fuse_candidates"](
                [SimpleNamespace(id=c, score=s) for c, s in shuffled(lists[r["id"]], rng, value)], [])] for r in rows}
            p = graph_picks(rows, relist, client)["picks"]
            for gold in tot:
                for k, v in scored(rows, p, gold).items():
                    tot[gold][k] += v / DRAWS
        return {gold: dict(v) for gold, v in tot.items()}

    seeded = {r["id"]: core.neutral_order({**r, "cands": lists[r["id"]]}) for r in rows}
    g_seeded = graph_picks(rows, seeded, client)["picks"]
    g_random, g_degree = draws(), draws(lambda c: degree.get(c, 0))
    rowlike = lambda r, gold: {"cands": lists[r["id"]], gold: r[gold]}

    out = {"n": len(rows), "documents": len({r["doc"] for r in rows}), "split": "test",
           "lists": "as the tool gets them: mention text as written, dense search of 10 names at nprobe 1 in the "
                    "full index (UMLS 2025AA / MeSH), one entry per concept (<= 10)",
           "graph": "MRREL 2025AA without SIB (live tool: Neo4j, MRREL 2020AA build)",
           "lists_equal_prefix_of_server_cache": prefix, "facts": tie_facts(rows, lists, pool),
           "candidates_with_semantic_groups_in_the_index": sum(bool(c.semantic_groups) for v in dense.values()
                                                               for c in v),
           "group_preference_changed_as_deployed": sum(pick_as_configured[k] != first[k] for k in first),
           "group_preference_changed_hypothetical": sum(pick_group[k] != first[k] for k in first),
           "graph_rule_changed": g["changed"], "graph_rule_free": g["free"],
           "graph_rule_changed_margin_0.10": g10["changed"]}
    for gold, label in (("gold", "updated"), ("gold_old", "old")):
        val = lambda picks: scored(rows, picks, gold)
        res = {
            "as returned (newest first)": {
                "first candidate": accuracy(rows, val(first)),
                "group preference as deployed (type column as in the sessions)": accuracy(rows, val(pick_as_configured)),
                HYPO: accuracy(rows, val(pick_group)),
                "graph rule (Auto-match, nothing saved)": accuracy(rows, val(g["picks"])),
                "graph rule, margin 0.10 (stored in the old MedMentions session)": accuracy(rows, val(g10["picks"])),
                "Auto-annotate step 1 then step 2 (step 2 keeps saved rows)": accuracy(rows, val(pick_as_configured)),
            },
            "neutral order (expected over tie orders)": {
                "first candidate": accuracy(rows, {r["id"]: core.expected_pick(rowlike(r, gold), lambda c: 0, gold)
                                                   for r in rows}),
                HYPO: accuracy(rows, {
                    r["id"]: expected_group_pick(lists[r["id"]], mrsty, group_of(ds, r["type"], groups), r[gold])
                    for r in rows}),
                f"graph rule (mean of {DRAWS} tie orders)": accuracy(rows, g_random[gold]),
            },
            "seeded tie order (core.neutral_order, one draw)": {
                "first candidate": accuracy(rows, val({k: (v[0][0] if v else None) for k, v in seeded.items()})),
                "graph rule": accuracy(rows, val(g_seeded)),
            },
            "ties by degree (rest random, expected)": {
                "first candidate": accuracy(rows, {r["id"]: core.expected_pick(rowlike(r, gold),
                                                                               lambda c: degree.get(c, 0), gold)
                                                   for r in rows}),
                f"graph rule (mean of {DRAWS} orders of equal degree)": accuracy(rows, g_degree[gold]),
            },
        }
        first_neutral = {r["id"]: core.expected_pick(rowlike(r, gold), lambda c: 0, gold) for r in rows}
        res["differences"] = {
            "first: neutral - as returned": core.compare_values(rows, first_neutral, val(first)),
            "graph rule: neutral - as returned": core.compare_values(rows, g_random[gold], val(g["picks"])),
            "graph rule - first, as returned": core.compare_values(rows, val(g["picks"]), val(first)),
            "graph rule - first, neutral": core.compare_values(rows, g_random[gold], first_neutral),
        }
        out[label] = res
    out["ids"] = "updated: old ids plus NLM/MRCUI replacements (core.load); old: as annotated"
    return out


def run():
    api = api_functions()
    kb = pickle.load(open(WORK / "graph.pkl", "rb"))
    clients = {k: OfflineGraph(kb[k]["cuis"], kb["rel"]) for k in ("umls", "mesh")}
    groups = semgroups()
    results = {"code": {f: subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", f"{REV}:{f}"], check=True,
                                          capture_output=True, text=True).stdout.strip() for f in FILES.values()},
               "rev": REV, "deployed_rev": DEPLOYED,
               "settings": {"top_k_names": TOP_K, "nprobe": 1, "score_tie_threshold": TIE_THRESHOLD,
                            "pin_threshold": PIN, "switch_margin": MARGIN, "graph_top_n": TOP_N, "draws": DRAWS,
                            "seed": core.SEED}}
    for ds in core.DATASETS:
        t = time.time()
        results[ds] = evaluate(ds, api, clients[kind(ds)], kb[kind(ds)]["degree"], groups, kb[kind(ds)]["groups"])
        log(ds, f"{time.time() - t:.0f}s", json.dumps({k: {m: v["acc"] for m, v in results[ds]["updated"][k].items()}
                                                       for k in results[ds]["updated"] if k != "differences"}))
    path = core.OUT / "results/deployed.json"
    path.write_text(json.dumps(results, indent=1))
    log("wrote", path)


if __name__ == "__main__":
    {"encode": encode, "search": search, "graph": graph, "run": run}[sys.argv[1]]()
