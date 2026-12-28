"""Retrieval experiments of the revision.

R1/R2  step by step from today's search to the strong lists; Acc@1, Acc@10, MRR@10 and recall at 1..100 (dev, test)
R3     why a concept is missed from the first ten, strong lists and current lists (dev, test)
E4     dictionary size, MedMentions dev. The gold concepts are put in every dictionary: a diagnostic only.
E6     noisy, missing and coarse types (dev, test, all corpora)

Every list is scored with ties at random (expected value, core.expected_hit), updated ids, old ids beside.
Three steps, each its own process (this module never imports torch):
  python -m eval.revision.retrieval prepare   # current lists from the KB-server cache, confusable concepts (light)
  python -m eval.revision.retrieval search    # exact searches of E4 and E6 (faiss; UMLS matrix loaded once, .heavy lock)
  python -m eval.revision.retrieval score     # results/retrieval.json, dictionary_size.json, type_noise.json
Intermediate files go to WORK (env RETRIEVAL_WORK).
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from eval import paths

from . import core
from .build_lists import type_key

TF = core.MAIN / "eval/out/type-filter"
sys.path.insert(0, str(paths.ROOT / "eval/type_filter"))
from common import INDEX, NAMES, POOL, Net, Schemes, dedupe, load_run, load_types, mask_for  # noqa: E402

WORK = Path(os.environ.get("RETRIEVAL_WORK", core.OUT / "work/retrieval"))
RESULTS = core.OUT / "results"
HEAVY = core.OUT / ".heavy"
SPLITS = ("dev", "test")
KB = {"medmentions": "umls", "bc5cdr-dis": "mesh", "bc5cdr-chem": "mesh"}
KS = (1, 2, 3, 5, 10, 20, 50, 100)
NOISE, SEEDS = (5, 10, 20), (0, 1, 2)
SIZES = (50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000)
REASONS = ("not_in_index", "removed_by_type", "partial_search_missed", "ranked_11_100", "not_in_first_100")

# R1: (setting, run, query, search depth, type filter). Runs from eval/out/type-filter/runs (mention text as query).
STEPS = [("partial search, no type", "ivf.np1.S0", "mention text", "1 list", "none"),
         ("partial search, type after", "ivf.np1.S1after100", "mention text", "1 list", "after 100 names"),
         ("full search, no type", "exact.S0", "mention text", "full", "none"),
         ("full search, inside type", "exact.S1", "mention text", "full", "before"),
         ("full search, inside type, long form (strong lists)", "strong", "long form", "full", "before"),
         ("current lists (KB server: partial search, type after, long form)", "current", "long form", "1 list",
          "after (server pool)")]
GRID = ([(f"ivf.np{p}.{f}", p, f) for p in (1, 8, 32, 128) for f in ("S0", "S1after100", "S1before")]
        + [("ivf.np1000.S1before", 1000, "S1before"), ("exact.S0", "full", "S0"),
           ("exact.S1after100", "full", "S1after100"), ("exact.S1after1000", "full", "S1after1000"),
           ("exact.S1", "full", "S1before")])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -- scoring ------------------------------------------------------------------------------------------------------------

def expected_rr(row: dict, k: int = 10, gold: str = "gold") -> float:
    """Expected 1/rank of the first correct concept within the first k (0 if none), every tie in random order."""
    start = 0
    for g in core.tie_groups(row["cands"]):
        if start >= k:
            break
        size, good = len(g), sum(core.correct(c, row[gold]) for c, _ in g)
        if good:   # P(first correct at slot j of the group) = C(size-1-j, good-1) / C(size, good)
            return sum(math.comb(size - 1 - j, good - 1) / math.comb(size, good) / (start + j + 1)
                       for j in range(size - good + 1) if start + j < k)
        start += size
    return 0.0


def any_tied_correct(row: dict, gold: str = "gold") -> bool:
    return any(core.correct(c, row[gold]) for c in core.leaders(row))


def metrics(rows: list[dict], gold: str = "gold") -> dict:
    n = len(rows)
    mean = lambda f: round(100 * sum(f(r) for r in rows) / n, 3)
    return {"n": n, "documents": len({r["doc"] for r in rows}), "empty_lists": sum(not r["cands"] for r in rows),
            "acc1": mean(lambda r: core.expected_hit(r, 1, gold)), "acc10": mean(lambda r: core.expected_hit(r, 10, gold)),
            "mrr10": mean(lambda r: expected_rr(r, 10, gold)),
            "recall": {str(k): mean(lambda r: core.expected_hit(r, k, gold)) for k in KS},
            "tie_at_top": mean(lambda r: len(core.leaders(r)) > 1),
            "acc1_any_tied_counts": mean(lambda r: any_tied_correct(r, gold))}


def miss_reasons(row: dict, in_index: bool, allowed: bool, reference: dict | None = None) -> dict:
    """Chance that no correct concept is in the first ten, split over REASONS in this fixed order (updated ids).
    ``reference`` (current lists only) is the same mention's strong list: a concept it has in its first 100 but the
    current list lacks was missed by the partial search."""
    out = dict.fromkeys(REASONS, 0.0)
    miss = 1 - core.expected_hit(row, 10)
    if miss <= 1e-12:
        return out
    in_list = any(core.correct(c, row["gold"]) for c, _ in row["cands"])
    if not in_list and not in_index:
        out["not_in_index"] = miss
    elif not in_list and not allowed:
        out["removed_by_type"] = miss
    else:
        out["ranked_11_100"] = core.expected_hit(row, 100) - (1 - miss)
        rest = 1 - core.expected_hit(row, 100)
        found = reference is not None and any(core.correct(c, reference["gold"]) for c, _ in reference["cands"])
        out["partial_search_missed" if found else "not_in_first_100"] = rest
    return out


# -- settings -----------------------------------------------------------------------------------------------------------

def noisy_types(types: list[str], choices: list[str], pct: int, seed: int) -> list[str]:
    """Exactly round(pct% of n) mentions get a random other type of the corpus (uniform over the other types)."""
    rng = np.random.default_rng([core.SEED, pct, seed])
    out = list(types)
    for i in rng.choice(len(types), round(len(types) * pct / 100), replace=False):
        others = [t for t in choices if t != types[i]]
        out[i] = others[rng.integers(len(others))]
    return out


def corpus_types(ds: str) -> list[str]:
    if ds != "medmentions":
        return ["Chemical", "Disease"]
    return sorted({r["type"] for s in SPLITS for r in core.load(ds, s)})


def e6_settings(ds: str, rows: list[dict], sch: Schemes, choices: list[str]) -> dict[str, list[str]]:
    """Setting -> search key of every mention."""
    types = [r["type"] for r in rows]
    out = {"given type": [type_key(ds, t) for t in types], "no type": [""] * len(rows),
           "semantic groups of the type": [sch.key("S2", {"entity_type": t}) for t in types],
           "own semantic group only": [sch.key("S3", {"entity_type": t}) for t in types]}
    for p in NOISE:
        for s in SEEDS:
            out[f"noise {p}% seed {s}"] = [type_key(ds, t) for t in noisy_types(types, choices, p, s)]
    return out


def sample_concepts(n_total: int, gold: np.ndarray, size: int, seed: int, first: np.ndarray | None = None) -> np.ndarray:
    """The gold concepts plus random others up to ``size``; with ``first``, those are drawn before the rest."""
    rng = np.random.default_rng([core.SEED, size, seed, int(first is not None)])
    need = size - len(gold)
    assert need >= 0, (size, len(gold))
    taken = [gold]
    if first is not None:
        f = rng.permutation(np.setdiff1d(first, gold))[:need]
        taken.append(f)
        need -= len(f)
    rest = np.setdiff1d(np.arange(n_total), np.concatenate(taken))
    taken.append(rng.choice(rest, need, replace=False))
    return np.sort(np.concatenate(taken))


def e4_settings() -> list[tuple[str, int, int, bool]]:
    """(name, size, seed, confusable first); size 0 = every concept."""
    out = [(f"{s} seed {k}", s, k, False) for s in SIZES for k in SEEDS]
    return out + [(f"250000 confusable seed {k}", 250_000, k, True) for k in SEEDS] + [("all", 0, 0, False)]


# -- data -----------------------------------------------------------------------------------------------------------------

class Index:
    """Concept ids and semantic types of one KB index (as eval/out/type-filter/types)."""

    def __init__(self, kb: str):
        self.concepts, self.vec_concept, self.bits = load_types(kb)
        self.pos = {str(c): i for i, c in enumerate(self.concepts)}

    def gold(self, gold: set[str]) -> list[int]:
        return sorted({self.pos[p] for g in gold for p in core.id_parts(g) if p in self.pos})

    def allowed(self, concepts: list[int], allowed_bits) -> bool:
        if allowed_bits is None:
            return bool(concepts)
        b = self.bits[concepts]
        return bool((((b[:, 0] & allowed_bits[0]) | (b[:, 1] & allowed_bits[1])) != 0).any()
                    or ((b[:, 0] | b[:, 1]) == 0).any())


def key_bits(net: Net, sch: Schemes, key: str):
    return None if not key else net.bits(sch.allowed(key))


def tsv_texts(ds: str, split: str, rows: list[dict]) -> list[str]:
    """Mention text as the type-filter runs used it (rows of eval/out/typescope/<ds>.mentions.tsv, same order)."""
    with open(core.MAIN / f"eval/out/typescope/{ds}.mentions.tsv", encoding="utf-8", newline="") as f:
        t = [r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r["split"] == split]
    assert len(t) == len(rows) and all(a["doc"] == b["document_id"] and a["type"] == b["entity_type"]
                                       for a, b in zip(rows, t)), (ds, split)
    return [r["entity_text"] for r in t]


def run_rows(R: dict, rows: list[dict], texts: list[str], keys: list[str], concepts) -> list[dict]:
    at = {tuple(k): j for j, k in enumerate(R["keys"])}
    out = []
    for r, text, key in zip(rows, texts, keys):
        j = at[(text, key)]
        out.append({**r, "query": text, "cands": [(str(concepts[c]), float(s))
                                                   for c, s in zip(R["concepts"][j], R["scores"][j]) if c >= 0]})
    return out


def save_pairs(path: Path, pairs: list, C: np.ndarray, S: np.ndarray, **info) -> None:
    np.savez(path, queries=np.array([q for q, _ in pairs], dtype=object), keys=np.array([k for _, k in pairs], dtype=object),
             C=C, S=S, info=json.dumps(info))


def load_pairs(path: Path, concepts) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=True)
    C, S = z["C"], z["S"]
    cands = {(q, k): [(str(concepts[c]), float(s)) for c, s in zip(C[j], S[j]) if c >= 0]
             for j, (q, k) in enumerate(zip(z["queries"].tolist(), z["keys"].tolist()))}
    return cands, json.loads(str(z["info"]))


# -- step 1: prepare (light) --------------------------------------------------------------------------------------------

def prepare():
    os.chdir(core.MAIN)
    from eval.run_hint_analysis import norm
    from eval.run_type_scoped_baseline import build_scope, load_cache
    WORK.mkdir(parents=True, exist_ok=True)
    for ds in core.DATASETS:
        for split in SPLITS:
            rows = core.load(ds, split)
            scope, cand_tuis, _ = build_scope(ds, [{"entity_type": r["type"], "gold_cui": "|".join(r["gold_old"])}
                                                   for r in rows], core.META, paths.SEMGROUPS)
            cache = load_cache(ds, "full", split)
            cur = {}
            for r in rows:
                label = r["expanded"] if r["expanded"] and r["expanded"] in cache else r["text"]
                cur[r["id"]] = [(cid, s) for cid, s, types in cache.get(label, [])
                                if scope.compatible(r["type"], cand_tuis(cid, types))]
            old = pickle.load(open((core.LISTS / "work" if split == "test" else TF / "pools") / f"{ds}.{split}.mentions.pkl", "rb"))
            old = {(m["doc"], m["span"]): [c for c, _ in m["old_cands"]] for m in old}
            same = sum([c for c, _ in cur[r["id"]][:10]] == old[(r["doc"], r["span"])] for r in rows)
            pickle.dump(cur, open(WORK / f"{ds}.{split}.current.pkl", "wb"))
            log(f"{ds} {split}: current lists, first ten equal to the frozen old lists for {same}/{len(rows)}; "
                f"mean length {np.mean([len(v) for v in cur.values()]):.1f}, empty {sum(not v for v in cur.values())}")
    # E4: concepts that share a (normalised) UMLS name with a gold concept of MedMentions dev
    gold = {p for r in core.load("medmentions", "dev") for g in r["gold"] for p in core.id_parts(g)}
    csv.field_size_limit(sys.maxsize)
    pairs = []
    with open(f"{INDEX['umls']}_processed_data.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((row["entity_id"], norm(row["processed_text"])))
    gold_names = {n for c, n in pairs if c in gold}
    conf = sorted({c for c, n in pairs if n in gold_names} - gold)
    (WORK / "confusable.json").write_text(json.dumps(conf))
    log(f"index names read: {len(pairs)}; {len(gold_names)} names of dev gold concepts; {len(conf)} other concepts share one")


# -- step 2: search (faiss, heavy) --------------------------------------------------------------------------------------

def lock():
    while True:
        try:
            HEAVY.mkdir()
            return
        except FileExistsError:
            log("waiting for", HEAVY)
            time.sleep(60)


def query_vectors(ds: str):
    texts, vecs = [], []
    for p in (TF / f"vectors/{ds}.pools.npz", core.LISTS / f"work/{ds}.vectors.npz"):
        z = np.load(p, allow_pickle=True)
        texts += z["texts"].tolist()
        vecs.append(z["vecs"])
    return {t: i for i, t in enumerate(texts)}, np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)


def search():
    lock()
    try:
        _search()
    finally:
        HEAVY.rmdir()


def _search():
    import faiss
    from search import reconstruct_all
    faiss.omp_set_num_threads(os.cpu_count())
    WORK.mkdir(parents=True, exist_ok=True)
    net = Net()

    def knn(X, Q, row_of, pairs, mask_of, vec_concept):
        C, S = np.full((len(pairs), POOL), -1, np.int32), np.zeros((len(pairs), POOL), np.float32)
        groups: dict[str, list[int]] = {}
        for i, (_, k) in enumerate(pairs):
            groups.setdefault(k, []).append(i)
        for key, idx in groups.items():
            m = mask_of(key)
            sub = None if m is None else np.flatnonzero(m)
            if sub is not None and not len(sub):
                continue
            D, I = faiss.knn(Q[[row_of[pairs[i][0]] for i in idx]], X if sub is None else X[sub],
                             min(NAMES, len(X) if sub is None else len(sub)), metric=faiss.METRIC_INNER_PRODUCT)
            if sub is not None:
                I = np.where(I >= 0, sub[np.maximum(I, 0)], -1)
            C[idx], S[idx] = dedupe(I, D, vec_concept)
        return C, S

    for kb, datasets in (("mesh", ("bc5cdr-dis", "bc5cdr-chem")), ("umls", ("medmentions",))):
        ix = Index(kb)
        name_bits = ix.bits[ix.vec_concept]
        t = time.time()
        index = faiss.read_index(f"{INDEX[kb]}.faiss")
        X = reconstruct_all(faiss.extract_index_ivf(index))
        del index
        log(f"{kb}: matrix {X.shape} in {time.time() - t:.0f}s")
        masks: dict[str, np.ndarray] = {}
        for ds in datasets:
            sch = Schemes(ds, net, {})
            type_mask = lambda key: None if not key else masks.setdefault(key, mask_for(key_bits(net, sch, key), name_bits))
            row_of, Q = query_vectors(ds)
            choices = corpus_types(ds)
            pairs = set()
            for split in SPLITS:
                rows = core.load(ds, split)
                for keys in e6_settings(ds, rows, sch, choices).values():
                    pairs |= {(r["query"], k) for r, k in zip(rows, keys)}
            pairs = sorted(pairs)
            t = time.time()
            save_pairs(WORK / f"{ds}.e6.npz", pairs, *knn(X, Q, row_of, pairs, type_mask, ix.vec_concept))
            log(f"{ds}: E6, {len(pairs)} query and type pairs, {time.time() - t:.0f}s")
            if ds != "medmentions":
                continue
            rows = core.load(ds, "dev")
            gold = np.array(sorted({i for r in rows for i in ix.gold(r["gold"])}), dtype=np.int64)
            conf = np.array(sorted(ix.pos[c] for c in json.loads((WORK / "confusable.json").read_text()) if c in ix.pos))
            for name, size, seed, confusable in e4_settings():
                t = time.time()
                if size:
                    keep = np.zeros(len(ix.concepts), bool)
                    keep[sample_concepts(len(ix.concepts), gold, size, seed, conf if confusable else None)] = True
                    names = keep[ix.vec_concept]
                else:
                    names = None
                both = lambda m: names if m is None else (m if names is None else m & names)
                pairs = sorted({(r["query"], k) for r in rows for k in ("", type_key(ds, r["type"]))})
                C, S = knn(X, Q, row_of, pairs, lambda key: both(type_mask(key)), ix.vec_concept)
                save_pairs(WORK / f"e4.{name.replace(' ', '_')}.npz", pairs, C, S,
                           concepts=int(size or len(ix.concepts)), names=int(len(X) if names is None else names.sum()),
                           gold_concepts=int(len(gold)), confusable_available=int(len(conf)))
                log(f"E4 {name}: {len(pairs)} pairs, {time.time() - t:.0f}s")
        del X, masks


# -- step 3: score (light) ------------------------------------------------------------------------------------------------

def entry(**kw) -> dict:
    return {"ties": "random, expected value", **kw}


def score():
    net = Net()
    R1, R3, E6, checks = [], [], [], {}
    for ds in core.DATASETS:
        ix, sch = Index(KB[ds]), Schemes(ds, net, {})
        rows = {s: core.load(ds, s) for s in SPLITS}
        texts = {s: tsv_texts(ds, s, rows[s]) for s in SPLITS}
        current = {s: pickle.load(open(WORK / f"{ds}.{s}.current.pkl", "rb")) for s in SPLITS}
        lists = {}
        for split in SPLITS:
            lists[(split, "strong")] = rows[split]
            lists[(split, "current")] = [{**r, "cands": current[split][r["id"]]} for r in rows[split]]
        runs = sorted(({r for _, r, *_ in STEPS} | {r for r, *_ in GRID}) - {"strong", "current"})
        meta = {r: (s, q, d, f) for s, r, q, d, f in STEPS}
        grid = {r: (d, f) for r, d, f in GRID}
        for run in runs + ["strong", "current"]:
            R = None if run in ("strong", "current") else load_run(ds, run)
            for split in SPLITS:
                if R is None:
                    rr = lists[(split, run)]
                else:
                    keys = [sch.key("S0" if ".S0" in run else "S1", {"entity_type": r["type"]}) for r in rows[split]]
                    rr = run_rows(R, rows[split], texts[split], keys, ix.concepts)
                for ids, gold in (("updated", "gold"), ("old", "gold_old")):
                    s, q, d, f = meta.get(run, (None, "mention text", None, None))
                    d, f = grid.get(run, (d, f))          # the grid's depth and filter labels where the run has them
                    R1.append(entry(dataset=ds, split=split, run=run, setting=s, query=q, depth=d, type_filter=f,
                                    lists=run, ids=ids, **metrics(rr, gold)))
                if ds == "medmentions" and split == "dev" and run == "exact.S1":   # REPORT.md of type-filter: 59.22
                    first = [r["cands"] and core.correct(r["cands"][0][0], r["gold_old"]) for r in rr]
                    checks["exact.S1 MM dev, old ids, first in stored order (type-filter REPORT: 59.22)"] = \
                        round(100 * sum(map(bool, first)) / len(first), 2)
            log(f"{ds} R1 {run}")
        # R3
        for split in SPLITS:
            gold = [ix.gold(r["gold"]) for r in rows[split]]
            ok = [ix.allowed(g, key_bits(net, sch, type_key(ds, r["type"]))) for g, r in zip(gold, rows[split])]
            for name in ("strong", "current"):
                tot = dict.fromkeys(REASONS, 0.0)
                for i, r in enumerate(lists[(split, name)]):
                    ref = rows[split][i] if name == "current" else None
                    for k, v in miss_reasons(r, bool(gold[i]), ok[i], ref).items():
                        tot[k] += v
                n = len(rows[split])
                acc10 = 100 * sum(core.expected_hit(r, 10) for r in lists[(split, name)]) / n
                R3.append(entry(dataset=ds, split=split, lists=name, ids="updated", n=n,
                                documents=len({r["doc"] for r in rows[split]}), acc10=round(acc10, 3),
                                missed_mentions={k: round(v, 2) for k, v in tot.items()},
                                missed_pct_of_mentions={k: round(100 * v / n, 3) for k, v in tot.items()},
                                check_sum_pct=round(acc10 + 100 * sum(tot.values()) / n, 6)))
        # E6
        cands, _ = load_pairs(WORK / f"{ds}.e6.npz", ix.concepts)
        choices = corpus_types(ds)
        for split in SPLITS:
            gold = [ix.gold(r["gold"]) for r in rows[split]]
            settings = e6_settings(ds, rows[split], sch, choices)
            for name, keys in settings.items():
                rr = [{**r, "cands": cands[(r["query"], k)]} for r, k in zip(rows[split], keys)]
                removed = sum(bool(g) and not ix.allowed(g, key_bits(net, sch, k)) for g, k in zip(gold, keys))
                changed = sum(k != g for k, g in zip(keys, settings["given type"]))
                for ids, gl in (("updated", "gold"), ("old", "gold_old")):
                    m = metrics(rr, gl)
                    E6.append(entry(dataset=ds, split=split, setting=name, lists="exact search, long form", ids=ids,
                                    mentions_with_changed_key=changed,
                                    gold_removed_by_filter_pct=round(100 * removed / len(rr), 3),
                                    **{k: m[k] for k in ("n", "documents", "empty_lists", "acc1", "acc10", "mrr10",
                                                         "tie_at_top")}))
                if name == "given type":
                    checks[f"E6 given type equals strong lists, {ds} {split}"] = sum(
                        [c for c, _ in a["cands"]] == [c for c, _ in b["cands"]] for a, b in zip(rr, rows[split])) / len(rr)
        log(f"{ds} R3, E6")
    # E4
    ix, rows = Index("umls"), core.load("medmentions", "dev")
    E4 = []
    for name, size, seed, confusable in e4_settings():
        cands, info = load_pairs(WORK / f"e4.{name.replace(' ', '_')}.npz", ix.concepts)
        for typed in (False, True):
            rr = [{**r, "cands": cands[(r["query"], type_key("medmentions", r["type"]) if typed else "")]} for r in rows]
            for ids, gl in (("updated", "gold"), ("old", "gold_old")):
                m = metrics(rr, gl)
                E4.append(entry(dataset="medmentions", split="dev", setting=name, size=size or info["concepts"], seed=seed,
                                added="sharing a name with a gold concept first" if confusable else "random",
                                inside_type=typed, lists="exact search, long form, UMLS names only", ids=ids,
                                dictionary=info, **{k: m[k] for k in ("n", "documents", "acc1", "acc10", "tie_at_top",
                                                                      "acc1_any_tied_counts", "mrr10")}))
            if name == "all" and typed:
                log("E4 scored")
                checks["E4 all concepts inside type equals strong lists, MM dev"] = sum(
                    [c for c, _ in a["cands"]] == [c for c, _ in b["cands"]] for a, b in zip(rr, rows)) / len(rr)
    checks.update(independent_checks())
    RESULTS.mkdir(exist_ok=True)
    json.dump({"R1_R2": R1, "R3": R3, "checks": checks}, open(RESULTS / "retrieval.json", "w"), indent=1)
    json.dump({"E4": E4, "note": "gold concepts are in every dictionary: a diagnostic, not a benchmark"},
              open(RESULTS / "dictionary_size.json", "w"), indent=1)
    json.dump({"E6": E6}, open(RESULTS / "type_noise.json", "w"), indent=1)
    log("checks", json.dumps(checks, indent=1))


def independent_checks(draws: int = 200) -> dict:
    """Headline numbers by a second route: sampled tie orders instead of the closed form (MedMentions test, strong).
    Each draw sorts the candidates by (score group, random key); scores are compared directly, not via tie_groups."""
    rows = core.load("medmentions", "test")
    rng = np.random.default_rng(core.SEED)
    hit1 = rr10 = 0.0
    for r in rows:
        if not r["cands"]:
            continue
        s = np.array([x for _, x in r["cands"]])
        group = np.concatenate([[0], np.cumsum(s[:-1] - s[1:] > core.TIE)])      # same group = within 1e-6 of the previous
        last = np.searchsorted(group, group[min(9, len(s) - 1)], side="right")    # groups that reach the first ten
        ok = np.array([core.correct(c, r["gold"]) for c, _ in r["cands"][:last]], bool)
        order = np.argsort(group[:last] + rng.random((draws, last)) * 0.5, axis=1)[:, :10]
        good = ok[order]
        first = np.where(good.any(1), good.argmax(1), -1)
        hit1 += (first == 0).sum()
        rr10 += (1 / (first[first >= 0] + 1)).sum()
    n = len(rows) * draws
    return {f"MM test strong lists, sampled tie orders ({draws} per mention): Acc@1": round(100 * hit1 / n, 3),
            f"MM test strong lists, sampled tie orders ({draws} per mention): MRR@10": round(100 * rr10 / n, 3)}


if __name__ == "__main__":
    {"prepare": prepare, "search": search, "score": score}[sys.argv[1]]()
