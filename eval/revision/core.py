"""Shared rules of the journal revision (eval/revision/PROTOCOL.md): identifiers, ties, counting, statistics.

A *row* is one mention: {id, doc, text, query, type, gold (updated ids), gold_old, cands: [(concept id, score)]} with up to
100 candidates in descending score. Its order inside a tie carries no meaning: use ``top`` for the list a model may
see and the ``expected_*`` functions for methods without a model.

Run from the root of the repository; eval/paths.py says where the data is.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle

import numpy as np

from eval import paths

MAIN = paths.DATA_ROOT
OUT = MAIN / "eval/out/revision"
LISTS = OUT / "lists"
META = paths.UMLS_META
DATASETS = ("medmentions", "bc5cdr-dis", "bc5cdr-chem")
SPLITS = ("train", "dev", "test")
TIE = 1e-6
SEED = 20261216
DRAWS = 10_000
NIL = "NIL"


# -- identifiers ------------------------------------------------------------------------------------------------------

def id_parts(cid: str) -> set[str]:
    return {p for p in cid.split("|") if p}


def correct(cid: str | None, gold: set[str]) -> bool:
    return cid not in (None, "", NIL) and bool(id_parts(cid) & gold)


def update_gold(gold: set[str], mapping: dict[str, set[str]]) -> set[str]:
    """The old ids and their current replacements."""
    return set(gold).union(*(mapping.get(g, set()) for g in gold))


def id_mapping(dataset: str) -> dict[str, set[str]]:
    """{retired id: {current id}} from official records only (NLM for MeSH, MRCUI merges for UMLS)."""
    if dataset != "medmentions":
        raw = json.loads(paths.MESH_ID_MAP.read_text())
        return {k: set(v) for k, v in raw.items()}
    cache = OUT / "umls_merged_cuis.json"
    if not cache.exists():
        with open(MAIN / "eval/out/umls_full.dict.csv", encoding="utf-8") as f:
            current = {line.split(",", 1)[0] for line in f}
        merged: dict[str, set[str]] = {}
        with open(META / "MRCUI.RRF", encoding="utf-8") as f:
            for line in f:
                c = line.split("|")
                if c[2] == "SY" and c[5] in current and c[0] not in current:
                    merged.setdefault(c[0], set()).add(c[5])
        cache.write_text(json.dumps({k: sorted(v) for k, v in merged.items() if len(v) == 1}))
    return {k: set(v) for k, v in json.loads(cache.read_text()).items()}


# -- ties -------------------------------------------------------------------------------------------------------------

def tie_groups(cands: list) -> list[list]:
    groups: list[list] = []
    for c in cands:
        if groups and groups[-1][0][1] - c[1] <= TIE:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def leaders(row: dict) -> list[str]:
    """The concepts tied for the first place."""
    return [c for c, _ in tie_groups(row["cands"])[0]] if row["cands"] else []


def _key(row: dict, cid: str) -> str:
    return hashlib.sha256("|".join((str(SEED), row["doc"], row["query"], row["type"], cid)).encode()).hexdigest()


def neutral_order(row: dict) -> list:
    """The candidates with each tie in a seeded random order (the same for a text repeated in a document)."""
    return [c for g in tie_groups(row["cands"]) for c in sorted(g, key=lambda c: _key(row, c[0]))]


def top(row: dict, k: int = 10) -> list:
    return neutral_order(row)[:k]


def gap(row: dict) -> float | None:
    """First minus second score over concepts; 0 for a tie, None with fewer than two candidates."""
    if len(row["cands"]) < 2:
        return None
    d = row["cands"][0][1] - row["cands"][1][1]
    return 0.0 if d <= TIE else d


# -- expected accuracy of methods without a model ---------------------------------------------------------------------

def expected_hit(row: dict, k: int, gold: str = "gold") -> float:
    """Chance that a correct concept is in the first k when every tie is in random order."""
    miss, start = 1.0, 0
    for g in tie_groups(row["cands"]):
        if start >= k:
            break
        size, good, take = len(g), sum(correct(c, row[gold]) for c, _ in g), min(len(g), k - start)
        miss *= math.comb(size - good, take) / math.comb(size, take)
        start += size
    return 1.0 - miss


def expected_pick(row: dict, value, gold: str = "gold") -> float:
    """Chance of a correct first concept when ties are broken by the largest ``value(concept)``, the rest at random."""
    tied = leaders(row)
    if not tied:
        return 0.0
    scores = [value(c) for c in tied]
    best = [c for c, s in zip(tied, scores) if s == max(scores)]
    return sum(correct(c, row[gold]) for c in best) / len(best)


# -- statistics with the document as the unit ---------------------------------------------------------------------------

def _docs(diffs: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    items = [d for _, d in sorted(diffs.items()) if d]
    return np.array([sum(d) for d in items], float), np.array([len(d) for d in items], float)


def sign_flip(diffs: dict[str, list[float]], draws: int = 200_000) -> float:
    """Two-sided paired randomisation p-value. Exact for up to 16 documents that differ, else Monte Carlo with
    the (hits + 1) / (draws + 1) rule, so it is never reported as zero."""
    nets = _docs(diffs)[0]
    nets = nets[np.abs(nets) > 1e-12]
    seen = abs(nets.sum())
    if len(nets) == 0 or seen < 1e-12:
        return 1.0
    if len(nets) <= 16:
        signs = 1 - 2 * ((np.arange(2 ** len(nets))[:, None] >> np.arange(len(nets))) & 1)
        return float((np.abs(signs @ nets) >= seen - 1e-9).mean())
    rng, hits = np.random.default_rng(SEED), 0
    for _ in range(0, draws, 10_000):
        signs = rng.integers(0, 2, (10_000, len(nets)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ nets) >= seen - 1e-9).sum())
    return (hits + 1) / (draws + 1)


def interval(diffs: dict[str, list[float]], draws: int = DRAWS) -> tuple[float, float]:
    """95% interval in points, resampling whole documents."""
    s, n = _docs(diffs)
    if not len(s):
        return 0.0, 0.0
    rng, means = np.random.default_rng(SEED), []
    for _ in range(0, draws, 1000):
        i = rng.integers(0, len(s), (1000, len(s)))
        means.append(100 * s[i].sum(1) / n[i].sum(1))
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(lo), float(hi)


def holm(p: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - rank) * value))
        out[name] = running
    return out


def by_doc(rows: list[dict], values: dict[str, float]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        out.setdefault(r["doc"], []).append(values[r["id"]])
    return out


def compare_values(rows: list[dict], a: dict[str, float], b: dict[str, float]) -> dict:
    """Two methods given as {mention id: chance of being right}; works for expected values and for 0/1 results."""
    n = len(rows)
    diffs = by_doc(rows, {r["id"]: a[r["id"]] - b[r["id"]] for r in rows})
    lo, hi = interval(diffs)
    return {"n": n, "documents": len(diffs), "acc_a": 100 * sum(a[r["id"]] for r in rows) / n,
            "acc_b": 100 * sum(b[r["id"]] for r in rows) / n,
            "difference": 100 * sum(map(sum, diffs.values())) / n, "ci95": [lo, hi], "p": sign_flip(diffs)}


def compare(rows: list[dict], a: dict[str, str | None], b: dict[str, str | None], gold: str = "gold") -> dict:
    """Two methods given as {mention id: chosen concept}. A missing answer is wrong, and counted."""
    ok = lambda picks, r: float(correct(picks.get(r["id"]), r[gold]))
    out = compare_values(rows, {r["id"]: ok(a, r) for r in rows}, {r["id"]: ok(b, r) for r in rows})
    pairs = [(ok(a, r), ok(b, r), a.get(r["id"]), b.get(r["id"])) for r in rows]
    out["fixed"] = sum(x > y for x, y, _, _ in pairs)
    out["broken"] = sum(y > x for x, y, _, _ in pairs)
    out["wrong_to_other_wrong"] = sum(not x and not y and p is not None and q is not None and p != q for x, y, p, q in pairs)
    out["missing_a"], out["missing_b"] = sum(p is None for *_, p, _ in pairs), sum(q is None for *_, q in pairs)
    return out


# -- data -------------------------------------------------------------------------------------------------------------

def load(dataset: str, split: str) -> list[dict]:
    """The strong lists of one split (built by build_lists.py), with updated and old gold."""
    with open(LISTS / f"{dataset}.{split}.pkl", "rb") as f:
        rows = pickle.load(f)
    mapping = id_mapping(dataset)
    for r in rows:
        r["gold"] = update_gold(r["gold_old"], mapping)
    return rows


def load_kb(dataset: str) -> dict:
    """{names: {id: count}, cuis: {id: set}, degree: {id: distinct neighbours}, rel: {cui: {cui: set(REL)}}}."""
    with open(LISTS / f"{'umls' if dataset == 'medmentions' else 'mesh'}.kb.pkl", "rb") as f:
        return pickle.load(f)
