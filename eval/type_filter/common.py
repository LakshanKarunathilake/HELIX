"""Shared pieces for the type-known retrieval experiment (no torch, no faiss here).

Type information per index name is kept as concept -> 128-bit set of UMLS semantic types (TUIs),
so a mask "this name may be returned" for any set of allowed TUIs is two numpy ANDs.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent     # these scripts
ROOT = HERE.parents[1]                     # the repository
sys.path.insert(0, str(ROOT))
from eval import paths  # noqa: E402
from eval.type_map import (BC5CDR_GROUPS, load_cui_tuis, load_semgroups,  # noqa: E402
                           load_tui_tree, subtree)

# Outputs are UMLS-derived: they stay in the git-ignored eval/out/.
OUT_ROOT = paths.OUT
OUT = OUT_ROOT / "type-filter"
TYPESCOPE = OUT_ROOT / "typescope"   # mention tables and cached pools of the type-scoped baseline
# Licensed data and the dense indexes, outside the repository.
META = paths.UMLS_META
SEMGROUPS = paths.SEMGROUPS
INDEX = paths.INDEX
DATASETS = {"medmentions": "umls", "bc5cdr-chem": "mesh", "bc5cdr-dis": "mesh"}
SPLITS = ("dev", "test")
SCHEMES = ("S0", "S1", "S2", "S3", "S4")
SCHEME_NAMES = {"S0": "no type", "S1": "dataset type", "S2": "semantic groups (reachable)",
                "S3": "own group only (naive)", "S4": "gold group (oracle)"}
POOL = 100          # concepts kept per query
NAMES = 300         # names searched per query before keeping one per concept


# ── semantic network ─────────────────────────────────────────────────────────

class Net:
    def __init__(self):
        self.tree = load_tui_tree(META / "MRSTY.RRF")
        self.tuis = sorted(self.tree)
        assert len(self.tuis) <= 128
        self.pos = {t: i for i, t in enumerate(self.tuis)}
        self.group = load_semgroups(SEMGROUPS)                  # TUI -> group
        self.members: dict[str, set] = {}
        for t, g in self.group.items():
            self.members.setdefault(g, set()).add(t)

    def bits(self, tuis) -> np.ndarray:
        b = np.zeros(2, dtype=np.uint64)
        for t in tuis:
            i = self.pos.get(t)
            if i is not None:
                b[i // 64] |= np.uint64(1) << np.uint64(i % 64)
        return b

    def groups_tuis(self, groups) -> set:
        return set().union(*(self.members[g] for g in groups)) if groups else set()


# ── per-index concept types ──────────────────────────────────────────────────

def type_cache(kb: str) -> Path:
    return OUT / f"types/{kb}.npz"


def build_types(kb: str, net: Net) -> None:
    """vec_concept[i] = concept index of index name i; concept_bits = its TUIs as bits."""
    meta = pickle.load(open(f"{INDEX[kb]}_metadata.pkl", "rb"))
    entries = meta if isinstance(meta, list) else [meta[i] for i in range(len(meta))]
    ids = [e["entity_id"] for e in entries]
    del meta, entries
    concepts, vec_concept = np.unique(np.array(ids, dtype=object), return_inverse=True)
    if kb == "umls":
        tuis = load_cui_tuis(META / "MRSTY.RRF", set(concepts.tolist()))
    else:
        mesh = json.load(open(TYPESCOPE / "mesh_tuis.json"))
        tuis = {c: set().union(*(set(mesh.get(p, ())) for p in c.split("|") if p)) for c in concepts}
    bits = np.stack([net.bits(tuis.get(c, ())) for c in concepts])
    (OUT / "types").mkdir(parents=True, exist_ok=True)
    np.savez(type_cache(kb), concepts=concepts, vec_concept=vec_concept.astype(np.int32), bits=bits)
    print(f"[{kb}] {len(ids)} names, {len(concepts)} concepts, "
          f"{int((bits.sum(1) == 0).sum())} concepts without a type")


def load_types(kb: str):
    z = np.load(type_cache(kb), allow_pickle=True)
    return z["concepts"], z["vec_concept"], z["bits"]


def mask_for(allowed_bits: np.ndarray, name_bits: np.ndarray) -> np.ndarray:
    """Names a query may return: one of their types is allowed, or they have no known type."""
    hit = (name_bits[:, 0] & allowed_bits[0]) | (name_bits[:, 1] & allowed_bits[1])
    none = (name_bits[:, 0] | name_bits[:, 1]) == 0
    return (hit != 0) | none


# ── mentions and type schemes ────────────────────────────────────────────────

def gold_ids(x: str) -> set:
    return {i.replace("UMLS:", "").strip() for i in (x or "").split("|")
            if i.strip() and i.strip() != "-1"}


def id_parts(cid: str) -> set:
    return {p for p in cid.split("|") if p}


def load_mentions(ds: str) -> list[dict]:
    with open(TYPESCOPE / f"{ds}.mentions.tsv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r["split"] in SPLITS]


class Schemes:
    """Mention -> query key per scheme, and key -> allowed TUIs."""

    def __init__(self, ds: str, net: Net, gold_tuis: dict[str, set]):
        self.ds, self.net, self.gold_tuis = ds, net, gold_tuis
        self.mm = DATASETS[ds] == "umls"

    def key(self, scheme: str, r: dict) -> str:
        t = r["entity_type"]
        if scheme == "S0":
            return ""
        if scheme == "S4":
            gt = set().union(*(self.gold_tuis.get(g, set()) for g in gold_ids(r["gold"])))
            groups = sorted({self.net.group[x] for x in gt if x in self.net.group})
            return "G:" + "+".join(groups) if groups else ""
        if not self.mm:                                      # BC5CDR: S1 = S2 = S3
            return "G:" + "+".join(sorted(BC5CDR_GROUPS[t])) if t in BC5CDR_GROUPS else ""
        if scheme == "S1":
            return "T:" + t if t in self.net.tree else ""
        if scheme == "S2":
            groups = sorted({self.net.group[x] for x in subtree(t, self.net.tree) if x in self.net.group})
            return "G:" + "+".join(groups) if groups else ""
        if scheme == "S3":
            return "G:" + self.net.group[t] if t in self.net.group else ""
        raise ValueError(scheme)

    def allowed(self, key: str) -> set | None:
        if not key:
            return None
        kind, val = key.split(":", 1)
        if kind == "T":
            return subtree(val, self.net.tree)
        return self.net.groups_tuis(val.split("+"))


def gold_tui_map(ds: str, net: Net, rows: list[dict]) -> dict[str, set]:
    golds = set().union(*(gold_ids(r["gold"]) for r in rows))
    if DATASETS[ds] == "umls":
        return load_cui_tuis(META / "MRSTY.RRF", golds)
    mesh = json.load(open(TYPESCOPE / "mesh_tuis.json"))
    return {g: set(mesh[g]) for g in golds if g in mesh}


# ── pools ────────────────────────────────────────────────────────────────────

def dedupe(name_ids: np.ndarray, scores: np.ndarray, vec_concept: np.ndarray, n_names: int | None = None,
           keep=None, pool: int = POOL):
    """Rows of name ids -> rows of (concept index, score), first hit per concept, optional filter."""
    out_c = np.full((len(name_ids), pool), -1, dtype=np.int32)
    out_s = np.zeros((len(name_ids), pool), dtype=np.float32)
    for r, (ids, sc) in enumerate(zip(name_ids, scores)):
        if n_names is not None:
            ids, sc = ids[:n_names], sc[:n_names]
        seen, j = set(), 0
        for i, s in zip(ids, sc):
            if i < 0:
                continue
            c = int(vec_concept[i])
            if c in seen or (keep is not None and not keep(r, c)):
                continue
            seen.add(c)
            out_c[r, j], out_s[r, j] = c, s
            j += 1
            if j == pool:
                break
    return out_c, out_s


def save_run(ds: str, name: str, keys: list, concepts: np.ndarray, scores: np.ndarray, info: dict) -> None:
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    with open(OUT / f"runs/{ds}.{name}.pkl", "wb") as f:
        pickle.dump({"keys": keys, "concepts": concepts, "scores": scores, "info": info}, f)


def load_run(ds: str, name: str) -> dict:
    with open(OUT / f"runs/{ds}.{name}.pkl", "rb") as f:
        return pickle.load(f)
