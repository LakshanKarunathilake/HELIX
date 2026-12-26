"""Step 3: the searches (faiss only, no torch).

  python search.py exact <dataset>   experiment A: exact search, every scheme, filter before/after
  python search.py ivf   <dataset>   experiment B: IVF index at several nprobe, ID filter
  python search.py mech  <dataset>   experiment C: ID filter vs sub-index vs exact flat, cost
Runs go to runs/<dataset>.<name>.pkl, timings to runs/<dataset>.<phase>.timing.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import faiss
import numpy as np

from common import (OUT, DATASETS, INDEX, NAMES, POOL, Net, Schemes, dedupe, gold_tui_map,
                    load_mentions, load_types, mask_for, save_run)

IP = faiss.METRIC_INNER_PRODUCT


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Setup:
    def __init__(self, ds: str):
        self.ds, self.kb = ds, DATASETS[ds]
        self.net = Net()
        self.rows = load_mentions(ds)
        self.schemes = Schemes(ds, self.net, gold_tui_map(ds, self.net, self.rows))
        self.concepts, self.vec_concept, self.cbits = load_types(self.kb)
        self.name_bits = self.cbits[self.vec_concept]
        z = np.load(OUT / f"vectors/{ds}.npz", allow_pickle=True)
        self.text_row = {t: i for i, t in enumerate(z["texts"].tolist())}
        self.Q = np.ascontiguousarray(z["vecs"], dtype=np.float32)
        self._masks: dict[str, np.ndarray] = {}

    def keys(self, scheme: str) -> list[tuple[str, str]]:
        return sorted({(r["entity_text"], self.schemes.key(scheme, r)) for r in self.rows})

    def mask(self, key: str) -> np.ndarray | None:
        if not key:
            return None
        if key not in self._masks:
            self._masks[key] = mask_for(self.net.bits(self.schemes.allowed(key)), self.name_bits)
        return self._masks[key]

    def allowed_bits(self, key: str):
        return None if not key else self.net.bits(self.schemes.allowed(key))

    def keep_fn(self, keys):
        """Filter-after: candidate concept c survives for row r if its types fit key r."""
        abits = [self.allowed_bits(k) for _, k in keys]

        def keep(r, c):
            a = abits[r]
            if a is None:
                return True
            b = self.cbits[c]
            return bool((b[0] & a[0]) | (b[1] & a[1])) or not (b[0] | b[1])
        return keep

    def by_key(self, keys):
        groups: dict[str, list[int]] = {}
        for i, (_, k) in enumerate(keys):
            groups.setdefault(k, []).append(i)
        return groups


def reconstruct_all(ivf) -> np.ndarray:
    inv, d = ivf.invlists, ivf.d
    assert ivf.code_size == 4 * d, "expected IVF-Flat"
    X = np.empty((ivf.ntotal, d), dtype=np.float32)
    seen = 0
    for l in range(ivf.nlist):
        n = inv.list_size(l)
        if n == 0:
            continue
        ids = faiss.rev_swig_ptr(inv.get_ids(l), n).copy()
        codes = faiss.rev_swig_ptr(inv.get_codes(l), n * ivf.code_size).copy()
        X[ids] = codes.view(np.float32).reshape(n, d)
        seen += n
    assert seen == ivf.ntotal
    return X


def rows_of(s: Setup, keys, idx):
    return s.Q[[s.text_row[keys[i][0]] for i in idx]]


def bitmap_selector(mask: np.ndarray):
    bm = np.packbits(mask, bitorder="little")
    return faiss.IDSelectorBitmap(len(mask), faiss.swig_ptr(bm)), bm      # keep bm alive


# ── experiment A ─────────────────────────────────────────────────────────────

def exact(s: Setup):
    t0 = time.time()
    index = faiss.read_index(f"{INDEX[s.kb]}.faiss")
    X = reconstruct_all(faiss.extract_index_ivf(index))
    del index
    log(f"[{s.ds}] reconstructed {X.shape} in {time.time() - t0:.0f}s")
    timing = {}

    # S0 exact, 1,000 names: the plain pool and both filter-after variants
    k0 = s.keys("S0")
    t = time.time()
    D, I = faiss.knn(rows_of(s, k0, range(len(k0))), X, 1000, metric=IP)
    timing["S0"] = {"s": time.time() - t, "n": len(k0)}
    log(f"[{s.ds}] S0 exact: {len(k0)} queries, {timing['S0']['s']:.0f}s")
    c, sc = dedupe(I, D, s.vec_concept, n_names=NAMES)
    save_run(s.ds, "exact.S0", k0, c, sc, {"names": NAMES})
    row0 = {t: i for i, (t, _) in enumerate(k0)}
    k1 = s.keys("S1")
    sel = [row0[t] for t, _ in k1]
    for n in (100, 1000):
        c, sc = dedupe(I[sel], D[sel], s.vec_concept, n_names=n, keep=s.keep_fn(k1))
        save_run(s.ds, f"exact.S1after{n}", k1, c, sc, {"names": n})
    del D, I

    # S1-S4 exact, filter before: one exhaustive search per allowed set. Results are cached per
    # (allowed set, text), so a set shared by two schemes is searched once; "" = no filter = S0.
    from common import load_run
    r0 = load_run(s.ds, "exact.S0")
    cache = {("", t): (r0["concepts"][i], r0["scores"][i]) for i, (t, _) in enumerate(r0["keys"])}
    for scheme in ("S1", "S2", "S3", "S4"):
        keys = s.keys(scheme)
        t = time.time()
        searched = 0
        for key, idx in s.by_key(keys).items():
            todo = [i for i in idx if (key, keys[i][0]) not in cache]
            if not todo:
                continue
            sub = np.flatnonzero(s.mask(key))
            D, I = faiss.knn(rows_of(s, keys, todo), X[sub], NAMES, metric=IP)
            I = np.where(I >= 0, sub[np.maximum(I, 0)], -1)
            ci, si = dedupe(I, D, s.vec_concept)
            for j, i in enumerate(todo):
                cache[(key, keys[i][0])] = (ci[j], si[j])
            searched += len(todo)
        c = np.stack([cache[(k, tx)][0] for tx, k in keys])
        sc = np.stack([cache[(k, tx)][1] for tx, k in keys])
        timing[scheme] = {"s": time.time() - t, "n": len(keys), "searched": searched}
        save_run(s.ds, f"exact.{scheme}", keys, c, sc, {"names": NAMES})
        log(f"[{s.ds}] {scheme} exact filter-before: {len(keys)} queries, "
            f"{len(s.by_key(keys))} allowed sets, {timing[scheme]['s']:.0f}s")
    json.dump(timing, open(OUT / f"runs/{s.ds}.exact.timing.json", "w"), indent=1)


# ── experiment B ─────────────────────────────────────────────────────────────

def ivf_runs(s: Setup, nprobes=(1, 8, 32, 128), before_extra=(1000,)):
    index = faiss.read_index(f"{INDEX[s.kb]}.faiss")
    log(f"[{s.ds}] index loaded, nlist {faiss.extract_index_ivf(index).nlist}")
    k0, k1 = s.keys("S0"), s.keys("S1")
    Q0 = rows_of(s, k0, range(len(k0)))
    row0 = {t: i for i, (t, _) in enumerate(k0)}
    sel1 = [row0[t] for t, _ in k1]
    timing = {}
    for p in nprobes:
        t = time.time()
        D, I = index.search(Q0, NAMES, params=faiss.SearchParametersIVF(nprobe=p))
        timing[f"S0.np{p}"] = {"s": time.time() - t, "n": len(k0)}
        c, sc = dedupe(I, D, s.vec_concept)
        save_run(s.ds, f"ivf.np{p}.S0", k0, c, sc, {"nprobe": p})
        c, sc = dedupe(I[sel1], D[sel1], s.vec_concept, n_names=100, keep=s.keep_fn(k1))
        save_run(s.ds, f"ivf.np{p}.S1after100", k1, c, sc, {"nprobe": p})
        log(f"[{s.ds}] nprobe {p}: S0 {timing[f'S0.np{p}']['s']:.0f}s")
    for p in tuple(nprobes) + tuple(before_extra):
        c = np.full((len(k1), POOL), -1, dtype=np.int32)
        sc = np.zeros((len(k1), POOL), dtype=np.float32)
        t = time.time()
        for key, idx in s.by_key(k1).items():
            m = s.mask(key)
            if m is None:
                params = faiss.SearchParametersIVF(nprobe=p)
            else:
                selector, bm = bitmap_selector(m)
                params = faiss.SearchParametersIVF(sel=selector, nprobe=p)
            D, I = index.search(rows_of(s, k1, idx), NAMES, params=params)
            c[idx], sc[idx] = dedupe(I, D, s.vec_concept)
        timing[f"S1before.np{p}"] = {"s": time.time() - t, "n": len(k1)}
        save_run(s.ds, f"ivf.np{p}.S1before", k1, c, sc, {"nprobe": p})
        log(f"[{s.ds}] nprobe {p}: S1 filter-before {timing[f'S1before.np{p}']['s']:.0f}s")
    json.dump(timing, open(OUT / f"runs/{s.ds}.ivf.timing.json", "w"), indent=1)


# ── experiment C ─────────────────────────────────────────────────────────────

def mech(s: Setup, nprobes=(32, 1000), max_types=3, latency_n=200):
    index = faiss.read_index(f"{INDEX[s.kb]}.faiss")
    ivf = faiss.extract_index_ivf(index)
    X = None
    keys_all = [k for k in s.keys("S1") if k[1]]
    groups = s.by_key(keys_all)
    sizes = {k: int(s.mask(k).sum()) for k in groups}
    chosen = sorted(sizes, key=sizes.get)
    if len(chosen) > max_types:                                   # smallest, middle, largest
        chosen = [chosen[0], chosen[len(chosen) // 2], chosen[-1]]
    if s.ds == "medmentions":                                     # dev texts only, to keep it short
        dev = {r["entity_text"] for r in s.rows if r["split"] == "dev"}
        groups = {k: [i for i in groups[k] if keys_all[i][0] in dev] for k in chosen}
    out = {"index_names": int(index.ntotal), "types": {}}
    rng = np.random.default_rng(0)

    def timed_search(idx_obj, Qk, params=None):
        t = time.time()
        D, I = idx_obj.search(Qk, NAMES, params=params) if params else idx_obj.search(Qk, NAMES)
        batch = time.time() - t
        pick = rng.choice(len(Qk), min(latency_n, len(Qk)), replace=False)
        t = time.time()
        for j in pick:
            idx_obj.search(Qk[j:j + 1], NAMES, params=params) if params else idx_obj.search(Qk[j:j + 1], NAMES)
        return D, I, batch, (time.time() - t) / len(pick) * 1000

    for key in chosen:
        idx = groups[key]
        Qk = rows_of(s, keys_all, idx)
        m = s.mask(key)
        rec = {"names_allowed": sizes[key], "queries": len(idx), "runs": {}}
        tops = {}
        # M1: ID filter on the full IVF index
        selector, bm = bitmap_selector(m)
        for p in nprobes:
            D, I, b, lat = timed_search(index, Qk, faiss.SearchParametersIVF(sel=selector, nprobe=p))
            tops[f"M1.np{p}"] = dedupe(I, D, s.vec_concept)[0]
            rec["runs"][f"M1.np{p}"] = {"batch_ms_per_q": 1000 * b / len(idx), "latency_ms": lat,
                                         "build_s": 0.0, "extra_bytes": int(bm.nbytes)}
        # M2: sub-index carved from the IVF index (same lists, original ids)
        t = time.time()
        sub = faiss.clone_index(index)
        sub.remove_ids(faiss.IDSelectorNot(selector))
        build = time.time() - t
        for p in nprobes:
            faiss.extract_index_ivf(sub).nprobe = p
            D, I, b, lat = timed_search(sub, Qk)
            tops[f"M2.np{p}"] = dedupe(I, D, s.vec_concept)[0]
            rec["runs"][f"M2.np{p}"] = {"batch_ms_per_q": 1000 * b / len(idx), "latency_ms": lat,
                                         "build_s": build, "extra_bytes": int(sub.ntotal) * ivf.code_size}
        del sub
        # M3: exact flat index over the allowed names
        if X is None:
            X = reconstruct_all(ivf)
        t = time.time()
        ids = np.flatnonzero(m)
        flat = faiss.IndexIDMap2(faiss.IndexFlatIP(ivf.d))
        flat.add_with_ids(X[ids], ids.astype(np.int64))
        build = time.time() - t
        D, I, b, lat = timed_search(flat, Qk)
        tops["M3"] = dedupe(I, D, s.vec_concept)[0]
        rec["runs"]["M3"] = {"batch_ms_per_q": 1000 * b / len(idx), "latency_ms": lat,
                             "build_s": build, "extra_bytes": int(len(ids)) * ivf.code_size}
        del flat

        def agree(a, b):
            return {"top1_same": float(np.mean(tops[a][:, 0] == tops[b][:, 0])),
                    "top10_same_set": float(np.mean([set(x[:10]) == set(y[:10])
                                                     for x, y in zip(tops[a], tops[b])]))}
        rec["agreement"] = {f"M1~M2 np{p}": agree(f"M1.np{p}", f"M2.np{p}") for p in nprobes}
        rec["agreement"]["M1 np1000~M3"] = agree("M1.np1000", "M3")
        out["types"][key] = rec
        log(f"[{s.ds}] {key}: {sizes[key]} names, {len(idx)} queries: {json.dumps(rec['agreement'])}")
    json.dump(out, open(OUT / f"runs/{s.ds}.mech.json", "w"), indent=1)


if __name__ == "__main__":
    faiss.omp_set_num_threads(os.cpu_count())
    phase, ds = sys.argv[1], sys.argv[2]
    s = Setup(ds)
    log(f"[{ds}] {len(s.rows)} dev+test mentions, {len(s.text_row)} texts, phase {phase}")
    {"exact": exact, "ivf": ivf_runs, "mech": mech}[phase](s)
    log("done")
