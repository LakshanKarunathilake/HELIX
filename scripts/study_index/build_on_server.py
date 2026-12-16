#!/usr/bin/env python3
"""Rebuild the study's UMLS search index on a machine whose memory cannot be fully trusted.

It reproduces the original index (same texts in the same order, same model and adapter, same
encoding, same 1000 cluster centres) and checks its own work at every step:

  check     encode the 5,000 reference texts and compare with the original vectors
  encode    encode all texts into shard files (250,000 vectors each) with a manifest of SHA-256;
            resumable, every shard is read back and verified before it is accepted
  assemble  add the shards, in order, to an IVF index that uses the original cluster centres,
            and write it (to <out>.tmp, then renamed)
  verify    read the index back in a fresh process and check every vector and id

Every check that fails stops the run with a non-zero exit. Paths are given on the command line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SHARD = 250_000
MAX_LEN = 25                      # as in the original index config
MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def die(msg):
    log("FAILED:", msg)
    sys.exit(1)


def sha(path: Path, chunk=64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_texts(inp: Path) -> list[str]:
    with open(inp / "texts.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Encoder:
    def __init__(self, adapter: str, threads: int, batch: int):
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer
        torch.set_num_threads(threads)
        self.torch, self.batch = torch, batch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoAdapterModel.from_pretrained(MODEL)
        name = self.model.load_adapter(adapter, source="local")
        self.model.set_active_adapters(name)
        if hasattr(self.model, "set_active_head"):
            try:
                self.model.set_active_head(None)
            except Exception:
                pass
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def __call__(self, texts: list[str]) -> np.ndarray:
        # Batches of similar length, padded only to their longest text: padded tokens are masked,
        # so the vectors are the same as with padding to MAX_LEN, at a fraction of the work.
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = [texts[j] for j in order[i:i + self.batch]]
            toks = self.tok(chunk, padding="longest", max_length=MAX_LEN, truncation=True,
                            return_tensors="pt", add_special_tokens=True)
            with self.torch.inference_mode():
                # base_model: with adapters 1.3 the model itself returns a language-model output
                out.append(self.model.base_model(**toks).last_hidden_state[:, 0, :].numpy())
        x = np.empty((len(texts), out[0].shape[1]), dtype="float32")
        x[order] = np.vstack(out)                      # back into the order the texts came in
        n = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(x).all() or (n < 1e-6).any():
            die("encoder produced a non-finite or empty vector")
        return x / n                                    # the same as faiss.normalize_L2


def cmd_check(a):
    inp = Path(a.inputs)
    texts = load_texts(inp)
    ids = np.load(inp / "sample_ids.npy")
    ref = np.load(inp / "sample_vecs.npy")
    enc = Encoder(a.adapter, a.threads, a.batch)
    t = time.time()
    got = enc([texts[i] for i in ids])
    dt = time.time() - t
    cos = (got * ref).sum(axis=1)
    log(f"encoded {len(ids)} reference texts in {dt:.0f}s = {len(ids)/dt:.0f} texts/s; "
        f"full run of {len(texts):,} would take about {len(texts)/(len(ids)/dt)/3600:.1f} h")
    log(f"cosine with the original vectors: min {cos.min():.6f}, mean {cos.mean():.6f}, "
        f"below 0.999: {(cos < 0.999).sum()}")
    if cos.min() < 0.99:
        die("the encoder does not reproduce the original vectors (model, adapter or settings differ)")
    log("check passed")


def cmd_encode(a):
    inp, work = Path(a.inputs), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    texts = load_texts(inp)
    n = len(texts)
    manifest_path = work / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    enc = Encoder(a.adapter, a.threads, a.batch)
    nshards = (n + SHARD - 1) // SHARD
    t0 = time.time()
    done_before = len(manifest)
    for s in range(nshards):
        name = f"shard_{s:04d}.npy"
        path = work / name
        if name in manifest and path.exists() and sha(path) == manifest[name]["sha256"]:
            continue
        lo, hi = s * SHARD, min(n, (s + 1) * SHARD)
        t = time.time()
        x = enc(texts[lo:hi])
        np.save(path, x)
        back = np.load(path)                                   # read back what the disk holds
        if not np.array_equal(back, x):
            die(f"{name}: what was written differs from what was computed")
        h = sha(path)
        if sha(path) != h:
            die(f"{name}: the file reads back differently on a second read")
        norms = np.linalg.norm(back, axis=1)
        if not (np.isfinite(back).all() and np.abs(norms - 1).max() < 1e-4):
            die(f"{name}: non-finite values or vectors that are not unit length")
        manifest[name] = {"sha256": h, "rows": hi - lo, "start": lo}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        left = nshards - len(manifest)
        rate = (hi - lo) / (time.time() - t)
        log(f"{name} done ({hi:,}/{n:,}); {rate:.0f} texts/s; about {left*SHARD/rate/60:.0f} min left")
    log(f"encode finished: {len(manifest)}/{nshards} shards ({done_before} were already done), "
        f"{(time.time()-t0)/60:.0f} min this run")


def cmd_assemble(a):
    import faiss
    inp, work, out = Path(a.inputs), Path(a.work), Path(a.out)
    manifest = json.loads((work / "manifest.json").read_text())
    meta = json.loads((inp / "meta.json").read_text())
    nshards = (meta["ntotal"] + SHARD - 1) // SHARD
    if len(manifest) != nshards:
        die(f"{len(manifest)} shards in the manifest, {nshards} needed")
    cent = np.load(inp / "centroids.npy")
    q = faiss.IndexFlatIP(meta["d"])
    q.add(cent)
    index = faiss.IndexIVFFlat(q, meta["d"], meta["nlist"], faiss.METRIC_INNER_PRODUCT)
    index.nprobe = 1
    if not index.is_trained:
        die("the index is not trained after loading the centres")
    for s in range(nshards):
        name = f"shard_{s:04d}.npy"
        path = work / name
        if sha(path) != manifest[name]["sha256"]:
            die(f"{name} no longer matches its recorded hash")
        x = np.load(path)
        if not (np.isfinite(x).all() and np.abs(np.linalg.norm(x, axis=1) - 1).max() < 1e-4):
            die(f"{name}: bad values on reading")
        index.add(x)
        if s % 4 == 0:
            log(f"added {index.ntotal:,} vectors")
    if index.ntotal != meta["ntotal"]:
        die(f"{index.ntotal} vectors, expected {meta['ntotal']}")
    tmp = out.with_name(out.name + ".tmp")
    faiss.write_index(index, str(tmp))
    os.replace(tmp, out)
    log(f"index written: {out} ({out.stat().st_size:,} bytes)")


def cmd_verify(a):
    import faiss
    inp, out = Path(a.inputs), Path(a.out)
    meta = json.loads((inp / "meta.json").read_text())
    index = faiss.read_index(str(out))
    ivf = faiss.extract_index_ivf(index)
    d, nlist, N = ivf.d, ivf.nlist, ivf.ntotal
    if (N, d, nlist) != (meta["ntotal"], meta["d"], meta["nlist"]):
        die(f"shape {(N, d, nlist)} differs from the original {(meta['ntotal'], meta['d'], meta['nlist'])}")
    if ivf.metric_type != meta["metric"]:
        die("metric differs from the original")
    seen = np.zeros(N, dtype=bool)
    sizes = np.zeros(nlist, dtype=np.int64)
    bad_vec = 0
    got = {}
    want_arr = np.load(inp / "sample_ids.npy")
    for l in range(nlist):
        n = int(ivf.invlists.list_size(l))
        sizes[l] = n
        if n == 0:
            continue
        ids = faiss.rev_swig_ptr(ivf.invlists.get_ids(l), n).copy()
        if ids.min() < 0 or ids.max() >= N or seen[ids].any():
            die(f"list {l}: ids out of range or repeated")
        seen[ids] = True
        v = faiss.rev_swig_ptr(ivf.invlists.get_codes(l), n * d * 4).view("float32").reshape(n, d)
        ok = np.isfinite(v).all(axis=1) & (np.abs(np.linalg.norm(v, axis=1) - 1) < 1e-3)
        bad_vec += int((~ok).sum())
        for j in np.flatnonzero(np.isin(ids, want_arr)):
            got[int(ids[j])] = (l, v[j].copy())
    if not seen.all():
        die(f"{int((~seen).sum())} ids are missing")
    if bad_vec:
        die(f"{bad_vec} vectors are not finite and unit length")
    log(f"all {N:,} ids present once; every vector finite and unit length")
    orig_sizes = np.load(inp / "list_sizes.npy")
    moved = int(np.abs(sizes - orig_sizes).sum() // 2)
    log(f"cluster sizes versus the original: at least {moved:,} vectors ({moved / N:.4%}) sit in a different cluster")
    ids = np.load(inp / "sample_ids.npy")
    ref = np.load(inp / "sample_vecs.npy")
    cos = np.array([(got[int(i)][1] * ref[k]).sum() for k, i in enumerate(ids) if int(i) in got])
    log(f"reference vectors found: {len(cos)}/{len(ids)}; cosine min {cos.min():.6f}, mean {cos.mean():.6f}")
    if len(cos) < 0.9 * len(ids) or cos.min() < 0.99:
        die("reference vectors do not match the original")
    log("verify passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["check", "encode", "assemble", "verify"])
    ap.add_argument("--inputs", default="/in")
    ap.add_argument("--adapter", default="/adapter")
    ap.add_argument("--work", default="/build/shards")
    ap.add_argument("--out", default="/build/bioASQ_index.faiss")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    {"check": cmd_check, "encode": cmd_encode, "assemble": cmd_assemble, "verify": cmd_verify}[a.stage](a)


if __name__ == "__main__":
    main()
