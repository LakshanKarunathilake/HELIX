#!/usr/bin/env python3
"""Mac side of the study index rebuild: extract what the server needs from the original index.

Writes to OUT:
  texts.jsonl       the text of every index row, in index order (one JSON string per line)
  centroids.npy     the original index's 1000 cluster centres (float32, 1000 x 768)
  list_sizes.npy    how many vectors the original index holds per cluster
  sample_ids.npy / sample_vecs.npy   up to 5 original vectors per cluster, for comparison
  meta.json         counts and the original index's settings
Nothing is changed in the original files.
"""
import hashlib
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

IDX = sys.argv[1]            # .../bioASQ_index.faiss
CSV = sys.argv[2]            # .../bioASQ_index_processed_data.csv
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV, usecols=["index_id", "processed_text"], dtype=str, keep_default_na=False)
assert (df["index_id"].astype(int).to_numpy() == np.arange(len(df))).all(), "index_id is not 0..N-1"
with open(OUT / "texts.jsonl", "w", encoding="utf-8") as f:
    for t in df["processed_text"]:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print("texts:", len(df), flush=True)

try:
    index = faiss.read_index(IDX, faiss.IO_FLAG_MMAP)
except Exception as e:
    print("mmap read failed, reading fully:", type(e).__name__, flush=True)
    index = faiss.read_index(IDX)
ivf = faiss.extract_index_ivf(index)
d, nlist = ivf.d, ivf.nlist
assert ivf.ntotal == len(df), (ivf.ntotal, len(df))
cent = faiss.downcast_index(ivf.quantizer).reconstruct_n(0, nlist).astype("float32")
np.save(OUT / "centroids.npy", cent)

sizes = np.array([ivf.invlists.list_size(l) for l in range(nlist)], dtype=np.int64)
np.save(OUT / "list_sizes.npy", sizes)
ids, vecs = [], []
for l in range(nlist):
    n = int(sizes[l])
    if n == 0:
        continue
    k = min(5, n)
    lid = faiss.rev_swig_ptr(ivf.invlists.get_ids(l), n)[:k].copy()
    codes = faiss.rev_swig_ptr(ivf.invlists.get_codes(l), n * d * 4)[: k * d * 4].copy()
    ids.append(lid)
    vecs.append(codes.view("float32").reshape(k, d))
np.save(OUT / "sample_ids.npy", np.concatenate(ids))
np.save(OUT / "sample_vecs.npy", np.vstack(vecs))
norms = np.linalg.norm(np.vstack(vecs), axis=1)
meta = {"ntotal": int(ivf.ntotal), "d": int(d), "nlist": int(nlist), "metric": int(ivf.metric_type),
        "nprobe_default": int(ivf.nprobe), "sample": int(sum(len(i) for i in ids)),
        "sample_norm_min": float(norms.min()), "sample_norm_max": float(norms.max()),
        "empty_lists": int((sizes == 0).sum())}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
for p in sorted(OUT.iterdir()):
    print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name, p.stat().st_size)
