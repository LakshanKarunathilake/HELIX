"""Step 1: encode the unique dev+test mention texts of each dataset exactly as the KB server does
(PubMedBERT + local adapter, padding to the index's max_length, CLS vector, L2-normalised).
Runs without faiss (faiss and torch in one process crash on macOS).

  python eval/type_filter/encode.py            # all three datasets
Writes vectors/<dataset>.npz (texts, vecs).
"""
import csv
import json
import sys
import time

import numpy as np
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

from common import INDEX as BY_KB, OUT, TYPESCOPE  # noqa: E402  (no torch or faiss in common)
INDEX = {"medmentions": BY_KB["umls"],
         "bc5cdr-chem": BY_KB["mesh"],
         "bc5cdr-dis": BY_KB["mesh"]}
SPLITS = ("dev", "test")


def mention_texts(dataset):
    path = TYPESCOPE / f"{dataset}.mentions.tsv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r["split"] in SPLITS]
    return sorted({r["entity_text"] for r in rows})


def load_model(config):
    tok = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoAdapterModel.from_pretrained(config["model_name"])
    model.set_active_adapters(model.load_adapter(config["adapter_path"], source="local"))
    model.active_head = None                 # as the server: plain encoder output
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return tok, model.to(dev).eval(), dev


def embed(texts, tok, model, dev, max_length, bs=128):
    out = []
    for a in range(0, len(texts), bs):
        t = tok(texts[a:a + bs], padding="max_length", max_length=max_length, truncation=True,
                return_tensors="pt")
        with torch.no_grad():
            h = model(**{k: v.to(dev) for k, v in t.items()}).last_hidden_state[:, 0, :]
        out.append(h.float().cpu().numpy())
        if (a // bs) % 50 == 0:
            print(f"  {a + len(texts[a:a + bs])}/{len(texts)}", flush=True)
    v = np.vstack(out).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    (OUT / "vectors").mkdir(parents=True, exist_ok=True)
    pools = "--pools" in sys.argv          # re-ranker list rebuild: texts from rebuild_pools.py queries
    datasets = [a for a in sys.argv[1:] if not a.startswith("--")] or list(INDEX)
    loaded = {}
    for ds in datasets:
        config = json.load(open(f"{INDEX[ds]}_config.json"))
        key = (config["model_name"], config["adapter_path"])
        if key not in loaded:
            loaded = {key: load_model(config)}
        tok, model, dev = loaded[key]
        texts = json.load(open(OUT / f"pools/{ds}.texts.json")) if pools else mention_texts(ds)
        t0 = time.time()
        print(f"[{ds}] {len(texts)} texts, max_length {config['max_length']}, {dev}", flush=True)
        vecs = embed(texts, tok, model, dev, config["max_length"])
        out = f"vectors/{ds}.pools.npz" if pools else f"vectors/{ds}.npz"
        np.savez(OUT / out, texts=np.array(texts, dtype=object), vecs=vecs)
        print(f"[{ds}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
