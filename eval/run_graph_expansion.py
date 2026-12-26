#!/usr/bin/env python3
"""Exploratory: can the knowledge graph add candidates that search missed? No LLM calls.

For each mention of a debate snapshot, take the concepts one MRREL step away from its
candidates (sibling relations excluded), keep those whose type fits, rank them by the
search encoder's name similarity to the mention, and ask how often the gold concept is
among the best K. The control spends the same K extra places on search itself (ranks
11..10+K of the type-scoped pool).

  python eval/run_graph_expansion.py --data-root . --split dev \\
      --umls-meta "$UMLS_META" --semgroups "$UMLS_SEMGROUPS" \\
      --adapter sapbert-mesh-adapter [--picks-run <run dir>]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.debate.data import Snapshot, id_parts, independent, read_jsonl  # noqa: E402
from eval.run_type_scoped_baseline import build_scope, load_cache, load_rows  # noqa: E402

TRACKS = ("medmentions", "bc5cdr-chem", "bc5cdr-dis")
BASE_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
EXTRA = (3, 5, 10)
MAX_NAMES = 30


def hit(ids, gold: set[str]) -> bool:
    return any(id_parts(i) & gold for i in ids)


def read_relations(mrrel: Path, wanted: set[str]) -> dict[str, set]:
    out: dict[str, set] = {}
    with open(mrrel, encoding="utf-8") as f:
        for line in f:
            c1, _, _, rel, c2 = line.split("|", 5)[:5]
            if c1 in wanted and rel != "SIB" and c1 != c2:
                out.setdefault(c1, set()).add(c2)
    return out


def read_names(mrconso: Path, cuis: set[str]) -> tuple[dict, dict, dict]:
    """(CUI -> names, CUI -> MeSH codes, MeSH code -> names) for the wanted CUIs."""
    umls: dict[str, dict] = {}
    codes: dict[str, set] = {}
    mesh: dict[str, dict] = {}
    with open(mrconso, encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            if c[0] not in cuis or c[1] != "ENG" or c[16] != "N":
                continue
            preferred = c[2] == "P" and c[4] == "PF"
            _add(umls.setdefault(c[0], {}), c[14], preferred)
            if c[11] == "MSH":
                codes.setdefault(c[0], set()).add(c[13])
                _add(mesh.setdefault(c[13], {}), c[14], c[12] in ("MH", "NM"))
    return umls, codes, mesh


def _add(names: dict, text: str, preferred: bool) -> None:
    key = text.lower()
    if key not in names and (len(names) < MAX_NAMES or preferred):
        names[key] = text


class Encoder:
    """The search encoder (base model + adapter, CLS vector, unit length)."""

    def __init__(self, adapter: str, max_length: int = 25, batch: int = 256):
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        self.torch, self.max_length, self.batch = torch, max_length, batch
        self.device = "cuda" if torch.cuda.is_available() else \
            "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoAdapterModel.from_pretrained(BASE_MODEL)
        model.set_active_adapters(model.load_adapter(adapter, source="local"))
        # as kb/search_sapbert_index.py: no prediction head, so forward gives hidden states
        if hasattr(model, "set_active_head"):
            try:
                model.set_active_head(None)
            except Exception:
                pass
        if hasattr(model, "active_head"):
            model.active_head = None
        if not model.active_adapters:
            raise SystemExit("the adapter did not activate")
        self.model = model.to(self.device).eval()
        self.vectors: dict = {}

    def embed(self, texts) -> None:
        todo = sorted({t for t in texts if t not in self.vectors}, key=len)
        torch = self.torch
        for start in range(0, len(todo), self.batch):
            part = todo[start:start + self.batch]
            tokens = self.tokenizer(part, padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**tokens).last_hidden_state[:, 0, :]
            out = torch.nn.functional.normalize(out, dim=1).cpu()
            self.vectors.update(zip(part, out))
            if start and start % (self.batch * 200) == 0:
                print(f"    embedded {start}/{len(todo)}", flush=True)

    def rank(self, mention: str, concepts: dict) -> list[tuple[str, float]]:
        """[(id, best name similarity)] for {id: names}, most similar first."""
        if not concepts:
            return []
        ids, rows = [], []
        for cid, names in concepts.items():
            for name in names:
                ids.append(cid)
                rows.append(self.vectors[name])
        scores = (self.torch.stack(rows) @ self.vectors[mention]).tolist()
        best: dict[str, float] = {}
        for cid, s in zip(ids, scores):
            best[cid] = max(s, best.get(cid, -1.0))
        return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS))
    ap.add_argument("--umls-meta", required=True)
    ap.add_argument("--semgroups", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--picks-run", help="debate run whose single:V1 answers seed the "
                                        "document-picks variant (omit to skip it)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 3, 10],
                    help="expand the first N candidates")
    a = ap.parse_args(argv)
    root = Path(a.data_root).resolve()
    meta = Path(a.umls_meta).resolve()
    semgroups = Path(a.semgroups).resolve()
    picks_run = Path(a.picks_run).resolve() if a.picks_run else None
    out_dir = root / "eval/out/debate/expansion"
    os.chdir(root)                                    # the pool readers use repo paths

    tracks = {}
    seeds_cuis: set[str] = set()
    for track in a.tracks:
        folder = Path(f"eval/out/debate/snapshots/{track}.{a.split}")
        snap = Snapshot.load(folder)
        gold = {g["id"]: set(g["gold"]) for g in read_jsonl(folder / "gold.jsonl")}
        rows = load_rows(track)
        scope, cand_tuis, _ = build_scope(track, rows, meta, semgroups)
        type_of = {f"{track}:{r['document_id']}:{r['entity_span']}": r["entity_type"] for r in rows}
        cache = load_cache(track)
        picks = {}
        if picks_run:
            picks = {d["id"]: d["answer"] for d in
                     read_jsonl(picks_run / folder.name / "decisions.jsonl") if d["method"] == "single:V1"}
        # candidate id -> CUIs: UMLS ids are CUIs; MeSH ids go through the paper's KB slice
        import pickle
        kb = pickle.load(open(f"eval/out/typescope/{track}.full.{a.split}.kb.pkl", "rb"))

        def cuis_of(cid, kb=kb):
            got = set(kb["cuis"].get(cid, ()))
            for p in id_parts(cid):
                got |= set(kb["cuis"].get(p, ()))
            return got

        tracks[track] = (snap, gold, scope, cand_tuis, type_of, cache, picks, cuis_of)
        for m in snap.mentions.values():
            for c in m["cands"]:
                seeds_cuis |= cuis_of(c["id"])

    print(f"reading relations of {len(seeds_cuis)} seed concepts", flush=True)
    related = read_relations(meta / "MRREL.RRF", seeds_cuis)
    reachable_cuis = set().union(*related.values()) if related else set()
    print(f"reading names of {len(reachable_cuis)} neighbouring concepts", flush=True)
    umls_names, cui_codes, mesh_names = read_names(meta / "MRCONSO.RRF",
                                                   reachable_cuis | seeds_cuis)
    encoder = Encoder(a.adapter)
    results = {}

    for track, (snap, gold, scope, cand_tuis, type_of, cache, picks, cuis_of) in tracks.items():
        is_umls = track == "medmentions"
        names_of = umls_names if is_umls else mesh_names

        def neighbours(mention, seed_ids, mtype):
            cuis = set().union(*(related.get(x, set()) for s in seed_ids for x in cuis_of(s)), set())
            ids = cuis if is_umls else set().union(*(cui_codes.get(c, set()) for c in cuis), set())
            have = set().union(*(id_parts(c["id"]) for c in mention["cands"]), set())
            return {i: list(names_of[i].values()) for i in ids
                    if i not in have and i in names_of
                    and scope.compatible(mtype, cand_tuis(i, ""))}

        routes = [f"top{n}" for n in a.seeds] + (["picks"] if picks else [])
        plans = []
        for mid in snap.order:
            m = snap.mentions[mid]
            mtype = type_of[mid]
            label = m["expanded"] if m.get("expanded") in cache else m["text"]
            pool = [cid for cid, _, types in cache.get(label, [])
                    if scope.compatible(mtype, cand_tuis(cid, types))]
            found = {}
            for n in a.seeds:
                found[f"top{n}"] = neighbours(m, [c["id"] for c in m["cands"][:n]], mtype)
            if picks:
                others = [picks[o] for o in snap.by_doc[m["doc"]]
                          if o != mid and picks.get(o, "NIL") != "NIL"
                          and independent(m, snap.mentions[o])]
                found["picks"] = neighbours(m, others, mtype)
            plans.append((mid, m, label, pool, found))

        print(f"[{track}] {len(plans)} mentions; embedding names", flush=True)
        texts = {label for _, _, label, _, _ in plans}
        texts |= {n for *_, found in plans for c in found.values() for ns in c.values() for n in ns}
        encoder.embed(texts)

        # does this encoder reproduce the index? compare with the scores search gave
        sample = [(label, m["cands"][0]) for _, m, label, _, _ in plans[::4] if m["cands"]]
        encoder.embed({n for _, c in sample for n in [c["label"], *c["aliases"]]})
        gaps = [abs(encoder.rank(label, {c["id"]: [c["label"], *c["aliases"]]})[0][1] - c["score"])
                for label, c in sample]
        gaps.sort()
        print(f"  encoder check on {len(gaps)} top candidates: median score gap "
              f"{gaps[len(gaps) // 2]:.4f}, 90th percentile {gaps[int(0.9 * (len(gaps) - 1))]:.4f}",
              flush=True)

        mismatch = sum(m["cands"] != [] and [c["id"] for c in m["cands"]] != pool[:len(m["cands"])]
                       for _, m, _, pool, _ in plans)
        rows_out = []
        for mid, m, label, pool, found in plans:
            have = [c["id"] for c in m["cands"]]
            record = {"id": mid, "doc": m["doc"], "text": m["text"], "in_top10": hit(have, gold[mid]),
                      "search": {k: hit(have + pool[10:10 + k], gold[mid]) for k in EXTRA},
                      "size": {r: len(found[r]) for r in routes}}
            for r in routes:
                ranked = [cid for cid, _ in encoder.rank(label, found[r])[:max(EXTRA)]]
                record[r] = {k: hit(have + ranked[:k], gold[mid]) for k in EXTRA}
                record[f"{r}+search"] = {k: record["search"][k] or record[r][k] for k in EXTRA}
            rows_out.append(record)

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{track}.{a.split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows_out), encoding="utf-8")
        n = len(rows_out)
        pct = lambda f: 100 * sum(f(r) for r in rows_out) / n
        summary = {"encoder_median_gap": gaps[len(gaps) // 2], "mentions": n, "pool_mismatch": mismatch, "top10": pct(lambda r: r["in_top10"])}
        print(f"\n=== {track} {a.split}: ceiling with 10 candidates {summary['top10']:.1f}% of {n} "
              f"mentions (pool order differs from the snapshot on {mismatch}) ===")
        print(f"  {'extra places filled by':34}" + "".join(f"+{k:<8}" for k in EXTRA)
              + "median neighbours")
        for route in ["search"] + routes + [f"{r}+search" for r in routes]:
            cells = [pct(lambda r, k=k: r[route][k] if k in r[route] else r[route][str(k)]) for k in EXTRA]
            summary[route] = dict(zip(EXTRA, cells))
            size = sorted(r["size"][route] for r in rows_out)[n // 2] if route in routes else ""
            print(f"  {route:34}" + "".join(f"{c:<9.1f}" for c in cells) + str(size))
        results[track] = summary
    (out_dir / f"summary.{a.split}.json").write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
