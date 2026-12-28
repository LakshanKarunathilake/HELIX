"""E5: what the model may see, for every mention of dev and test on the strong lists.

Same records as eval/debate/snapshot.py (names, aliases, definitions, types, a 4,000-character context), but the
candidates are ``core.top(row, 10)`` (ties shuffled with the protocol's seed, then cut) and the ids are those of
``core.load``. Nothing about gold, old ids, ties or call policies is written. ``docs.jsonl`` has no relations:
view V1 never shows them.

  python -m eval.revision.llm_snapshots build    # llm/snapshots/<dataset>.<split>/, the trial, checks, results/llm_bundle.json
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from eval.debate import prompts
from eval.debate.data import Snapshot, context_window, read_jsonl, sample_docs, write_jsonl
from eval.debate.pipeline import Agent, Pipeline
from eval.debate.snapshot import concept_texts, definitions, semantic_types

from eval import paths

from . import core

LLM = core.OUT / "llm"
SNAPS = LLM / "snapshots"
ORDER = ("bc5cdr-chem", "bc5cdr-dis", "medmentions")          # the order of the runs: BC5CDR first
SPLITS = ("dev", "test")
TRIAL = {"bc5cdr-chem": 60, "bc5cdr-dis": 60, "medmentions": 200}
MODELS = {"qwen": "nvidia/Qwen3.8-27B-NVFP4", "medgemma": "google/medgemma-2-26B-A4B-it"}
RATES = {"qwen": (0.72, 0.85), "medgemma": (1.65, 1.65)}       # requests per second in the earlier runs
PUBTATOR = paths.CDR_PUBTATOR
OLD_MANIFEST = core.MAIN / "eval/out/debate/runs/full-test/medmentions.test/manifest.json"
OLD_SNAPS = core.MAIN / "eval/out/debate/snapshots"
OLD_CALLS = core.MAIN / "eval/out/debate/runs/full-test/bc5cdr-dis.test/calls.jsonl"
MENTION_KEYS = {"id", "track", "doc", "text", "expanded", "type", "context", "cands"}
GOLD_KEY = re.compile(rb'"gold(_old)?"\s*:')         # a gold field; the word itself is a chemical name
CAND_KEYS = {"id", "label", "aliases", "types", "type_names", "definition", "score"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def in_main():
    """The paper's loaders read paths relative to the main checkout."""
    before = os.getcwd()
    os.chdir(core.MAIN)
    try:
        yield
    finally:
        os.chdir(before)


# -- records ----------------------------------------------------------------------------------------------------------

def concept_maker(lookup: dict, defs: dict, type_names: dict, cui_types: dict, cuis: dict):
    """cid -> the candidate record of eval/debate/snapshot.py (without the score)."""
    cache: dict[str, dict] = {}

    def concept(cid: str) -> dict:
        if cid not in cache:
            found = [lookup[p] for p in (cid, *[p for p in cid.split("|") if p]) if p in lookup]
            mine = sorted(cuis.get(cid, ()))
            tuis = sorted({t for c in mine for t in cui_types.get(c, ())})
            cache[cid] = {"id": cid, "label": found[0][0] if found else cid,
                          "aliases": found[0][1] if found else [],
                          "types": ", ".join(type_names.get(t, t) for t in tuis),
                          "type_names": [type_names.get(t, t) for t in tuis],
                          "definition": next((defs[c] for c in mine if c in defs), "")}
        return cache[cid]
    return concept


def mention_record(dataset: str, row: dict, text: str, type_name: str, concept) -> dict:
    return {"id": row["id"], "track": dataset, "doc": row["doc"], "text": row["text"], "expanded": row["expanded"],
            "type": type_name, "context": context_window(text, row["span"]),
            "cands": [{**concept(cid), "score": float(score)} for cid, score in core.top(row, 10)]}


def ordered(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (r["doc"], int(r["span"].split("-")[0]), r["id"]))


def write(folder: Path, mentions: list[dict], manifest: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "mentions.jsonl", mentions)
    write_jsonl(folder / "docs.jsonl", [{"doc": d, "relations": []} for d in dict.fromkeys(m["doc"] for m in mentions)])
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def requests(snap: Snapshot, model: str) -> dict:
    """{mention id: request key} exactly as Pipeline.answers builds them (view V1, temperature 0)."""
    pipe, agent = Pipeline(snap, None, 0), Agent("V1", model, "V1")
    return {mid: pipe._request(agent, snap.mentions[mid], prompts.answer_prompt(snap, snap.mentions[mid], "V1"),
                               "answer").key
            for mid in snap.order if snap.mentions[mid]["cands"]}


# -- build ------------------------------------------------------------------------------------------------------------

def build() -> dict:
    from eval.run_hint_analysis import load_doc_texts

    inputs = {"core.py": sha256(Path(core.__file__)),
              **{p.name: sha256(p) for p in sorted(core.LISTS.glob("*.pkl"))}}
    rows = {(ds, sp): ordered(core.load(ds, sp)) for ds in ORDER for sp in SPLITS}
    kbs = {ds: core.load_kb(ds) for ds in ORDER}
    ids = {ds: {c for sp in SPLITS for r in rows[ds, sp] for c, _ in core.top(r, 10)} for ds in ORDER}
    umls = ids["medmentions"]
    mesh = {p for ds in ("bc5cdr-chem", "bc5cdr-dis") for c in ids[ds] for p in core.id_parts(c)}
    assert not umls & mesh, "a MeSH code looks like a CUI"
    log(f"reading names for {len(umls)} CUIs and {len(mesh)} MeSH codes")
    lookup = concept_texts(core.META / "MRCONSO.RRF", umls, mesh)
    cuis_all = {c for ds in ORDER for i in ids[ds] for c in kbs[ds]["cuis"].get(i, ())}
    defs = definitions(core.META / "MRDEF.RRF", cuis_all)
    type_names, cui_types = semantic_types(core.META / "MRSTY.RRF")
    log("names, definitions and types read")

    out: dict = {"inputs": inputs, "prompts_version": prompts.version(), "snapshots": {}}
    for ds in ORDER:
        with in_main():
            texts = load_doc_texts(ds, PUBTATOR)
        concept = concept_maker(lookup, defs, type_names, cui_types, kbs[ds]["cuis"])
        for sp in SPLITS:
            mentions = [mention_record(ds, r, texts[r["doc"]], type_names.get(r["type"], r["type"]), concept)
                        for r in rows[ds, sp]]
            unnamed = sum(c["label"] == c["id"] for m in mentions for c in m["cands"])
            manifest = {"track": ds, "split": sp, "documents": len({m["doc"] for m in mentions}),
                        "mentions": len(mentions), "candidates": "the first 10 of core.top (strong lists)",
                        "relations": "none: view V1 never shows relations, so docs.jsonl holds none",
                        "candidates_without_name": unnamed}
            write(SNAPS / f"{ds}.{sp}", mentions, manifest)
            if sp == "dev":
                sizes: dict[str, int] = {}
                for m in mentions:
                    sizes[m["doc"]] = sizes.get(m["doc"], 0) + 1
                chosen = set(sample_docs(sizes, TRIAL[ds], core.SEED, set()))
                trial = [m for m in mentions if m["doc"] in chosen]
                write(SNAPS / "trial" / f"{ds}.dev", trial,
                      {**manifest, "documents": len(chosen), "mentions": len(trial),
                       "candidates_without_name": sum(c["label"] == c["id"] for m in trial for c in m["cands"]),
                       "trial": f"whole dev documents in a seeded order ({core.SEED}) until >= {TRIAL[ds]} mentions"})
            log(f"{ds}.{sp}: {len(mentions)} mentions, {unnamed} candidates without a name")
    out["checks"] = check(rows)
    out["snapshots"] = summary()
    out["prompt_samples"] = samples()
    return out


# -- checks -----------------------------------------------------------------------------------------------------------

def check(rows: dict) -> dict:
    """Candidate order, nothing beyond the allowed fields, agreement with the earlier snapshots, prompt wording."""
    out: dict = {}
    old_version = json.loads(OLD_MANIFEST.read_text())["prompts"]
    out["prompts_version"] = {"now": prompts.version(), "earlier_full_test_run": old_version,
                              "same": prompts.version() == old_version}
    assert out["prompts_version"]["same"], out["prompts_version"]
    for ds in ORDER:
        for sp in SPLITS:
            folder = SNAPS / f"{ds}.{sp}"
            mentions = read_jsonl(folder / "mentions.jsonl")
            by_id = {m["id"]: m for m in mentions}
            assert set(by_id) == {r["id"] for r in rows[ds, sp]} and len(by_id) == len(mentions)
            order = sum([c["id"] for c in by_id[r["id"]]["cands"]] == [c for c, _ in core.top(r, 10)]
                        and [c["score"] for c in by_id[r["id"]]["cands"]] == [s for _, s in core.top(r, 10)]
                        for r in rows[ds, sp])
            extra = sum(set(m) != MENTION_KEYS or any(set(c) != CAND_KEYS for c in m["cands"]) for m in mentions)
            files = sorted(p.name for p in folder.iterdir())
            words = sum(bool(GOLD_KEY.search(line)) for p in folder.iterdir() for line in open(p, "rb"))
            old = old_agreement(ds, sp, by_id)
            out[f"{ds}.{sp}"] = {"order_equals_core_top": order, "mentions": len(mentions),
                                 "records_with_other_fields": extra, "files": files,
                                 "lines_with_gold_keys": words, **old}
            assert order == len(mentions) and not extra and not words and files == [
                "docs.jsonl", "manifest.json", "mentions.jsonl"], out[f"{ds}.{sp}"]
            log(f"{ds}.{sp}: checks passed {out[f'{ds}.{sp}']}")
    out["earlier_prompt_rebuilt"] = earlier_prompt()
    return out


def old_agreement(ds: str, sp: str, by_id: dict) -> dict:
    """Fields that should not have changed since the earlier snapshots (same documents, same UMLS release)."""
    path = OLD_SNAPS / f"{ds}.{sp}" / "mentions.jsonl"
    if not path.exists():
        return {}
    same_m = diff_m = same_c = diff_c = 0
    examples = []
    for old in read_jsonl(path):
        new = by_id.get(old["id"])
        if new is None:
            continue
        if all(old[k] == new[k] for k in ("text", "expanded", "type", "context", "doc")):
            same_m += 1
        else:
            diff_m += 1
        mine = {c["id"]: c for c in new["cands"]}
        for c in old["cands"]:
            if c["id"] in mine:
                if all(c[k] == mine[c["id"]][k] for k in ("label", "aliases", "types", "definition")):
                    same_c += 1
                else:
                    diff_c += 1
                    if len(examples) < 3:
                        examples.append({k: [c[k], mine[c["id"]][k]] for k in ("id", "label", "types")
                                         if k == "id" or c[k] != mine[c["id"]][k]})
    return {"earlier_mentions_same_fields": same_m, "earlier_mentions_different": diff_m,
            "earlier_candidates_same_text": same_c, "earlier_candidates_different": diff_c,
            "earlier_candidate_differences_examples": examples}


def earlier_prompt() -> dict:
    """Rebuild one prompt of the earlier full test run from its snapshot with today's code: must be byte-identical."""
    snap = Snapshot.load(OLD_SNAPS / "bc5cdr-dis.test")
    with open(OLD_CALLS, encoding="utf-8") as f:
        for line in f:
            call = json.loads(line)
            if call["meta"].get("view") == "V1" and call["meta"].get("stage") == "answer":
                break
    m = snap.mentions[call["meta"]["mention"]]
    system, user, ids = prompts.answer_prompt(snap, m, "V1")
    same = (system, user, ids) == (call["system"], call["user"], call["ids"])
    assert same, "today's code words the V1 prompt differently from the earlier run"
    return {"mention": m["id"], "system_user_ids_identical": same}


def summary() -> dict:
    """Distinct requests per corpus and split (and how repeated mentions collapse), with run-time estimates."""
    out = {}
    folders = [SNAPS / f"{ds}.{sp}" for ds in ORDER for sp in SPLITS] + [SNAPS / "trial" / f"{ds}.dev" for ds in ORDER]
    for folder in folders:
        snap = Snapshot.load(folder)
        keys = {name: requests(snap, model) for name, model in MODELS.items()}
        q = keys["qwen"]
        groups: dict[tuple, set] = {}
        for mid in snap.order:
            m = snap.mentions[mid]
            groups.setdefault((m["doc"], m["text"], m["expanded"], m["type"]), set()).add(mid)
        repeated = [g for g in groups.values() if len(g) > 1]
        one = sum(len({q[i] for i in g}) == 1 for g in repeated)
        same_context_split = sum(len({snap.mentions[i]["context"] for i in g}) == 1 and len({q[i] for i in g}) > 1
                                 for g in repeated)
        assert same_context_split == 0, f"{folder.name}: repeated mentions with one context give several requests"
        name = folder.name if folder.parent == SNAPS else f"trial/{folder.name}"
        distinct = len(set(q.values()))
        out[name] = {"split": folder.name.split(".")[1], "mentions": len(snap.order),
                     "documents": len(snap.by_doc), "empty_lists": len(snap.order) - len(q),
                     "distinct_requests": distinct, "distinct_requests_medgemma": len(set(keys["medgemma"].values())),
                     "repeated_mention_groups": len(repeated), "groups_with_one_request": one,
                     "groups_split_by_context_window": len(repeated) - one, "snapshot_digest": snap.digest(),
                     "hours_qwen": [round(distinct / r / 3600, 2) for r in reversed(RATES["qwen"])],
                     "hours_medgemma": round(distinct / RATES["medgemma"][0] / 3600, 2)}
        log(f"{name}: {out[name]}")
    return out


def samples() -> list[str]:
    """Five dev mentions per corpus, the full prompt printed to llm/prompt-samples.txt to be read by a person."""
    rng, lines, chosen = random.Random(core.SEED), [], []
    for ds in ORDER:
        snap = Snapshot.load(SNAPS / f"{ds}.dev")
        tied = [i for i in snap.order if len({c["score"] for c in snap.mentions[i]["cands"][:2]}) == 1
                and len(snap.mentions[i]["cands"]) > 1]
        picks = rng.sample(snap.order, 4) + (rng.sample(tied, 1) if tied else rng.sample(snap.order, 1))
        for mid in picks:
            system, user, ids = prompts.answer_prompt(snap, snap.mentions[mid], "V1")
            chosen.append(mid)
            lines += ["=" * 100, f"{mid}  (allowed ids: {ids} + NIL)", "-" * 40 + " system", system,
                      "-" * 40 + " user", user]
    (LLM / "prompt-samples.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return chosen


def main(argv: list[str]) -> int:
    results = core.OUT / "results" / "llm_bundle.json"
    if argv[:1] == ["build"]:
        out = build()
        out["note"] = ("E5 snapshots. split: dev and test; lists: strong lists (lists/*.pkl, sha256 in inputs); "
                       "tie handling: ties shuffled with seed 20261216 before the cut to 10 (core.top); "
                       "id scoring: not scored here (no gold in the snapshots); n = mentions, documents per snapshot.")
        results.write_text(json.dumps(out, indent=2))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
