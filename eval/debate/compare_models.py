"""The table of five models: one call, vote and debate per model on the test mentions that every run answered, next to the
first candidate of the search and a random order of its ties. Annotated ids as published, not updated.

  python -m eval.debate.compare_models
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

from eval import paths

DEBATE = paths.OUT / "debate"
TRACKS = ("medmentions", "bc5cdr-chem", "bc5cdr-dis")
METHODS = ("single:V1", "same-views:g1:vote", "same-views:g1:debate")
TIE = 1e-6


def runs(track: str) -> dict:
    """Run folders: Qwen3.8-27B, MedGemma 2 26B, then Qwen3.5-9B, Qwen3.5-4B and MedGemma 2 E4B."""
    corpus = "medmentions" if track == "medmentions" else "bc5cdr"
    small = {m: DEBATE / f"runs-small/{m}-{corpus}" for m in ("q9", "q4", "e4")}
    return {"Q27": DEBATE / "runs/full-test", "MG26": DEBATE / "runs-medgemma/test", **small}


def lines(path):
    with open(path, encoding="utf-8") as f:
        yield from map(json.loads, f)


def search_rows(ids: list[str], cands: dict, gold: dict) -> dict:
    """First candidate as returned, expected value over a random order of the first tie, and any of the ten."""
    first = chance = offered = 0.0
    for i in ids:
        c = cands[i]
        if not c:
            continue
        tied = [x for x in c if abs(x["score"] - c[0]["score"]) < TIE]
        first += c[0]["id"] in gold[i]
        chance += sum(x["id"] in gold[i] for x in tied) / len(tied)
        offered += any(x["id"] in gold[i] for x in c)
    return {k: round(100 * v / len(ids), 2) for k, v in (("first", first), ("random tie", chance), ("in list", offered))}


def compare(track: str) -> dict:
    folder = DEBATE / "snapshots" / f"{track}.test"
    gold = {g["id"]: set(g["gold"]) for g in lines(folder / "gold.jsonl")}
    cands = {m["id"]: m["cands"] for m in lines(folder / "mentions.jsonl")}
    answers = {model: {m: {} for m in METHODS} for model in runs(track)}
    for model, run in runs(track).items():
        for d in lines(run / f"{track}.test/decisions.jsonl"):
            if d["method"] in METHODS:
                answers[model][d["method"]][d["id"]] = d["answer"]
    ids = [i for i in cands if all(i in done for a in answers.values() for done in a.values())]
    accuracy = {model: [round(100 * sum(a[m][i] in gold[i] for i in ids) / len(ids), 2) for m in METHODS]
                for model, a in answers.items()}
    return {"mentions": len(ids), "of": len(cands), "accuracy": accuracy, "search": search_rows(ids, cands, gold)}


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for track, result in zip(TRACKS, pool.map(compare, TRACKS)):
            print(track, json.dumps(result, indent=1))
