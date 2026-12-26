"""Current identifiers for the retired MeSH ids in the BC5CDR annotation, from official records only.

  python -m eval.mesh_ids.build fetch   # NLM record of every annotated id that the index does not hold -> records.json
  python -m eval.mesh_ids.build map     # -> mesh_old_to_new.json, the table used by every program

A retired id is followed through the permanent concept number (M...) in its NLM record. Where that leads nowhere, NLM's own
label of the record is looked up among the MeSH headings, and kept only if exactly one id has it. No candidate list and no
model answer is used. ``fetch`` sends nothing but public MeSH ids to id.nlm.nih.gov.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
import urllib.request
from collections import defaultdict

from eval import paths

RECORDS = paths.OUT / "mesh-ids/records.json"


def indexed_ids() -> set[str]:
    with open(f"{paths.INDEX['mesh']}_metadata.pkl", "rb") as f:
        entries = pickle.load(f)
    entries = entries.values() if isinstance(entries, dict) else entries
    return {p for e in entries for p in str(e["entity_id"]).split("|")}


def retired_ids(known: set[str]) -> list[str]:
    """Ids of mentions none of whose annotated ids is in the index."""
    out: set[str] = set()
    for dataset in ("bc5cdr-chem", "bc5cdr-dis"):
        with open(paths.OUT / f"typescope/{dataset}.mentions.tsv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                gold = {g for g in row["gold"].split("|") if g and g != "-1"}
                if not gold & known:
                    out |= gold
    return sorted(out)


def fetch() -> None:
    records = {}
    for old in retired_ids(indexed_ids()):
        try:
            with urllib.request.urlopen(f"https://id.nlm.nih.gov/mesh/{old}.json", timeout=20) as f:
                d = json.load(f)
            records[old] = {"label": d.get("label"), "active": d.get("active"), "last": d.get("lastActiveYear"),
                            "concept": str(d.get("preferredConcept") or "").rsplit("/", 1)[-1]}
        except Exception as error:
            records[old] = {"error": str(error)[:80]}
        time.sleep(0.25)
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text(json.dumps(records, indent=1))
    print(f"{len(records)} records, {sum('error' in r for r in records.values())} errors")


def label(record: dict) -> str:
    value = record.get("label") or ""
    value = value["@value"] if isinstance(value, dict) else value
    return value.replace("[OBSOLETE]", "").strip().lower()


def current_ids(records: dict, known: set[str], mrconso) -> dict[str, list[str]]:
    """{retired id: current ids}. ``mrconso``: lines of MRCONSO.RRF."""
    concepts = {r.get("concept") for r in records.values()} - {None, ""}
    labels = {label(r) for r in records.values()} - {""}
    by_concept, by_label = defaultdict(set), defaultdict(set)
    for line in mrconso:
        x = line.split("|")
        if x[11] != "MSH":
            continue
        if x[9] in concepts:
            by_concept[x[9]].add(x[10])
        if x[12] in ("MH", "NM") and x[14].lower() in labels:
            by_label[x[14].lower()].add(x[10])
    out = {}
    for old, record in records.items():
        new = {i for i in by_concept.get(record.get("concept"), ()) if i != old and i in known}
        if not new:
            named = {i for i in by_label.get(label(record), ()) if i != old and i in known}
            new = named if len(named) == 1 else set()
        if new:
            out[old] = sorted(new)
    return out


def build() -> None:
    records = json.loads(RECORDS.read_text())
    with open(paths.UMLS_META / "MRCONSO.RRF", encoding="utf-8") as f:
        table = current_ids(records, indexed_ids(), f)
    paths.MESH_ID_MAP.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(f"{len(table)} of {len(records)} retired ids have a current one")


if __name__ == "__main__":
    {"fetch": fetch, "map": build}[sys.argv[1]]()
