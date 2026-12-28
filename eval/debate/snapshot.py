"""Freeze what the agents may see, from the paper's cached pools and the UMLS files.

Candidates, relations and populations come from eval/run_hint_analysis.prepare --
the code behind the paper's "abbrev" pipeline -- and the build stops unless the
baseline recomputed on the whole split equals the paper's figure.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .data import context_window, doc_relations, sample_docs, write_jsonl

TRACKS = ("medmentions", "bc5cdr-chem", "bc5cdr-dis")
MIN_MENTIONS = {"dev": 200, "test": 2000}
MAX_ALIASES = 8
MAX_DEFINITION = 400
DEFINITION_SOURCES = ("MSH", "NCI", "SNOMEDCT_US")
MESH_PREFERRED = ("MH", "NM", "PEP")


def _words(s: str) -> str:
    return " ".join(s.lower().split())


def concept_texts(mrconso: Path, umls: set[str], mesh: set[str]) -> dict[str, tuple]:
    """{id: (preferred name, up to 8 other names)} for CUIs and MeSH/OMIM codes."""
    best: dict[str, tuple[int, str]] = {}
    names: dict[str, dict[str, str]] = {}

    def add(key: str, rank: int, text: str) -> None:
        if key not in best or rank < best[key][0]:
            best[key] = (rank, text)
        seen = names.setdefault(key, {})
        if len(seen) <= MAX_ALIASES + 1:
            seen.setdefault(_words(text), text)

    with open(mrconso, encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            if c[1] != "ENG" or c[16] != "N":
                continue
            if c[0] in umls:
                rank = (0 if c[2] == "P" else 4) + (0 if c[4] == "PF" else 2) \
                    + (0 if c[6] == "Y" else 1)
                add(c[0], rank, c[14])
            if c[11] in ("MSH", "OMIM") and c[13] in mesh:
                rank = MESH_PREFERRED.index(c[12]) if c[12] in MESH_PREFERRED else 9
                add(c[13], rank, c[14])
    return {key: (label, [t for w, t in names[key].items() if w != _words(label)][:MAX_ALIASES])
            for key, (_, label) in best.items()}


def _unnamed(lookup: dict, ids: set[str]) -> set[str]:
    return {i for i in ids if not any(p in lookup for p in (i, *_parts(i)))}


def fill_names(lookup: dict, ids: set[str], older_mrconso: Path) -> int:
    """Name the ids the current release no longer has from an older one (the dataset
    dictionaries hold retired concepts). Returns how many ids it named."""
    missing = _unnamed(lookup, ids)
    umls = {i for i in missing if i.startswith("C") and i[1:].isdigit() and len(i) == 8}
    old = concept_texts(older_mrconso, umls, {p for i in missing - umls for p in _parts(i)})
    lookup.update({k: v for k, v in old.items() if k not in lookup})
    return len(missing) - len(_unnamed(lookup, ids))


def definitions(mrdef: Path, cuis: set[str]) -> dict[str, str]:
    """{cui: one English definition}, MeSH first, then NCI, SNOMED, any other."""
    best: dict[str, tuple[int, str]] = {}
    with open(mrdef, encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            cui, source, text, suppress = c[0], c[4], c[5], c[6]
            # translated sources carry a language suffix, e.g. MSHFRE, MDRSPA
            if cui not in cuis or suppress == "Y" or (source.startswith(("MSH", "MDR"))
                                                      and source not in ("MSH", "MDR")):
                continue
            rank = DEFINITION_SOURCES.index(source) if source in DEFINITION_SOURCES else 9
            if cui not in best or rank < best[cui][0]:
                best[cui] = (rank, text[:MAX_DEFINITION])
    return {cui: text for cui, (_, text) in best.items()}


def semantic_types(mrsty: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """({tui: name}, {cui: {tui}})."""
    names: dict[str, str] = {}
    by_cui: dict[str, set[str]] = {}
    with open(mrsty, encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            names[c[1]] = c[3]
            by_cui.setdefault(c[0], set()).add(c[1])
    return names, by_cui


def _parts(cid: str) -> list[str]:
    return [p for p in cid.split("|") if p]


def track_records(track: str, prep: dict, texts: dict, docs: list[str], lookup: dict,
                  defs: dict, type_names: dict, cui_types: dict):
    """(mention records, document records, gold records) for the chosen documents."""
    cuis, rel = prep["kb"]["cuis"], prep["kb"]["rel"]
    cache: dict[str, dict] = {}

    def concept(cid: str) -> dict:
        if cid not in cache:
            found = [lookup[p] for p in (cid, *_parts(cid)) if p in lookup]
            mine = sorted(cuis.get(cid, ()))
            tuis = sorted({t for c in mine for t in cui_types.get(c, ())})
            cache[cid] = {
                "id": cid, "label": found[0][0] if found else cid,
                "aliases": found[0][1] if found else [],
                "types": ", ".join(type_names.get(t, t) for t in tuis),
                "type_names": [type_names.get(t, t) for t in tuis],
                "definition": next((defs[c] for c in mine if c in defs), "")}
        return cache[cid]

    mentions, documents, gold = [], [], []
    seen: dict[str, int] = {}
    for doc in docs:
        ids: list[str] = []
        indices = sorted(prep["by_doc"][doc],
                         key=lambda i: int(prep["ms"][i]["row"]["entity_span"].split("-")[0]))
        for i in indices:
            m = prep["ms"][i]
            row = m["row"]
            cands = [{**concept(cid), "score": float(score)} for cid, score in m["abbrev"]]
            ids += [c["id"] for c in cands]
            mid = f"{track}:{doc}:{row['entity_span']}"
            # a few spans are annotated twice; the paper counts both, so both are kept
            seen[mid] = seen.get(mid, 0) + 1
            if seen[mid] > 1:
                mid = f"{mid}#{seen[mid]}"
            mentions.append({
                "id": mid, "track": track, "doc": doc, "text": row["entity_text"],
                "expanded": m["expanded"],
                "type": type_names.get(row["entity_type"], row["entity_type"]),
                "context": context_window(texts[doc], row["entity_span"]), "cands": cands})
            gold.append({"id": mid, "gold": sorted(m["gold"])})
        documents.append({"doc": doc, "relations": doc_relations(ids, cuis, rel)})
    return mentions, documents, gold


def write_snapshot(folder: Path, mentions, docs, gold, manifest: dict) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "mentions.jsonl", mentions)
    write_jsonl(folder / "docs.jsonl", docs)
    write_jsonl(folder / "gold.jsonl", gold)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def check_baseline(name: str, got: float, paper: float) -> None:
    if abs(got - paper) > 0.011:
        raise SystemExit(f"{name}: recomputed baseline Acc@1 {got:.2f} differs from the paper's "
                         f"{paper:.2f}; the pools or code changed")


def hints_path(track: str, index: str, split: str) -> Path:
    """The paper's saved result for this track and dictionary, relative to the repository."""
    tag = index.format(split=split) if "{split}" in index else index
    return Path(f"eval/out/typescope/{track}.{tag}.{split}.hints.json")


def default_out(data_root: Path, index: str) -> Path:
    """Dataset dictionaries get their own folder: the track folders have the same names."""
    return data_root / "eval/out/debate" / ("snapshots" if index == "full" else "snapshots-dataset")


def study_documents(data_root: Path) -> set[str]:
    """Documents used by the human study and debug sessions."""
    found: set[str] = set()
    for pattern in ("study2-*/input_*.csv", "debug-gold/input_*.csv"):
        for path in (data_root / "sessions").glob(pattern):
            with open(path, encoding="utf-8") as f:
                found |= {r["document_id"] for r in csv.DictReader(f)}
    return found


def build(data_root: Path, out: Path, split: str, tracks, umls_meta: Path, semgroups: Path,
          pubtator: Path, seed: int, min_mentions: int | None = None, report=print,
          full: bool = False, index: str = "full",
          older_mrconso: Path | None = None) -> None:
    """Write <out>/<track>.<split>/ for each track. ``full``: the whole split, including
    the study documents. ``index``: "full", or a dataset dictionary tag of the paper's pools."""
    from eval.run_hint_analysis import hit, load_doc_texts, prepare

    data_root, out = Path(data_root).resolve(), Path(out).resolve()
    umls_meta, semgroups = Path(umls_meta).resolve(), Path(semgroups).resolve()
    pubtator = Path(pubtator).resolve()
    older_mrconso = Path(older_mrconso).resolve() if older_mrconso else None
    wanted = None if full else min_mentions or MIN_MENTIONS[split]
    excluded = set() if full else study_documents(data_root)
    before = os.getcwd()
    os.chdir(data_root)                 # the paper pipeline reads paths relative to the repo
    try:
        prepared = {}
        for track in tracks:
            args = SimpleNamespace(dataset=track, split=split, k=10, index=index,
                                   bc5cdr_pubtator=str(pubtator), umls_meta=str(umls_meta),
                                   semgroups=str(semgroups))
            report(f"[{track}] preparing the {split} split")
            prep = prepare(args)
            ms = prep["ms"]
            acc = 100 * sum(hit(m["top_abbrev"], m["gold"]) for m in ms) / len(ms)
            hints = hints_path(track, index, split)
            if hints.exists():
                paper = json.loads(hints.read_text())["rules"]["abbrev"]["acc1"]
                check_baseline(track, round(acc, 2), paper)
            elif split == "test":
                raise SystemExit(f"{hints} is missing: cannot check the test baseline")
            skip = excluded if track == "medmentions" else set()
            docs = sample_docs({d: len(i) for d, i in prep["by_doc"].items()}, wanted, seed, skip)
            prepared[track] = (prep, load_doc_texts(track, pubtator), docs, acc)
    finally:
        os.chdir(before)

    ids = {c for prep, _, docs, _ in prepared.values() for d in docs
           for i in prep["by_doc"][d] for c, _ in prep["ms"][i]["abbrev"]}
    cuis = {c for prep, _, _, _ in prepared.values() for i in ids
            for c in prep["kb"]["cuis"].get(i, ())}
    umls_ids = {i for i in ids if i.startswith("C") and i[1:].isdigit() and len(i) == 8}
    report(f"reading names and definitions for {len(ids)} concepts")
    lookup = concept_texts(umls_meta / "MRCONSO.RRF", umls_ids,
                           {p for i in ids - umls_ids for p in _parts(i)})
    if older_mrconso:
        report(f"named {fill_names(lookup, ids, older_mrconso)} retired concepts from {older_mrconso.parent}")
    defs = definitions(umls_meta / "MRDEF.RRF", cuis)
    type_names, cui_types = semantic_types(umls_meta / "MRSTY.RRF")

    for track, (prep, texts, docs, acc) in prepared.items():
        mentions, documents, gold = track_records(track, prep, texts, docs, lookup, defs,
                                                  type_names, cui_types)
        unnamed = sum(1 for m in mentions for c in m["cands"] if c["label"] == c["id"])
        write_snapshot(out / f"{track}.{split}", mentions, documents, gold, {
            "track": track, "split": split, "seed": seed, "min_mentions": wanted,
            "documents": len(docs), "mentions": len(mentions),
            "split_baseline_acc1": round(acc, 2), "split_mentions": len(prep["ms"]),
            "excluded_documents": sorted(excluded) if track == "medmentions" else [],
            "candidates_without_name": unnamed,
            **({} if index == "full" else {"index": index}),
            **({"older_names": older_mrconso.parts[-3]} if older_mrconso else {})})
        report(f"[{track}] {len(docs)} documents, {len(mentions)} mentions, "
               f"{unnamed} candidates without a name -> {out / f'{track}.{split}'}")
