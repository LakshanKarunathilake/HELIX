"""Snapshot records and the pure rules that shape them. Standard library only.

A snapshot folder holds
  mentions.jsonl  {id, track, doc, text, expanded, type, context, cands: [
                  {id, label, aliases, types, definition, score}]}
  docs.jsonl      {doc, relations: [[id_a, id_b, [REL, ...]]]}
  gold.jsonl      {id, gold: [...]}   -- read only by the analysis
  manifest.json
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

CONTEXT_CHARS = 4000


def sample_docs(sizes: dict[str, int], min_mentions: int | None, seed: int,
                exclude: set[str]) -> list[str]:
    """Whole documents in a seeded order until they hold at least min_mentions
    (None: every document)."""
    order = sorted(d for d in sizes if d not in exclude)
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for doc in order:
        if min_mentions is not None and total >= min_mentions:
            break
        chosen.append(doc)
        total += sizes[doc]
    return chosen


def context_window(text: str, span: str, limit: int = CONTEXT_CHARS) -> str:
    """The text, or a window of ``limit`` characters centred on the "start-end" span."""
    if len(text) <= limit:
        return text
    try:
        start, end = (int(x) for x in span.split("-")[:2])
    except ValueError:
        return text[:limit]
    begin = max(0, min((start + end) // 2 - limit // 2, len(text) - limit))
    return text[begin:begin + limit]


def id_parts(cid: str) -> set[str]:
    """Composite dictionary ids ('601367|D002544') match through any part."""
    return {p for p in cid.split("|") if p}


def same_concept(a: str, b: str, cuis: dict) -> bool:
    return a == b or bool(id_parts(a) & id_parts(b)) \
        or bool(set(cuis.get(a, ())) & set(cuis.get(b, ())))


def doc_relations(ids: list[str], cuis: dict, rel: dict) -> list[list]:
    """[[a, b, sorted REL codes]] (a < b) among a document's candidate ids.

    ``rel`` is {cui: {cui: codes}}; both directions are merged. Ids that are one
    concept are never related to each other.
    """
    holders: dict[str, set[str]] = {}
    for cid in set(ids):
        for cui in cuis.get(cid, ()):
            holders.setdefault(cui, set()).add(cid)
    found: dict[tuple[str, str], set[str]] = {}
    for x, mine in holders.items():
        for y, codes in rel.get(x, {}).items():
            for a in mine:
                for b in holders.get(y, ()):
                    if codes and not same_concept(a, b, cuis):
                        found.setdefault((a, b) if a < b else (b, a), set()).update(codes)
    return [[a, b, sorted(codes)] for (a, b), codes in sorted(found.items())]


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def surfaces(mention: dict) -> set[str]:
    return {_norm(mention["text"]), _norm(mention.get("expanded") or mention["text"])}


def independent(a: dict, b: dict) -> bool:
    """A repeat of the same text (raw or expanded) would only echo a pick back."""
    return not surfaces(a) & surfaces(b)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records) -> None:
    tmp = Path(f"{path}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


class Snapshot:
    """The evidence of one track and set. Deliberately has no access to gold."""

    def __init__(self, mentions: list[dict], docs: list[dict], folder: Path | None = None):
        self.mentions = {m["id"]: m for m in mentions}
        self.order = [m["id"] for m in mentions]
        self.by_doc: dict[str, list[str]] = {}
        for m in mentions:
            self.by_doc.setdefault(m["doc"], []).append(m["id"])
        self.relations: dict[str, dict[tuple[str, str], list[str]]] = {
            d["doc"]: {(a, b): codes for a, b, codes in d["relations"]} for d in docs}
        self.folder = folder

    @classmethod
    def load(cls, folder: Path) -> "Snapshot":
        folder = Path(folder)
        return cls(read_jsonl(folder / "mentions.jsonl"), read_jsonl(folder / "docs.jsonl"), folder)

    def relation(self, doc: str, a: str, b: str) -> list[str]:
        return self.relations.get(doc, {}).get((a, b) if a < b else (b, a), [])

    def digest(self) -> str:
        """Changes when anything an agent may see changes."""
        body = json.dumps([[self.mentions[i] for i in self.order],
                           sorted((d, sorted((a, b, c) for (a, b), c in r.items()))
                                  for d, r in self.relations.items())],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
