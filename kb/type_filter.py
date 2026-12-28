"""Restrict a dense search to the names whose concept fits a mention's type.

The types come from the index metadata (``semantic_types``: "T047:Disease or
Syndrome||T191:..."), so no index is rebuilt. A UMLS type allows itself and every
type below it in the semantic network; a semantic group ("DISO") allows its types;
"Disease" and "Chemical" (the BC5CDR labels) mean DISO and CHEM. A name without a
known type is always allowed. An unknown mention type means no filter.
"""
from __future__ import annotations

import threading
from pathlib import Path

import faiss
import numpy as np

_TABLE = Path(__file__).resolve().parent / "semantic_types.tsv"
_GROUP_LABELS = {"disease": "DISO", "chemical": "CHEM"}


def load_semantic_types(path: Path = _TABLE) -> dict[str, tuple[str, str, str]]:
    """Type id -> (tree number, semantic group, name)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            tui, tree, group, name = line.split("\t")
            out[tui] = (tree, group, name)
    return out


def _tuis(cell: str) -> frozenset[str]:
    return frozenset(p.split(":", 1)[0].strip() for p in cell.split("||") if p.strip())


class TypeFilter:
    """Which index rows a mention type allows, as FAISS selectors (built on first use)."""

    def __init__(self, entries, table: dict | None = None):
        self.table = table or load_semantic_types()
        self._by_name = {name.lower(): tui for tui, (_, _, name) in self.table.items()}
        self._groups = {g for _, g, _ in self.table.values()}
        codes: dict[str, int] = {}
        self._codes = np.fromiter(
            (codes.setdefault(str(e.get("semantic_types") or ""), len(codes)) for e in entries),
            dtype=np.int32)
        # types of each distinct cell; ids the table does not know count as "no type"
        self._cells = [_tuis(c) & self.table.keys() for c in codes]
        self._selectors: dict[str, tuple] = {}
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """False when the index stores no types, so nothing can be filtered."""
        return any(self._cells)

    def canonical(self, entity_type: str | None) -> str | None:
        """A type id ("T047") or group ("DISO") for a given label, or None if unknown."""
        t = (entity_type or "").strip()
        if not t or not self.available:
            return None
        if t.upper() in self.table or t.upper() in self._groups:
            return t.upper()
        return self._by_name.get(t.lower()) or _GROUP_LABELS.get(t.lower())

    def allowed(self, key: str) -> set[str]:
        if key in self._groups:
            return {t for t, (_, g, _) in self.table.items() if g == key}
        root = self.table[key][0]
        return {t for t, (tree, _, _) in self.table.items()
                if tree == root or tree.startswith(root + ".")}

    def mask(self, key: str) -> np.ndarray:
        allowed = self.allowed(key)
        cells = np.array([not c or bool(c & allowed) for c in self._cells], dtype=bool)
        return cells[self._codes]

    def selector(self, key: str):
        with self._lock:
            if key not in self._selectors:
                bits = np.packbits(self.mask(key), bitorder="little")
                # FAISS keeps a pointer into ``bits``: hold both
                self._selectors[key] = (
                    faiss.IDSelectorBitmap(len(self._codes), faiss.swig_ptr(bits)), bits)
            return self._selectors[key][0]
