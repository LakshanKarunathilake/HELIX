"""Same-word grouping: repeats of one mention text within a document.

Pure functions, no I/O.
"""

from __future__ import annotations

import pandas as pd

from .graph_client import _norm_label
from .store import FILLED_FROM_COL

norm_label = _norm_label


def _clean(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def heads(df: pd.DataFrame, doc_col: str, label_col: str) -> dict[int, int]:
    """Map every row index to its head's index (a head maps to itself).

    Groups are (stripped document id, normalised label); the head is the first
    row of the group in index order. Rows with an empty document id or an empty
    normalised label are their own head.
    """
    first: dict[tuple[str, str], int] = {}
    out: dict[int, int] = {}
    for idx, doc, label in zip(df.index, df[doc_col], df[label_col]):
        doc_id = _clean(doc)
        norm = norm_label(_clean(label))
        if not doc_id or not norm:
            out[idx] = idx
        else:
            out[idx] = first.setdefault((doc_id, norm), idx)
    return out


def repeats(head_map: dict[int, int], head: int) -> list[int]:
    """The other rows whose head is ``head``, in index order."""
    return [i for i, h in head_map.items() if h == head and i != head]


def fill_targets(out_df: pd.DataFrame, rows: list[int], kb: str) -> list[int]:
    """Rows a fill may write: empty ``kb`` value, or one that was itself filled."""
    has_filled = FILLED_FROM_COL in out_df.columns
    targets = []
    for r in rows:
        if not _clean(out_df.at[r, kb]) or (has_filled and _clean(out_df.at[r, FILLED_FROM_COL])):
            targets.append(r)
    return targets
