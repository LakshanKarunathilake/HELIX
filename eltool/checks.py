"""The end-of-document check record: what an annotator did on the check screen.

One row per document in ``checks/<user_id>.csv`` (see ``session.checks_path``),
apart from the annotation layer. List columns hold row indices joined by ``|``;
times are ISO 8601 UTC strings, empty when not set.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CHECK_COLS = ["doc_id", "opened_at", "finished_at", "flagged", "opened", "looks_right", "changed"]
LIST_COLS = ("flagged", "opened", "looks_right", "changed")
EVENTS = ("open", "finish", "looks_right", "opened", "changed")


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=CHECK_COLS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in CHECK_COLS:
        if c not in df.columns:
            df[c] = ""
    return df[CHECK_COLS]


def _ints(cell: str) -> list[int]:
    return [int(p) for p in str(cell).split("|") if p.strip().lstrip("-").isdigit()]


def _record(row: pd.Series) -> dict:
    rec = {c: str(row[c]) for c in CHECK_COLS}
    for c in LIST_COLS:
        rec[c] = _ints(rec[c])
    return rec


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_check(path: Path, doc_id: str) -> dict | None:
    df = _read(path)
    hit = df[df["doc_id"] == str(doc_id)]
    return None if hit.empty else _record(hit.iloc[0])


def _write(path: Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def apply_event(path: Path, doc_id: str, event: str, row: int | None = None,
                flagged: list[int] | None = None) -> dict:
    """Apply one event to the document's record (created on first use), write
    the file atomically and return the record."""
    if event not in EVENTS:
        raise ValueError(f"unknown check event: {event!r}")
    df = _read(path)
    doc_id = str(doc_id)
    hit = df.index[df["doc_id"] == doc_id]
    if len(hit) == 0:
        df.loc[len(df)] = {**{c: "" for c in CHECK_COLS}, "doc_id": doc_id}
        pos = df.index[-1]
    else:
        pos = hit[0]
    if event == "open":
        if not df.at[pos, "opened_at"]:
            df.at[pos, "opened_at"] = _now()
        if flagged is not None:
            df.at[pos, "flagged"] = "|".join(str(int(i)) for i in flagged)
    elif event == "finish":
        df.at[pos, "finished_at"] = _now()
    else:
        if row is None:
            raise ValueError(f"event {event!r} needs a row")
        have = _ints(df.at[pos, event])
        if int(row) not in have:
            have.append(int(row))
        df.at[pos, event] = "|".join(str(i) for i in have)
    _write(path, df)
    return _record(df.loc[pos])
