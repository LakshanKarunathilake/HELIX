"""Prepared suggestions: the best ranker's pick per mention, computed in advance.

The file lives in the session folder (``suggestions_file`` in the session
config). Only the columns listed here are read; any other column (a gold column
included) is ignored and never returned.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eltool.session import suggestions_path

logger = logging.getLogger(__name__)

REQUIRED = ["row_idx", "mention_uid", "suggested_id"]
OPTIONAL = ["suggested_name", "suggested_type", "confidence", "margin",
            "llm_request", "source"]


class SuggestionsError(ValueError):
    """The prepared file does not fit the session's input."""


@dataclass(frozen=True)
class Suggestion:
    row_idx: int
    suggested_id: str
    suggested_name: str
    suggested_type: str
    confidence: float | None
    margin: float | None
    llm_request: dict | None
    source: str


def _float(v: str, what: str, row: int) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        f = float(v)
    except ValueError:
        raise SuggestionsError(f"row {row}: {what} is not a number") from None
    return f if math.isfinite(f) else None


def _llm_request(v: str, row: int) -> dict | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        d = json.loads(v)
    except ValueError:
        raise SuggestionsError(f"row {row}: llm_request is not JSON") from None
    ok = (isinstance(d, dict) and isinstance(d.get("system"), str)
          and isinstance(d.get("user"), str) and isinstance(d.get("schema"), dict)
          and isinstance(d.get("ids"), list) and d["ids"]
          and all(isinstance(i, str) for i in d["ids"]))
    if not ok:
        raise SuggestionsError(f"row {row}: llm_request needs system, user, ids and schema")
    return d


_CACHE: dict[tuple, dict[int, Suggestion]] = {}


def load_suggestions(path: Path, input_df: pd.DataFrame) -> dict[int, Suggestion]:
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, len(input_df))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False,
                         usecols=lambda c: c in REQUIRED + OPTIONAL)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise SuggestionsError(f"unreadable file: {e}") from None
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SuggestionsError(f"missing columns: {', '.join(missing)}")
    n = len(input_df)
    uids = (input_df["mention_uid"].astype(str).tolist()
            if "mention_uid" in input_df.columns else None)
    out: dict[int, Suggestion] = {}

    def col(r, c):
        return r[c] if c in df.columns else ""

    for _, r in df.iterrows():
        try:
            i = int(str(r["row_idx"]).strip())
        except ValueError:
            raise SuggestionsError(f"row_idx {r['row_idx']!r} is not an integer") from None
        if not 0 <= i < n:
            raise SuggestionsError(f"row_idx {i} is outside the input ({n} rows)")
        if i in out:
            raise SuggestionsError(f"row_idx {i} repeats")
        if uids is not None and uids[i] != str(r["mention_uid"]):
            raise SuggestionsError(f"row {i}: mention_uid does not match the input")
        out[i] = Suggestion(
            row_idx=i,
            suggested_id=str(r["suggested_id"]).strip(),
            suggested_name=str(col(r, "suggested_name")),
            suggested_type=str(col(r, "suggested_type")),
            confidence=_float(col(r, "confidence"), "confidence", i),
            margin=_float(col(r, "margin"), "margin", i),
            llm_request=_llm_request(col(r, "llm_request"), i),
            source=str(col(r, "source")),
        )
    if len(_CACHE) >= 32:
        _CACHE.clear()
    _CACHE[key] = out
    return out


_WARNED: set[tuple] = set()


def session_suggestions(name: str, cfg, input_df: pd.DataFrame) -> dict[int, Suggestion]:
    path = suggestions_path(name, cfg)
    if path is None:
        return {}
    try:
        return load_suggestions(path, input_df)
    except (SuggestionsError, OSError) as e:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = None
        key = (str(path), mtime)
        if key not in _WARNED:
            _WARNED.add(key)
            logger.warning("Suggestions file %s ignored: %s", path, e)
        return {}


def unsure_cut(sugs: dict[int, Suggestion], quantile: float) -> float | None:
    vals = [s.confidence for s in sugs.values() if s.confidence is not None]
    if not vals:
        return None
    return float(np.quantile(vals, quantile))


def suggestion_payload(s: Suggestion | None, cut: float | None, cfg) -> dict | None:
    if (s is None or not s.suggested_id or not cfg.enable_auto_select
            or cfg.study_condition == "C1"):
        return None
    return {
        "id": s.suggested_id,
        "name": s.suggested_name,
        "type": s.suggested_type,
        "confidence": s.confidence,
        "source": s.source,
        "near_tie": (s.margin is not None and s.margin < cfg.near_tie_margin
                     and s.llm_request is not None),
        "unsure": (cut is not None and s.confidence is not None
                   and s.confidence <= cut),
        "ai": None,
    }
