from __future__ import annotations

import csv
import json
import os
import re
import shutil
import uuid
from pathlib import Path

import pandas as pd

from .provenance import SCRIPT_METHODS

# The longest value HELIX saves into one cell on a user's or a service's behalf.
MAX_CELL_CHARS = 4096
# Input files may carry long texts, and older layers longer saved values: reading
# them back for an export must not fail at the csv module's 131,072 default.
csv.field_size_limit(100_000_000)

ANNOTATOR_COL = "annotator"
LLM_COL = "llm_used"   # records which LLM (provider/model) produced an accepted annotation

# Per-decision provenance for the pilot study. Opt-in per session: sessions
# annotated before the study keep their original column layout untouched.
PROVENANCE_COLS = ["_method", "_elapsed_ms", "_selected_rank", "_top1_id", "_condition",
                   "_revisions", "_debug_gold_shown"]

# Study sessions only (docs/study-data-columns.md); review-mode sessions log the ones above.
STUDY_COLS = ["_trigger",          # what saved it: next, prev, countdown, document_view, document_check
              "_first_id",         # the concept of the first human decision
              "_first_saved_at",   # when that was (UTC)
              "_candidates",       # the list on screen, in order: [[id, score], ...]
              "_search_ms",        # wait until that list arrived, part of _elapsed_ms
              "_search_failed",    # 1: the search gave an error
              "_away_ms",          # page hidden or not in focus, part of _elapsed_ms
              "_docview_ms",       # document view open on this row, part of _elapsed_ms
              "_auto_match_id",    # what Auto-match stored before any human decision
              "_last_method"]      # label of the latest change, human or Auto-match

# Written once, on a row's first HUMAN save, and immutable thereafter: Prev/Next
# navigation re-saves a row, and the first encounter is the decision we measure.
# `_auto_match_id` is written by Auto-match only, `_last_method` by every save.
# Annotation flow v2: which prepared suggestion a row had and what the live
# model said about it. Frozen with the rest of the provenance.
SUGGESTION_PROVENANCE_COLS = ["_suggested_id", "_suggestion_source", "_ai_status", "_ai_pick"]
# Annotation flow v2: on a same-word fill, the 0-based row index (as text) of the head
# mention whose pick was copied; empty when the row was not filled or a person decided it.
FILLED_FROM_COL = "_filled_from"
FROZEN_PROVENANCE_COLS = ["_method", "_elapsed_ms", "_selected_rank", "_top1_id",
                          "_condition", "_debug_gold_shown", "_llm_id", "_llm_confidence"
                          ] + SUGGESTION_PROVENANCE_COLS
REVISION_COL = "_revisions"
METHOD_COL = "_method"
AUTO_MATCH_COL = "_auto_match_id"
LAST_METHOD_COL = "_last_method"

# Per-decision feedback (Annotation Guide Sec. 8). Opt-in per session via
# `collect_feedback`. `_panels` is the passive log, frozen on first save like
# provenance; `_hint`/`_confidence` are written by the post-save prompt.
PANELS_COL = "_panels"
HINT_COL = "_hint"
CONFIDENCE_COL = "_confidence"
FEEDBACK_COLS = [PANELS_COL, HINT_COL, CONFIDENCE_COL]

# What the LLM showed the annotator (C4: study sessions with enable_llm_rerank).
# Passed in the provenance dict, so frozen on first save like the rest of it.
LLM_PROVENANCE_COLS = ["_llm_id", "_llm_confidence"]

# Extra columns written only by the AI annotator runner (eval/run_ai_annotator.py).
AI_COLS = ["_llm_confidence", "_rationale", "_llm_error"]

# Mode C (eltool/review.py): where each row was routed, and what the AI said.
# `_llm_level` is the confidence level (sure/fairly_sure/unsure); the numeric
# confidence lives in `_llm_confidence`.
ROUTE_COL = "_route"
REVIEW_COLS = [ROUTE_COL, "_llm_id", "_llm_level", "_llm_confidence", "_llm_label",
               "_rationale", "_llm_error", "_top1_id"]


_CONTROL_START = ("\t", "\r", "\n")
# ASCII and full-width forms; Japanese-locale spreadsheets accept the latter.
_FORMULA_START = ("=", "+", "-", "@", "＝", "＋", "－", "＠")
# A signed plain number ("-1", the BC5CDR NIL id) is data, not a formula.
_PLAIN_NUMBER = re.compile(r"[+-]?\d+(\.\d+)?")


def spreadsheet_safe_cell(value):
    """A CSV cell a spreadsheet will not run as a formula: strings that start
    like one, also after leading spaces or line breaks, get a leading ' (they can
    come from users). Numbers, including signed numeric strings such as "-1", are
    kept."""
    if value is None:
        return ""
    if not isinstance(value, str):
        return value
    text = value.lstrip()
    if value.startswith(_CONTROL_START) or (
            text.startswith(_FORMULA_START) and not _PLAIN_NUMBER.fullmatch(text)):
        return "'" + value
    return value


def detect_delimiter(path: Path) -> str:
    sample = Path(path).read_text(errors="replace")[:4096]
    if not sample.strip():
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        ext = Path(path).suffix.lower()
        return "\t" if ext == ".tsv" else ","


def load_input(path: Path, delimiter: str | None = None) -> tuple[pd.DataFrame, str]:
    delim = delimiter or detect_delimiter(path)
    df = pd.read_csv(path, sep=delim, dtype=str, keep_default_na=False)
    return df, delim


def output_columns(
    input_cols: list[str],
    kb_names: list[str],
    provenance: bool = False,
    feedback: bool = False,
    llm: bool = False,
    same_word: bool = False,
    suggestion: bool = False,
    study: bool = False,
) -> list[str]:
    cols = list(input_cols)
    if ANNOTATOR_COL not in cols:
        cols.append(ANNOTATOR_COL)
    if LLM_COL not in cols:
        cols.append(LLM_COL)
    for kb in kb_names:
        if kb not in cols:
            cols.append(kb)
    extra = ((PROVENANCE_COLS if provenance else []) + (FEEDBACK_COLS if feedback else [])
             + (LLM_PROVENANCE_COLS if llm else [])
             + ([FILLED_FROM_COL] if same_word else [])
             + (SUGGESTION_PROVENANCE_COLS if suggestion else [])
             + (STUDY_COLS if study else []))
    for c in extra:
        if c not in cols:
            cols.append(c)
    return cols


def load_output(
    out_path: Path,
    input_df: pd.DataFrame,
    kb_names: list[str],
    provenance: bool = False,
    feedback: bool = False,
    llm: bool = False,
    same_word: bool = False,
    suggestion: bool = False,
    study: bool = False,
) -> pd.DataFrame:
    """The output dataframe as it would be saved, reconciled against the current
    input columns + KB names. Reads only: nothing is created or rewritten."""
    cols = output_columns(list(input_df.columns), kb_names,
                          provenance=provenance, feedback=feedback, llm=llm,
                          same_word=same_word, suggestion=suggestion, study=study)

    if Path(out_path).exists():
        existing = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        for c in cols:
            if c not in existing.columns:
                existing[c] = ""
        # Preserve any extra columns at the end, but reorder known ones first.
        ordered = cols + [c for c in existing.columns if c not in cols]
        existing = existing[ordered]
        if len(existing) < len(input_df):
            extra = input_df.iloc[len(existing):].copy()
            for c in cols:
                if c not in extra.columns:
                    extra[c] = ""
            extra = extra[ordered]
            existing = pd.concat([existing, extra], ignore_index=True)
        return existing

    df = input_df.copy()
    df[ANNOTATOR_COL] = ""
    df[LLM_COL] = ""
    for kb in kb_names:
        df[kb] = ""
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols]


def init_output(
    out_path: Path,
    input_df: pd.DataFrame,
    kb_names: list[str],
    annotator: str,
    provenance: bool = False,
    feedback: bool = False,
    llm: bool = False,
    same_word: bool = False,
    suggestion: bool = False,
    study: bool = False,
) -> pd.DataFrame:
    """``load_output``, then save it (creating the file if needed). This writes:
    a caller serving requests must hold the write lock. Use ``load_output`` to read."""
    df = load_output(out_path, input_df, kb_names,
                     provenance=provenance, feedback=feedback, llm=llm,
                     same_word=same_word, suggestion=suggestion, study=study)
    save_output(out_path, df)
    return df


def save_output(out_path: Path, df: pd.DataFrame) -> None:
    """Write ``df`` atomically: a temporary file beside the target, then
    ``os.replace``, so a reader or a crash never meets a half-written CSV. A new
    file gets the usual umask permissions; an existing one keeps its own."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # a leading dot and no .csv suffix, so no snapshot listing picks it up
    tmp = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        os.close(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        df.to_csv(tmp, index=False)
        if out_path.exists():
            os.chmod(tmp, out_path.stat().st_mode & 0o7777)
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def copy_csv(src: Path, dst: Path) -> None:
    """Copy a CSV atomically. A caller serving requests must hold the write lock."""
    dst = Path(dst)
    tmp = dst.parent / f".{dst.name}.{uuid.uuid4().hex}.tmp"
    try:
        shutil.copy(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def write_row(
    out_path: Path,
    df: pd.DataFrame,
    row_idx: int,
    annotator: str,
    kb_values: dict[str, str],
    llm_used: str | None = None,
    provenance: dict[str, str] | None = None,
    panels: str | None = None,
) -> pd.DataFrame:
    if panels is not None and PANELS_COL in df.columns:
        if not str(df.at[row_idx, PANELS_COL] or "").strip():   # first save only
            df.at[row_idx, PANELS_COL] = panels
    df.at[row_idx, ANNOTATOR_COL] = annotator
    if llm_used is not None:            # "" clears it (human override); None leaves it untouched
        df.at[row_idx, LLM_COL] = llm_used
    for kb, val in kb_values.items():
        df.at[row_idx, kb] = val
    revision = next_revision(df, row_idx, provenance)
    if revision == 0:                   # first human save: provenance is frozen here
        for col, val in provenance.items():
            if col in df.columns:   # ignore unknown keys
                df.at[row_idx, col] = val
    elif provenance and LAST_METHOD_COL in provenance and LAST_METHOD_COL in df.columns:
        df.at[row_idx, LAST_METHOD_COL] = provenance[LAST_METHOD_COL]
    if revision is not None:
        df.at[row_idx, REVISION_COL] = str(revision)
    save_output(out_path, df)
    return df


def next_revision(df: pd.DataFrame, row_idx: int,
                  provenance: dict[str, str] | None) -> int | None:
    """The ``_revisions`` value ``write_row`` stamps for this save: 0 on the
    first human save, then one more each time; None when revisions are not tracked."""
    if not provenance or REVISION_COL not in df.columns:
        return None
    if not human_decided(df, row_idx):
        return 0
    return int(str(df.at[row_idx, REVISION_COL] or "0").strip() or "0") + 1


def human_decided(df: pd.DataFrame, row_idx: int) -> bool:
    """True once a person has saved the row (a script's pick is not a decision)."""
    method = str(df.at[row_idx, METHOD_COL] or "").strip() if METHOD_COL in df.columns else ""
    return bool(method) and method not in SCRIPT_METHODS


def format_candidates(candidates: list[tuple[str, float | None]] | None) -> str:
    """The list that was on screen, as JSON. "" when it was not reported, "[]" when
    the search returned nothing. What does not fit into one cell is cut from the end
    ("" if not even the first candidate fits)."""
    if candidates is None:
        return ""
    items, size = [], 2                                   # the brackets
    for cid, score in candidates:
        item = json.dumps([cid, None if score is None else round(float(score), 6)])
        size += len(item) + 2                             # ", "
        if size > MAX_CELL_CHARS:
            break
        items.append(item)
    if candidates and not items:
        return ""                                         # not "[]": something was found
    return f"[{', '.join(items)}]"


def stamp_script(df: pd.DataFrame, row_idx: int, *, method: str, value: str, condition: str,
                 candidates: list[tuple[str, float | None]] | None = None,
                 debug_gold: bool = False) -> None:
    """Study sessions: record on ``df`` that a program (``SCRIPT_METHODS``), not the
    annotator, put ``value`` on the row. A human decision already there keeps its
    record and only notes the later change. An empty ``value`` (undo) clears the row's
    record, so it reads as never decided."""
    if human_decided(df, row_idx):
        df.at[row_idx, LAST_METHOD_COL] = method
        return
    for col in PROVENANCE_COLS + STUDY_COLS:
        df.at[row_idx, col] = ""
    if not value:
        return
    ids = [cid for cid, _ in candidates or []]
    df.at[row_idx, METHOD_COL] = method
    df.at[row_idx, "_condition"] = condition
    df.at[row_idx, "_debug_gold_shown"] = "1" if debug_gold else "0"
    df.at[row_idx, "_candidates"] = format_candidates(candidates)
    df.at[row_idx, "_top1_id"] = ids[0] if ids else ""
    df.at[row_idx, "_selected_rank"] = str(ids.index(value) + 1) if value in ids else ""
    if method == "auto_match":
        df.at[row_idx, AUTO_MATCH_COL] = value


def write_feedback(
    out_path: Path,
    df: pd.DataFrame,
    row_idx: int,
    hint: str,
    confidence: str,
) -> pd.DataFrame:
    """Record (or correct) the hint and confidence for an already-saved row."""
    df.at[row_idx, HINT_COL] = hint
    df.at[row_idx, CONFIDENCE_COL] = confidence
    save_output(out_path, df)
    return df


def find_resume_index(df: pd.DataFrame, kb_names: list[str]) -> int:
    """Return index of the first row that does not have all KB columns filled."""
    if not kb_names:
        return 0
    mask = pd.Series(True, index=df.index)
    for kb in kb_names:
        mask &= df[kb].astype(str).str.len() > 0
    unfilled = (~mask).to_numpy().nonzero()[0]
    if len(unfilled) == 0:
        return len(df)
    return int(unfilled[0])
