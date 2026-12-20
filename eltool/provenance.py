"""Derive per-decision provenance from the raw signals the annotation UI reports.

Kept separate from the API layer so the study's method taxonomy is testable and
defined in exactly one place.
"""

from __future__ import annotations

NIL = "NIL"

# Written by a program. A row with one of these has no human decision yet: the first
# human save still counts as the first decision and replaces the label.
SCRIPT_METHODS = frozenset({"auto_match", "auto_annotate"})

# How a save was made, as the UI reports it. Old clients report nothing ("").
TRIGGERS = ("next", "prev", "countdown", "document_view", "document_check")


def classify_method(
    selected: str,
    top1_id: str,
    user_interacted: bool,
    manual_entry: bool = False,
    reference_id: str | None = None,
    *,
    trigger: str = "",
    auto_match_id: str = "",
    decided: bool = False,
) -> str:
    """How one human save was arrived at:

    ``nil``            no concept fits
    ``manual_entry``   an id typed by hand
    ``auto_accept``    the countdown ran out, nobody did anything
    ``user_accept``    the save button or key was pressed on the suggestion, nothing was changed
    ``graph_accept``   kept the concept Auto-match had put in place of the search's first
    ``user_confirm``   chose the reference (see below) themselves
    ``user_override``  chose another concept

    ``selected`` is the committed annotation (possibly pipe-joined multi-match),
    ``top1_id`` the candidate retrieval ranked first, ``reference_id`` the pick the screen
    pre-selected (it replaces ``top1_id`` as the confirm reference), ``auto_match_id`` what
    Auto-match stored on the row before this save. ``user_interacted`` means the selection
    was touched: untouched, whatever was saved is what the screen suggested (the search's
    first, the prepared suggestion, the LLM's or a script's pick), unless a person had
    already ``decided`` the row. Without a ``trigger`` (an old client) an untouched save
    cannot be told from the countdown and stays ``auto_accept``.
    """
    if selected == NIL:
        return NIL.lower()
    if manual_entry:
        return "manual_entry"
    if trigger == "countdown" or (not trigger and not user_interacted):
        return "auto_accept"
    if auto_match_id and selected == auto_match_id and selected != top1_id:
        return "graph_accept"
    if not user_interacted and not decided:
        return "user_accept"
    return "user_confirm" if selected == (reference_id or top1_id) else "user_override"
