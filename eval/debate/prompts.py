"""Everything the models are told. Nothing here may see gold.

Agents are identified to each other only as "Annotator A", "B", ... and the
judge is given one reason per distinct answer, so it cannot count votes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from eltool import feedback, llm_annotator

from eltool.llm_annotator import AI_HINT_CODES, LEVELS, NIL, PROTOCOL_SYSTEM_PROMPT

from .data import Snapshot

VIEWS = ("V1", "V2", "V3")
MAX_RELATION_LINES = 30
LEGEND = ("Relation codes: RO related, PAR/CHD parent or child, RB/RN broader or narrower, "
          "SY synonym, RQ related and possibly synonymous.")

ANSWER_SYSTEM = PROTOCOL_SYSTEM_PROMPT
GRAPH_SYSTEM = PROTOCOL_SYSTEM_PROMPT + (
    "\n\nYou have already answered this mention. You now see how its candidates are related "
    "in the knowledge graph to the concepts you chose for other mentions of the same "
    "document. Keep your answer or change it. A relation is evidence, not proof.")
DEBATE_SYSTEM = PROTOCOL_SYSTEM_PROMPT + (
    "\n\nOther annotators answered this mention differently. Weigh their reasons on their "
    "merits. Keep your answer or change it; do not change only in order to agree.")
JUDGE_SYSTEM = PROTOCOL_SYSTEM_PROMPT.replace(
    "You are one annotator in a biomedical entity-linking study.",
    "You are the adjudicator in a biomedical entity-linking study. Annotators disagree "
    "about the mention below; you make the final decision.") + (
    "\n\nJudge the reasons on their merits. You may choose a candidate nobody proposed.")


def version() -> str:
    """Changes whenever a file that words the prompts or the answer codes changes, so a
    run cannot silently mix them. (The relation lines of the graph step are in
    pipeline.links; a change there changes the call itself.)"""
    digest = hashlib.sha256()
    for path in (__file__, llm_annotator.__file__, feedback.__file__):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def _candidates(mention: dict) -> str:
    lines = []
    for i, c in enumerate(mention["cands"], 1):
        parts = [f"[{i}] {c['id']}  {c['label']}  (score {c['score']:.3f})"]
        if c.get("types"):
            parts.append(f"    types: {c['types']}")
        if c.get("aliases"):
            parts.append("    aliases: " + ", ".join(c["aliases"]))
        if c.get("definition"):
            parts.append(f"    definition: {c['definition']}")
        lines.append("\n".join(parts))
    return "\n".join(lines)


def relation_lines(snapshot: Snapshot, mention: dict) -> list[str]:
    """Relations among one mention's candidates."""
    cands = mention["cands"]
    out = []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            codes = snapshot.relation(mention["doc"], a["id"], b["id"])
            if codes:
                out.append(f"{a['id']} ({a['label']}) —[{', '.join(codes)}]— "
                           f"{b['id']} ({b['label']})")
    return out[:MAX_RELATION_LINES]


def _block(title: str, lines: list[str]) -> list[str]:
    return ["", title, "\n".join(lines) if lines else "none"]


def base_text(snapshot: Snapshot, mention: dict, view: str, *, relations: bool = False) -> list[str]:
    """What an agent sees under ``view``. ``relations`` forces the graph block (judge)."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}")
    out = [f"Entity mention: {mention['text']!r}"]
    if mention.get("expanded"):
        out.append(f"Long form defined in the document: {mention['expanded']!r}")
    out += [f"Mention type (given): {mention['type']}", "",
            f"Document context:\n{mention['context'] or '(no context provided)'}", "",
            f"Candidates:\n{_candidates(mention)}"]
    if view in ("V2", "V3") and mention["cands"]:
        out += ["", f"Suggested by the tool: [1] {mention['cands'][0]['id']}"]
    if view == "V3" or relations:
        out += _block(f"Graph relations among the candidates ({LEGEND}):",
                      relation_lines(snapshot, mention))
    return out


def _ids(mention: dict) -> list[str]:
    return list(dict.fromkeys(c["id"] for c in mention["cands"]))


def _named(mention: dict, entity_id: str) -> str:
    if entity_id == NIL:
        return "NIL (none of the candidates)"
    label = next((c["label"] for c in mention["cands"] if c["id"] == entity_id), "")
    return f"{entity_id} ({label})"


def _prompt(system: str, parts: list[str], mention: dict):
    return system, "\n".join(parts), _ids(mention)


def answer_prompt(snapshot, mention, view):
    parts = base_text(snapshot, mention, view)
    parts += ["", "Choose the entity (or NIL) and report your hint and confidence."]
    return _prompt(ANSWER_SYSTEM, parts, mention)


def graph_prompt(snapshot, mention, view, own: dict, links: list[str]):
    parts = base_text(snapshot, mention, view)
    parts += ["", f"Your current answer: {_named(mention, own['id'])}",
              f"Your reason: {own['rationale']}"]
    parts += _block("Relations between these candidates and your answers for other mentions of "
                    f"this document ({LEGEND}):", links)
    parts += ["", "Keep or change your answer, and report your hint and confidence."]
    return _prompt(GRAPH_SYSTEM, parts, mention)


def _letter(i: int) -> str:
    return chr(ord("A") + i)


def debate_prompt(snapshot, mention, view, own: dict, others: list[dict]):
    """``others`` in the order they are to be shown (the caller shuffles them)."""
    parts = base_text(snapshot, mention, view)
    parts += ["", f"Your current answer: {_named(mention, own['id'])}",
              f"Your reason: {own['rationale']}", "", "Other annotators answered:"]
    for i, o in enumerate(others):
        parts.append(f"Annotator {_letter(i)}: {_named(mention, o['id'])}. Reason: {o['rationale']}")
    parts += ["", "Keep or change your answer, and report your hint and confidence."]
    return _prompt(DEBATE_SYSTEM, parts, mention)


def judge_prompt(snapshot, mention, positions: list[dict]):
    """``positions``: one {"id", "rationale"} per distinct answer, in display order."""
    parts = base_text(snapshot, mention, "V1", relations=True)
    parts += ["", "The answers under dispute:"]
    for i, p in enumerate(positions):
        parts.append(f"Answer {_letter(i)}: {_named(mention, p['id'])}. Reason given: {p['rationale']}")
    parts += ["", "Decide the entity (or NIL) and report your hint and confidence."]
    return _prompt(JUDGE_SYSTEM, parts, mention)


def schema(ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "entity_id": {"type": "string", "enum": ids + [NIL],
                          "description": "Chosen candidate id, or NIL if none fits."},
            "hint": {"type": "string", "enum": AI_HINT_CODES,
                     "description": "The single main hint that decided the answer."},
            "confidence_level": {"type": "string", "enum": LEVELS},
            "confidence": {"type": "number", "description": "Confidence in [0, 1]."},
            "rationale": {"type": "string", "description": "One-sentence justification."},
        },
        "required": ["entity_id", "hint", "confidence_level", "confidence", "rationale"],
        "additionalProperties": False,
    }


def validate(args: dict, ids: list[str]) -> dict:
    """The stored form of one answer; raises ValueError on anything outside the protocol."""
    entity = str(args.get("entity_id", "")).strip()
    if entity not in ids + [NIL]:
        raise ValueError(f"entity_id {entity!r} is not a candidate")
    hint = str(args.get("hint", "")).strip()
    if hint not in AI_HINT_CODES:
        raise ValueError(f"unknown hint {hint!r}")
    level = str(args.get("confidence_level", "")).strip()
    if level not in LEVELS:
        raise ValueError(f"unknown confidence level {level!r}")
    try:
        confidence = float(args.get("confidence"))
    except (TypeError, ValueError):
        raise ValueError("confidence is not a number") from None
    if confidence != confidence:
        raise ValueError("confidence is not a number")
    return {"id": entity, "hint": hint, "level": level,
            "confidence": max(0.0, min(1.0, confidence)),
            "rationale": str(args.get("rationale", "")).strip()}
