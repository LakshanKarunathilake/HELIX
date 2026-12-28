"""Do knowledge-graph relations help the model choose? Standard library only.

Reads a debate
snapshot plus the files relsnap wrote next to it:
  links.jsonl     {doc, links: [[subject_id, object_id, [names], [codes]]]}
  added.jsonl     {mention, anchors: {concept_id: [[id, similarity]]}}
  concepts.jsonl  candidate records of the concepts that can be added

  python -m eval.debate.relexp run --snapshots S... --run-dir R --model M --base-url U \\
      --arms named named+added document
  python -m eval.debate.relexp analyze --snapshots S... --run-dir R
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from eltool.llm_annotator import NIL

from . import prompts
from .data import Snapshot, id_parts, independent, read_jsonl, surfaces, write_jsonl
from .llm import Caller, Request, ServerDown

ARMS = ("none", "named", "named+added", "document", "coded", "shuffled")
MAX_PER_CANDIDATE = 8
MAX_ADDED = 3
PART_MENTIONS = 40
PART_CHARS = 60_000                # about 20k tokens, leaving room in a 32k context
PART_LINKS = 300
DOCUMENT_MAX_TOKENS = 4096

LINKS_NOTE = ("\n\nUnder a candidate you may see how it is linked in the knowledge graph to "
              "concepts chosen for other mentions of this document. A link is evidence, not "
              "proof. A missing link is not evidence against a candidate.")
LINKS_SYSTEM = prompts.ANSWER_SYSTEM + LINKS_NOTE
DOCUMENT_SYSTEM = prompts.ANSWER_SYSTEM + (
    "\n\nThis time you decide every listed mention of one document in a single answer. Relations "
    "between candidates of different mentions are listed. A relation is evidence, not proof. A "
    "missing relation is not evidence against a candidate.")


class Evidence:
    def __init__(self, snap: Snapshot, links: list[dict], added: dict, concepts: dict):
        self.snap = snap
        self.links = {d["doc"]: {(a, b): (names, codes) for a, b, names, codes in d["links"]}
                      for d in links}
        self.added = added          # {mention: {anchor concept: [[id, similarity]]}}
        self.concepts = concepts

    @classmethod
    def load(cls, folder: Path) -> "Evidence":
        folder = Path(folder)
        added = {r["mention"]: r["anchors"] for r in read_jsonl(folder / "added.jsonl")}
        concepts = {c["id"]: c for c in read_jsonl(folder / "concepts.jsonl")}
        return cls(Snapshot.load(folder), read_jsonl(folder / "links.jsonl"), added, concepts)

    def digest(self) -> str:
        h = hashlib.sha256(self.snap.digest().encode())
        for part in (self.links, self.added, self.concepts):
            h.update(repr(sorted(part.items())).encode("utf-8"))
        return h.hexdigest()[:16]


def _anchors(ev: Evidence, m: dict, picks: dict) -> list[tuple[str, dict]]:
    """(picked concept, the other mention), in document order."""
    out = []
    for oid in ev.snap.by_doc[m["doc"]]:
        other = ev.snap.mentions[oid]
        pick = picks.get(oid)
        if oid != m["id"] and pick and pick != NIL and independent(m, other):
            out.append((pick, other))
    return out


def added_candidates(ev: Evidence, m: dict, picks: dict) -> list[dict]:
    have = set().union(set(), *(id_parts(c["id"]) for c in m["cands"]))
    best: dict[str, float] = {}
    for pick, _ in _anchors(ev, m, picks):
        for cid, score in ev.added.get(m["id"], {}).get(pick, ()):
            if not id_parts(cid) & have:
                best[cid] = max(score, best.get(cid, -1.0))
    top = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_ADDED]
    return [{**ev.concepts[cid], "score": score} for cid, score in top]


def _blocks(ev: Evidence, m: dict, cands: list[dict], picks: dict) -> list[list[tuple]]:
    """Per candidate: [(target id, target label, names, codes, other mention's text)]."""
    links = ev.links.get(m["doc"], {})
    anchors = _anchors(ev, m, picks)
    out = []
    for c in cands:
        found: dict[str, tuple] = {}
        for pick, other in anchors:
            got = links.get((c["id"], pick))
            if got and pick not in found and not id_parts(c["id"]) & id_parts(pick):
                label = next((x["label"] for x in other["cands"] if x["id"] == pick), pick)
                found[pick] = (pick, label, got[0], got[1], other["text"])
        out.append(list(found.values())[:MAX_PER_CANDIDATE])
    return out


def _shuffle(blocks: list[list], cands: list[dict], mid: str, seed: int) -> list[list]:
    """Every block moves to another candidate; a line about that candidate itself is dropped."""
    n = len(cands)
    if n < 2:
        return [[] for _ in cands]
    shift = random.Random(f"{seed}|{mid}|shuffle").randrange(1, n)
    return [[line for line in blocks[(i - shift) % n]
             if not id_parts(line[0]) & id_parts(cands[i]["id"])] for i in range(n)]


def _line(entry: tuple, coded: bool) -> str:
    target, label, names, codes, text = entry
    middle = f"—[{', '.join(codes)}]—" if coded else f"→ {'; '.join(names)} →"
    return f"      this candidate {middle} {target} {label} ('{text}')"


def arm_prompt(ev: Evidence, m: dict, arm: str, picks: dict, seed: int):
    """(system, user, ids), or None when the arm has nothing to add to the ``none`` prompt."""
    if arm == "none":
        return prompts.answer_prompt(ev.snap, m, "V1")
    extra = added_candidates(ev, m, picks) if arm == "named+added" else []
    cands = list(m["cands"]) + extra
    blocks = _blocks(ev, m, cands, picks)
    if arm == "shuffled":
        blocks = _shuffle(blocks, cands, m["id"], seed)
    if not extra and not any(blocks):
        return None
    shown = []
    for i, (c, block) in enumerate(zip(cands, blocks), 1):
        text = prompts._candidates({"cands": [c]}).replace("[1]", f"[{i}]", 1)
        if block:
            text += "\n    links:\n" + "\n".join(_line(e, arm == "coded") for e in block)
        shown.append(text)
    heading = "Candidates:"
    if arm == "coded":
        heading = f"{prompts.LEGEND}\nCandidates:"
    plain = prompts._candidates(m)
    parts = [f"{heading}\n" + "\n".join(shown) if p == f"Candidates:\n{plain}" else p
             for p in prompts.base_text(ev.snap, m, "V1")]
    parts += ["", "Choose the entity (or NIL) and report your hint and confidence."]
    return LINKS_SYSTEM, "\n".join(parts), list(dict.fromkeys(c["id"] for c in cands))


# -- whole document ------------------------------------------------------------------------

@dataclass
class Part:
    mentions: dict          # {"m1": [mention ids that share this text]}
    user: str
    schema: dict

    def validate(self, args: dict) -> dict:
        picks = {}
        for key, spec in self.schema["properties"].items():
            got = str(args.get(key, "")).strip()
            if got not in spec["enum"]:
                raise ValueError(f"{key}: {got!r} is not one of its candidates")
            picks[key] = got
        return {"picks": picks}


def _document_text(ev: Evidence, doc: str, groups: list[list[str]]) -> Part:
    snap = ev.snap
    first = [snap.mentions[g[0]] for g in groups]
    concepts = {c["id"]: c for m in first for c in m["cands"]}
    contexts = list(dict.fromkeys(m["context"] for m in first))
    out = ["Document:", contexts[0] or "(no text provided)", "", "Concepts:"]
    for c in concepts.values():
        entry = [f"[{c['id']}] {c['label']}"]
        if c.get("types"):
            entry.append(f"types: {c['types']}")
        if c.get("aliases"):
            entry.append("aliases: " + ", ".join(c["aliases"]))
        if c.get("definition"):
            entry.append(f"definition: {c['definition']}")
        out.append(" | ".join(entry))
    out += ["", "Mentions to decide, each with its candidates (search score):"]
    mentions, properties = {}, {}
    for n, (group, m) in enumerate(zip(groups, first), 1):
        key = f"m{n}"
        long = f", long form {m['expanded']!r}" if m.get("expanded") else ""
        out.append(f"{key}: {m['text']!r} (type {m['type']}{long}): " + ", ".join(
            f"{c['id']} ({c['score']:.3f})" for c in m["cands"]))
        mentions[key] = group
        ids = list(dict.fromkeys(c["id"] for c in m["cands"]))
        properties[key] = {"type": "string", "enum": ids + [NIL]}
    links = ev.links.get(doc, {})
    ranked: dict[tuple, int] = {}
    for i, m in enumerate(first):
        for j, other in enumerate(first):
            if i == j or not independent(m, other):
                continue
            for r, c in enumerate(m["cands"]):
                for s, d in enumerate(other["cands"]):
                    pair = (c["id"], d["id"])
                    if pair in links and (pair[1], pair[0]) not in ranked \
                            and not id_parts(pair[0]) & id_parts(pair[1]):
                        ranked[pair] = min(r + s, ranked.get(pair, r + s))
    kept = sorted(ranked, key=lambda p: (ranked[p], p))[:PART_LINKS]
    out += ["", "Relations between candidates of different mentions (subject → relation → object):"]
    out += [f"{a} → {'; '.join(links[(a, b)][0])} → {b}" for a, b in kept] or ["none"]
    out += ["", "Record one entity id (or NIL) for every mention key."]
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False}
    return Part(mentions, "\n".join(out), schema)


def document_parts(ev: Evidence, doc: str) -> list[Part]:
    """The document's distinct mention texts, in parts that fit the model's context."""
    groups: dict[tuple, list[str]] = {}
    for mid in ev.snap.by_doc[doc]:
        m = ev.snap.mentions[mid]
        if m["cands"]:
            key = (tuple(sorted(surfaces(m))), m["type"], tuple(c["id"] for c in m["cands"]))
            groups.setdefault(key, []).append(mid)
    parts, current = [], []
    for group in groups.values():
        trial = current + [group]
        if current and (len(trial) > PART_MENTIONS
                        or len(_document_text(ev, doc, trial).user) > PART_CHARS):
            parts.append(_document_text(ev, doc, current))
            trial = [group]
        current = trial
    if current:
        parts.append(_document_text(ev, doc, current))
    return parts


# -- running -------------------------------------------------------------------------------

def _empty(method: str, mid: str) -> dict:
    return {"id": mid, "method": method, "answer": NIL, "calls": []}


def run_arms(ev: Evidence, caller: Caller, model: str, arms: list[str], path: Path,
             seed: int, report=print) -> int:
    """Run ``none`` (needed by every arm) and then the arms; return how many mentions of the
    requested arms are still without an answer."""
    path = Path(path)
    done = {(r["method"], r["id"]): r for r in (read_jsonl(path) if path.exists() else [])}
    snap = ev.snap
    missing = 0

    def save(method: str, got: dict) -> None:
        nonlocal missing
        for key in [k for k in done if k[0] == method]:
            del done[key]
        for mid, row in got.items():
            done[(method, mid)] = row
        write_jsonl(path, [done[k] for k in sorted(done)])
        missing += len(snap.order) - len(got)
        report(f"{method}: {len(got)}/{len(snap.order)} mentions answered, "
               f"{caller.failed} failed calls")

    def ask(wanted: dict) -> dict:
        got = caller.ask_many(list(wanted.values()))
        return {name: (got[r.key], r.key) for name, r in wanted.items() if r.key in got}

    def per_mention(arm: str, base: dict) -> dict:
        out, wanted = {}, {}
        for doc, mids in snap.by_doc.items():
            # picks must be complete, or a rerun would build other prompts
            if arm != "none" and any(mid not in base for mid in mids):
                continue
            picks = {mid: base[mid]["answer"] for mid in mids} if arm != "none" else {}
            for mid in mids:
                m = snap.mentions[mid]
                if not m["cands"] and arm != "named+added":
                    out[mid] = _empty(arm, mid)
                    continue
                built = arm_prompt(ev, m, arm, picks, seed)
                if built is None:
                    out[mid] = {**base[mid], "method": arm, "reused": True}
                    continue
                system, user, ids = built
                wanted[mid] = Request(model, system, user, ids, meta={
                    "stage": "answer", "arm": arm, "mention": mid})
        for mid, (answer, key) in ask(wanted).items():
            out[mid] = {"id": mid, "method": arm, "answer": answer["id"], "calls": [key]}
        return out

    def whole_documents() -> dict:
        wanted, parts, out = {}, {}, {}
        for doc in snap.by_doc:
            for n, part in enumerate(document_parts(ev, doc)):
                parts[(doc, n)] = part
                wanted[(doc, n)] = Request(
                    model, DOCUMENT_SYSTEM, part.user, [], meta={
                        "stage": "document", "arm": "document", "doc": doc, "part": n},
                    tool_schema=part.schema, validator=part.validate,
                    max_tokens=DOCUMENT_MAX_TOKENS)
        for name, (answer, key) in ask(wanted).items():
            for label, mids in parts[name].mentions.items():
                for mid in mids:
                    out[mid] = {"id": mid, "method": "document",
                                "answer": answer["picks"][label], "calls": [key]}
        for mid in snap.order:
            if not snap.mentions[mid]["cands"]:
                out[mid] = _empty("document", mid)
        return out

    base = per_mention("none", {})
    save("none", base)
    for arm in arms:
        if arm == "none":
            continue
        save(arm, whole_documents() if arm == "document" else per_mention(arm, base))
    return missing


# -- scoring -------------------------------------------------------------------------------

def analyze(folders: list[str], run_dir: str) -> dict:
    from .analyze import correct, sign_flip_p

    report = {}
    for folder in map(Path, folders):
        out = Path(run_dir) / folder.name
        if not (out / "decisions.jsonl").exists():
            continue
        ev = Evidence.load(folder)
        gold = {g["id"]: set(g["gold"]) for g in read_jsonl(folder / "gold.jsonl")}
        ans: dict = {}
        for r in read_jsonl(out / "decisions.jsonl"):
            ans.setdefault(r["method"], {})[r["id"]] = r["answer"]
        right = {a: {mid: mid in got and correct(got[mid], gold[mid]) for mid in ev.snap.order}
                 for a, got in ans.items()}
        ids = ev.snap.order
        track = report[folder.name] = {"mentions": len(ids), "arms": {}, "pairs": {}}
        for arm, got in right.items():
            track["arms"][arm] = {"acc1": 100 * sum(got.values()) / len(ids),
                                  "missing": len(ids) - len(ans[arm])}
        pairs = [(a, "none") for a in right if a != "none"]
        pairs += [("named", "shuffled"), ("named", "coded"), ("named+added", "named"),
                  ("document", "named")]
        for a, b in pairs:
            if a not in right or b not in right:
                continue
            diffs: dict = {}
            for mid in ids:
                diffs.setdefault(ev.snap.mentions[mid]["doc"], []).append(
                    int(right[a][mid]) - int(right[b][mid]))
            flat = [v for d in diffs.values() for v in d]
            track["pairs"][f"{a} vs {b}"] = {
                "points": 100 * sum(flat) / len(flat), "fixed": flat.count(1),
                "broke": flat.count(-1), "p": sign_flip_p(diffs)}
        print(f"\n=== {folder.name}: {len(ids)} mentions")
        for arm, s in track["arms"].items():
            print(f"  {arm:14} Acc@1 {s['acc1']:6.2f}   missing {s['missing']}")
        for name, c in track["pairs"].items():
            print(f"  {name:24} {c['points']:+.2f}  +{c['fixed']} -{c['broke']}  p {c['p']:.3g}")
    Path(run_dir, "relexp-report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    from .__main__ import CALLS_FAILED, SERVER_DOWN, _key, check_manifest

    parser = argparse.ArgumentParser(prog="python -m eval.debate.relexp")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--snapshots", nargs="+", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--api-key-file")
    r.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--timeout", type=float, default=600.0)
    r.add_argument("--seed", type=int, default=20261128)
    r.add_argument("--server-note", default="")
    a = sub.add_parser("analyze")
    a.add_argument("--snapshots", nargs="+", required=True)
    a.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "analyze":
        analyze(args.snapshots, args.run_dir)
        return 0
    endpoint = {"base_url": args.base_url, "api_key": _key(args.api_key_file)}
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    missing = 0
    for folder in map(Path, args.snapshots):
        ev = Evidence.load(folder)
        out = Path(args.run_dir) / folder.name
        out.mkdir(parents=True, exist_ok=True)
        check_manifest(out / "manifest.json", {
            "snapshot": ev.digest(), "prompts": prompts.version(), "experiment": source,
            "model": args.model, "seed": args.seed, "server": args.server_note}, {},
            {"arms": args.arms, "concurrency": args.concurrency})

        def progress(n, total, name=folder.name):
            if n % 50 == 0 or n == total:
                print(f"  [{name}] {n}/{total} calls", flush=True)

        caller = Caller(out / "calls.jsonl", {args.model: endpoint},
                        concurrency=args.concurrency, timeout=args.timeout, progress=progress)
        try:
            missing += run_arms(ev, caller, args.model, args.arms, out / "decisions.jsonl",
                                args.seed, report=lambda t, n=folder.name: print(f"[{n}] {t}",
                                                                                 flush=True))
        except ServerDown as error:
            print(f"stopped: the model server is not answering ({error})", flush=True)
            return SERVER_DOWN
    print(f"finished; {missing} answers missing")
    return CALLS_FAILED if missing else 0


if __name__ == "__main__":
    sys.exit(main())
