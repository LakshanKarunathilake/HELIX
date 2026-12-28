"""Counts of one run, from its snapshots and logs only. Standard library only.

  python3 -m eval.revision.runner.count --run-dir runs/T --model M --snapshots S/... [--seconds N] [--trial]
prints {requests, answered, never_answered, never_answered_pct, decided, outside_list, seconds, per snapshot}.
``--trial``: exit 1 unless at most 0.5% of requests were never answered and every answer is a candidate (or NIL).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.debate import llm
from eval.debate.data import Snapshot, read_jsonl
from eval.debate.pipeline import Agent, Pipeline

from .single import METHOD, requests

NIL = "NIL"
TRIAL_LIMIT = 0.5


def count(snapshot: Path, run: Path, model: str) -> dict:
    snap = Snapshot.load(snapshot)
    keys = {mid: r.key for mid, r in requests(Pipeline(snap, None, 0), Agent("V1", model, "V1")).items()}
    wanted = set(keys.values())
    answered = {r["key"] for r in llm.iter_log(run / "calls.jsonl") if r.get("answer")} & wanted
    path = run / "decisions.jsonl"
    made = [d for d in read_jsonl(path) if d["method"] == METHOD] if path.exists() else []
    allowed = {mid: {c["id"] for c in m["cands"]} | {NIL} for mid, m in snap.mentions.items()}
    return {"mentions": len(snap.order), "requests": len(wanted), "answered": len(answered),
            "never_answered": len(wanted - answered), "decided": len(made),
            "mentions_without_answer": sum(k not in answered for k in keys.values()),
            "outside_list": sum(d["answer"] not in allowed.get(d["id"], ()) for d in made),
            "unknown_mentions": sum(d["id"] not in snap.mentions for d in made)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--snapshots", nargs="+", required=True)
    p.add_argument("--seconds", type=float)
    p.add_argument("--trial", action="store_true")
    args = p.parse_args(argv)
    parts = {Path(s).name: count(Path(s), Path(args.run_dir) / Path(s).name, args.model) for s in args.snapshots}
    total = {k: sum(v[k] for v in parts.values()) for k in next(iter(parts.values()))}
    total["never_answered_pct"] = round(100 * total["never_answered"] / max(1, total["requests"]), 3)
    out = {**total, "seconds": args.seconds, "model": args.model, "snapshots": parts}
    print(json.dumps(out, indent=2))
    if args.trial:
        ok = (total["never_answered_pct"] <= TRIAL_LIMIT and total["outside_list"] == 0
              and total["unknown_mentions"] == 0
              and total["decided"] == total["mentions"] - total["mentions_without_answer"])
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
