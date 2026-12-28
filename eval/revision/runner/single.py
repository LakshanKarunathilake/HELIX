"""One call per mention, view V1 alone: ``python -m eval.debate run`` without the teams. Standard library only.

``eval.debate run`` always runs whole teams; a one-agent team would also write graph, vote, judge and debate
"methods" that are copies of V1. This runner reuses ``llm.Caller`` and ``Pipeline.answers`` and writes the same
``manifest.json``, ``calls.jsonl`` (the cache) and ``decisions.jsonl`` (method ``single:V1``) per snapshot.
Exit codes as ``eval.debate run``: 0 complete, 2 some calls never answered (run again), 3 server down, 1 other.

  python3 -m eval.revision.runner.single --snapshots S/bc5cdr-chem.dev ... --run-dir runs/A \\
      --model nvidia/Qwen3.8-27B-NVFP4 --base-url http://127.0.0.1:8000/v1 --api-key-file KEY \\
      [--schema] [--reuse runs/T]
``--schema``: the server enforces each request's schema (eval/debate/runner/jsonrun.py, for MedGemma).
``--reuse``: answered calls of an earlier run with the same model are copied into this run's log first.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from eval.debate import llm, prompts
from eval.debate.__main__ import CALLS_FAILED, SEED, SERVER_DOWN, _commit, _key, _now, _write_json, check_manifest
from eval.debate.data import Snapshot, write_jsonl
from eval.debate.pipeline import Agent, Pipeline

METHOD = "single:V1"


def requests(pipeline: Pipeline, agent: Agent) -> dict:
    """{mention id: Request} as Pipeline.answers builds them."""
    snap = pipeline.snap
    return {mid: pipeline._request(agent, snap.mentions[mid], prompts.answer_prompt(snap, snap.mentions[mid], agent.view),
                                   "answer")
            for mid in snap.order if snap.mentions[mid]["cands"]}


def reuse(caller: llm.Caller, source: Path, keys: set[str]) -> int:
    """Copy answered calls for ``keys`` from another run's log into this one (marked), so they are not asked again."""
    copied = 0
    with open(caller.path, "a", encoding="utf-8") as f:
        for record in llm.iter_log(source):
            key = record.get("key")
            if record.get("answer") and key in keys and key not in caller.answers:
                f.write(json.dumps({**record, "copied_from": str(source)}, ensure_ascii=False) + "\n")
                caller.answers[key] = record["answer"]
                copied += 1
    return copied


def decisions(answers: dict) -> list[dict]:
    """The records of eval.debate.pipeline.steps (keep) for one method."""
    return [{"id": mid, "method": METHOD, "answer": d["id"], "basis": d.get("basis", "single"),
             "confidence": d["confidence"], "calls": d["calls"]} for mid, d in sorted(answers.items())]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshots", nargs="+", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-file")
    p.add_argument("--schema", action="store_true", help="server-side schema enforcement (jsonrun.py)")
    p.add_argument("--reuse", help="run directory of an earlier run with the same model")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--give-up-after", type=int, default=24)
    p.add_argument("--server-note", default="")
    p.add_argument("--code-version")
    args = p.parse_args(argv)

    transport = llm.openai_transport
    if args.schema:
        from eval.debate.runner import jsonrun
        transport = jsonrun.constrained
    endpoints = {args.model: {"base_url": args.base_url, "api_key": _key(args.api_key_file)}}
    try:
        served = {args.model: llm.served_models(endpoints[args.model])}
    except Exception as error:
        raise SystemExit(f"cannot reach the server for {args.model}: {error}") from None
    if args.model not in {m["id"] for m in served[args.model]}:
        raise SystemExit(f"the server for {args.model} does not serve it")

    agent = Agent("V1", args.model, "V1")
    failed = 0
    for folder in args.snapshots:
        snap = Snapshot.load(folder)
        out = Path(args.run_dir) / Path(folder).name
        out.mkdir(parents=True, exist_ok=True)
        check_manifest(out / "manifest.json", {
            "snapshot": snap.digest(), "prompts": prompts.version(), "method": METHOD, "agent": asdict(agent),
            "seed": SEED, "max_tokens": llm.MAX_TOKENS, "request_extra": llm.EXTRA_BODY, "server": args.server_note,
            "transport": "schema enforced by the server (jsonrun.py)" if args.schema else "forced tool call"},
            served, {"code": args.code_version or _commit(), "concurrency": args.concurrency,
                     "timeout": args.timeout, "base_urls": {args.model: args.base_url}})
        began = time.monotonic()

        def progress(n, total, name=out.name, began=began):
            if n % 50 == 0 or n == total:
                print(f"  [{name}] {n}/{total} calls, {time.monotonic() - began:.0f}s", flush=True)

        caller = llm.Caller(out / "calls.jsonl", endpoints, transport=transport, concurrency=args.concurrency,
                            timeout=args.timeout, progress=progress, give_up_after=args.give_up_after)
        pipeline = Pipeline(snap, caller, SEED)
        if args.reuse:
            source = Path(args.reuse) / out.name / "calls.jsonl"
            keys = {r.key for r in requests(pipeline, agent).values()}
            print(f"[{out.name}] copied {reuse(caller, source, keys)} answered calls from {source}", flush=True)
        try:
            answers = pipeline.answers(agent)
        except llm.ServerDown as error:
            print(f"stopped: the model server is not answering ({error}). "
                  "Restart it and run again; answered calls are kept.", flush=True)
            return SERVER_DOWN
        write_jsonl(out / "decisions.jsonl", decisions(answers))
        print(f"[{out.name}] {len(answers)} of {len(snap.order)} mentions decided, {caller.failed} calls failed",
              flush=True)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifest["finished"] = _now()
        _write_json(out / "manifest.json", manifest)
        failed += caller.failed
    print(f"finished; {failed} calls failed" + (" (run again to retry them)" if failed else ""), flush=True)
    return CALLS_FAILED if failed else 0


if __name__ == "__main__":
    sys.exit(main())
