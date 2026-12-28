"""python -m eval.debate snapshot | run | analyze

  snapshot  freeze the evidence from the paper's cached pools (on the machine with UMLS):
    python -m eval.debate snapshot --data-root . --split dev \\
        --umls-meta "$UMLS_META" --semgroups "$UMLS_SEMGROUPS"
  run       model calls only; standard library, so it can run next to the model:
    python -m eval.debate run --snapshots snapshots/*.dev --run-dir runs/dev1 \\
        --model nvidia/Qwen3.8-27B-NVFP4 --base-url http://127.0.0.1:8000/v1 \\
        --api-key-file key.env
  analyze   join gold and score:
    python -m eval.debate analyze --snapshots snapshots/*.dev --run-dir runs/dev1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from eval import paths

ROOT = Path(__file__).resolve().parent.parent.parent
SEED = 20261128
CALLS_FAILED, SERVER_DOWN = 2, 3          # exit codes of "run"


def _key(path: str | None) -> str | None:
    """A key file holding either the key or a NAME_API_KEY=value line."""
    if not path:
        return None
    text = Path(path).expanduser().read_text(encoding="utf-8").strip()
    for line in text.splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip().endswith("API_KEY"):
            return value.strip()
    return text


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_manifest(path: Path, frozen: dict, served: dict, extra: dict) -> dict:
    """Create the run's manifest, or refuse to resume it with different evidence,
    prompts, teams, seed, server settings or served models."""
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k, v in frozen.items() if old.get(k) != v]
        known = old.get("served", {})
        changed += [f"model served for {m}" for m, v in served.items()
                    if m in known and known[m] != v]
        if changed:
            raise SystemExit(f"{path.parent}: this run was made with a different "
                             f"{', '.join(changed)}; start a new run directory")
        old.setdefault("resumed", []).append({"time": _now(), **extra})
        old["served"] = {**known, **served}
        manifest = old
    else:
        manifest = {**frozen, "served": served, "started": _now(), **extra}
    _write_json(path, manifest)
    return manifest


def _write_json(path: Path, value) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_command(args) -> int:
    from . import llm, prompts
    from .data import Snapshot
    from .pipeline import Pipeline, default_teams, steps, teams_from_config, teams_to_config

    if args.teams_config:
        config = json.loads(Path(args.teams_config).read_text(encoding="utf-8"))
        teams = teams_from_config(config["teams"])
        endpoints = {name: {"base_url": m["base_url"], "api_key": _key(m.get("api_key_file"))}
                     for name, m in config["models"].items()}
    else:
        if not (args.model and args.base_url):
            raise SystemExit("give --model and --base-url, or --teams-config")
        teams = default_teams(args.model)
        endpoints = {args.model: {"base_url": args.base_url, "api_key": _key(args.api_key_file)}}
    if args.teams:
        teams = [t for t in teams if t.name in args.teams]
    used = {a.model for t in teams for a in t.agents} | {t.judge for t in teams}
    missing = used - set(endpoints)
    if missing:
        raise SystemExit(f"no address for model(s): {', '.join(sorted(missing))}")

    served = {}
    for model in sorted(used):
        if args.only_model and model not in args.only_model:
            continue
        try:
            served[model] = llm.served_models(endpoints[model])
        except Exception as error:
            raise SystemExit(f"cannot reach the server for {model}: {error}") from None
        if model not in {m["id"] for m in served[model]}:
            raise SystemExit(f"the server for {model} does not serve it")

    runs = []
    for folder in args.snapshots:
        snap = Snapshot.load(folder)
        out = Path(args.run_dir) / Path(folder).name
        out.mkdir(parents=True, exist_ok=True)
        check_manifest(out / "manifest.json", {
            "snapshot": snap.digest(), "prompts": prompts.version(),
            "teams": teams_to_config(teams), "seed": args.seed, "max_tokens": llm.MAX_TOKENS,
            "request_extra": llm.EXTRA_BODY, "server": args.server_note}, served,
            {"code": args.code_version or _commit(),
             "concurrency": args.concurrency, "timeout": args.timeout,
             "base_urls": {m: e["base_url"] for m, e in endpoints.items()}})
        began = time.monotonic()

        def progress(n, total, name=out.name, began=began):
            if n % 50 == 0 or n == total:
                print(f"  [{name}] {n}/{total} calls, {time.monotonic() - began:.0f}s", flush=True)

        caller = llm.Caller(out / "calls.jsonl", endpoints, concurrency=args.concurrency,
                            timeout=args.timeout, progress=progress,
                            only_models=set(args.only_model) if args.only_model else None,
                            give_up_after=args.give_up_after)
        pipeline = Pipeline(snap, caller, args.seed)
        report = lambda text, name=out.name: print(f"[{name}] {text}", flush=True)
        runs.append((out, caller, steps(pipeline, teams, out / "decisions.jsonl", report=report)))

    # every track finishes a step before any track starts the next
    active = list(runs)
    done = 0
    try:
        while active and (args.max_steps is None or done < args.max_steps):
            active = [run for run in active if next(run[2], None) is not None]
            done += 1
    except llm.ServerDown as error:
        print(f"stopped: the model server is not answering ({error}). "
              "Restart it and run again; answered calls are kept.", flush=True)
        return SERVER_DOWN
    failed = 0
    for out, caller, _ in runs:
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifest["finished"] = _now()
        _write_json(out / "manifest.json", manifest)
        failed += caller.failed
    print(f"finished; {failed} calls failed" + (" (run again to retry them)" if failed else ""))
    return CALLS_FAILED if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.debate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("snapshot")
    s.add_argument("--data-root", required=True, help="repository holding eval/out and sessions")
    s.add_argument("--split", required=True, choices=("dev", "test"))
    s.add_argument("--tracks", nargs="+", default=["medmentions", "bc5cdr-chem", "bc5cdr-dis"])
    s.add_argument("--out", help="default <data-root>/eval/out/debate/snapshots")
    s.add_argument("--umls-meta", default=os.environ.get("UMLS_META"), required=False)
    s.add_argument("--semgroups", default=os.environ.get("UMLS_SEMGROUPS"))
    s.add_argument("--pubtator", default=str(paths.CDR_PUBTATOR))
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--min-mentions", type=int, help="default 200 for dev, 2000 for test")
    s.add_argument("--full", action="store_true",
                   help="every document of the split, study documents included")
    s.add_argument("--older-mrconso", help="MRCONSO.RRF of an older release, for retired concepts")
    s.add_argument("--index", default="full",
                   help="dictionary of the cached pools: full, dataset or 'dataset-{split}'")

    r = sub.add_parser("run")
    r.add_argument("--snapshots", nargs="+", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--model")
    r.add_argument("--base-url")
    r.add_argument("--api-key-file")
    r.add_argument("--teams-config", help="JSON: {models: {name: {base_url, api_key_file}}, teams}")
    r.add_argument("--teams", nargs="+", help="run only these teams")
    r.add_argument("--only-model", nargs="+", help="send only these models' calls this time")
    r.add_argument("--max-steps", type=int, help="stop after this many steps (1 = primary only)")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--timeout", type=float, default=180.0)
    r.add_argument("--give-up-after", type=int, default=24,
                   help="stop when this many requests in a row get no reply")
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--server-note", default="", help="model server image and flags, for the record")
    r.add_argument("--code-version", help="recorded instead of git describe")

    a = sub.add_parser("analyze")
    a.add_argument("--snapshots", nargs="+", required=True)
    a.add_argument("--run-dir", required=True)
    a.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args(argv)
    if args.command == "snapshot":
        from .snapshot import build, default_out
        if not (args.umls_meta and args.semgroups):
            parser.error("--umls-meta and --semgroups are required (or UMLS_META, UMLS_SEMGROUPS)")
        out = args.out or default_out(Path(args.data_root), args.index)
        build(Path(args.data_root), Path(out), args.split, args.tracks, Path(args.umls_meta),
              Path(args.semgroups), Path(args.pubtator), args.seed, args.min_mentions,
              full=args.full, index=args.index, older_mrconso=args.older_mrconso)
        return 0
    if args.command == "run":
        return run_command(args)
    from .analyze import main as analyze_main
    return analyze_main(args.snapshots, args.run_dir, args.seed)


if __name__ == "__main__":
    sys.exit(main())
