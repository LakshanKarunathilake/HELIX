"""E5: snapshots, and the V1 runner. Each test guards an error that would silently change what the model saw
or which answers are counted. The runner is run for real against a stub model server."""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from eval.debate.data import Snapshot, read_jsonl
from eval.revision import core, llm_snapshots as ls
from eval.revision.runner import count, single

ROOT = Path(__file__).resolve().parents[1]
QWEN, MEDGEMMA = ls.MODELS["qwen"], ls.MODELS["medgemma"]


def fake_concept(cid):
    return {"id": cid, "label": f"name of {cid}", "aliases": [], "types": "T", "type_names": ["T"], "definition": ""}


def row(rid, cands, doc="d1", text="cold", span="0-4", query=None):
    return {"id": rid, "doc": doc, "span": span, "text": text, "type": "T047", "expanded": None,
            "query": query or text, "gold_old": {"G"}, "gold": {"G"}, "cands": cands}


# -- snapshots --------------------------------------------------------------------------------------------------------

def test_candidates_are_core_top_with_ties_shuffled_before_the_cut():
    cands = [(f"C{i:02d}", 1.0) for i in range(14)] + [("Z", 0.5)]
    r = row("m1", cands)
    got = [c["id"] for c in ls.mention_record("medmentions", r, "cold " * 3, "Disease", fake_concept)["cands"]]
    assert got == [c for c, _ in core.top(r, 10)]
    assert set(got) != {c for c, _ in cands[:10]}          # the shuffle reached past the first ten of the input


def test_record_carries_no_gold_old_ids_or_tie_information():
    rec = ls.mention_record("medmentions", row("m1", [("A", 1.0), ("B", 1.0)]), "cold day", "Disease", fake_concept)
    assert set(rec) == ls.MENTION_KEYS and all(set(c) == ls.CAND_KEYS for c in rec["cands"])
    assert "G" not in json.dumps(rec)


def tiny_snapshot(folder, rows, text="Cold and flu. The cold returned.", dataset="bc5cdr-dis"):
    mentions = [ls.mention_record(dataset, r, text, "Disease", fake_concept) for r in rows]
    ls.write(folder, mentions, {"track": dataset})
    return Snapshot.load(folder)


def test_a_repeated_mention_in_a_document_gives_one_request(tmp_path):
    cands = [("A", 1.0), ("B", 1.0), ("C", 0.9)]
    snap = tiny_snapshot(tmp_path / "s", [row("m1", cands, span="0-4"), row("m2", cands, span="19-23"),
                                           row("m3", cands, doc="d2", span="0-4")])
    keys = ls.requests(snap, QWEN)
    assert keys["m1"] == keys["m2"] != keys["m3"]       # same document: one request; another document: its own


@pytest.mark.skipif(not (ls.SNAPS / "bc5cdr-dis.dev/mentions.jsonl").exists(), reason="snapshots not built")
def test_built_snapshots_hold_core_top_and_nothing_else():
    for ds in ls.ORDER:
        for sp in ls.SPLITS:
            by_id = {m["id"]: m for m in read_jsonl(ls.SNAPS / f"{ds}.{sp}" / "mentions.jsonl")}
            rows = core.load(ds, sp)
            assert set(by_id) == {r["id"] for r in rows}
            for r in rows:
                assert [(c["id"], c["score"]) for c in by_id[r["id"]]["cands"]] == [(c, s) for c, s in core.top(r, 10)]
            assert not any(ls.GOLD_KEY.search(line) for line in open(ls.SNAPS / f"{ds}.{sp}" / "mentions.jsonl", "rb"))
        dev = {m["id"]: m for m in read_jsonl(ls.SNAPS / f"{ds}.dev" / "mentions.jsonl")}
        trial = read_jsonl(ls.SNAPS / "trial" / f"{ds}.dev" / "mentions.jsonl")
        assert len(trial) >= ls.TRIAL[ds] and all(dev[m["id"]] == m for m in trial)
        assert {m["id"] for m in trial} == {i for i, m in dev.items() if m["doc"] in {t["doc"] for t in trial}}


# -- a stub model server ----------------------------------------------------------------------------------------------

STUB = r'''
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, model, state = int(sys.argv[1]), sys.argv[2], sys.argv[3]   # state: folder for the counters
lock = threading.Lock()

def bump(name, key):
    with lock:
        path = os.path.join(state, name)
        seen = json.load(open(path)) if os.path.exists(path) else {}
        seen[key] = seen.get(key, 0) + 1
        json.dump(seen, open(path, "w"))
        return seen[key]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path.endswith("/health"): return self.send(200, {})
        self.send(200, {"data": [{"id": model, "root": model, "max_model_len": 32768}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if os.path.exists(os.path.join(state, "delay")):
            time.sleep(float(open(os.path.join(state, "delay")).read()))
        schema = body["tools"][0]["function"]["parameters"]
        if "m1" in schema["properties"]:                       # the schema probe of jsonrun.py
            return self.send(200, {"choices": [{"message": {"content": json.dumps({"m1": schema["properties"]["m1"]["enum"][0]})}}]})
        user = body["messages"][1]["content"]
        mention = user.split("\n")[0]
        n = bump("asked", mention)
        crash = os.path.join(state, "crash-after")
        if os.path.exists(crash) and sum(json.load(open(os.path.join(state, "answered"))).values() if os.path.exists(os.path.join(state, "answered")) else [0]) >= int(open(crash).read()):
            with lock:                                         # not while a counter file is half written
                os.remove(crash); os._exit(1)                  # the server dies in the middle of the run
        if "ERRONCE" in mention and n == 1:
            return self.send(500, {"error": "busy"})
        if "BADID" in mention and n == 1:
            args = {"entity_id": "NOT-A-CANDIDATE"}
        elif "CUTOFF" in mention:
            return self.send(200, {"choices": [{"message": {"content": "{\"rationale\": \"and so on", "tool_calls": []},
                                                "finish_reason": "length"}]})
        else:
            ids = schema["properties"]["entity_id"]["enum"]
            args = {"entity_id": ids[0], "hint": "name_match", "confidence_level": "sure", "confidence": 0.9,
                    "rationale": "Same name."}
        bump("answered", mention) if "entity_id" in args and args["entity_id"] != "NOT-A-CANDIDATE" else None
        text = json.dumps(args)
        if "structured_outputs" in body:
            return self.send(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        self.send(200, {"choices": [{"message": {"tool_calls": [{"function": {"name": "record_answer", "arguments": text}}]},
                                     "finish_reason": "tool_calls"}]})

ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_stub(path, port, model, state):
    proc = subprocess.Popen([sys.executable, str(path), str(port), model, str(state)])
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return proc
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("stub did not start")


TEXTS = ["flu", "cold ERRONCE", "fever BADID", "cough", "rash", "pain", "ache", "chill", "sore CUTOFF", "itch"]


def stub_rows(texts=TEXTS):
    out = []
    for i, t in enumerate(texts):
        cands = [(f"D{i}a", 1.0), (f"D{i}b", 0.8)]
        out.append(row(f"bc5cdr-dis:d{i % 3}:{i}-{i + 1}", cands, doc=f"d{i % 3}", text=t, span=f"{i}-{i + 1}"))
    out.append(row("bc5cdr-dis:d0:50-54", [("D0a", 1.0), ("D0b", 0.8)], doc="d0", text="flu", span="50-54"))  # repeat
    out.append(row("bc5cdr-dis:d1:60-64", [], doc="d1", text="none", span="60-64"))                          # empty list
    return out


def run_single(snap, run, port, model=QWEN, *extra):
    return single.main(["--snapshots", str(snap), "--run-dir", str(run), "--model", model,
                        "--base-url", f"http://127.0.0.1:{port}/v1", "--concurrency", "3", "--timeout", "5",
                        "--give-up-after", "3", "--server-note", "stub", "--code-version", "test", *extra])


def test_runner_finishes_resumes_after_a_crash_and_counts(tmp_path):
    stub, state, port = tmp_path / "stub.py", tmp_path / "state", free_port()
    stub.write_text(STUB)
    state.mkdir()
    snap = tmp_path / "snaps" / "bc5cdr-dis.dev"
    tiny_snapshot(snap, stub_rows())
    (state / "crash-after").write_text("4")
    server = start_stub(stub, port, QWEN, state)
    try:
        first = run_single(snap, tmp_path / "run", port)
        server.wait(10)                                       # it died after four answers
        assert first in (single.SERVER_DOWN, single.CALLS_FAILED)
        server = start_stub(stub, port, QWEN, state)          # "docker restart"
        assert run_single(snap, tmp_path / "run", port) == single.CALLS_FAILED     # the cut-off one never answers
        assert run_single(snap, tmp_path / "run", port) == single.CALLS_FAILED
        with pytest.raises(SystemExit):                       # a resume with other settings is refused
            single.main(["--snapshots", str(snap), "--run-dir", str(tmp_path / "run"), "--model", QWEN,
                         "--base-url", f"http://127.0.0.1:{port}/v1", "--server-note", "other"])
    finally:
        server.kill()
    got = count.count(snap, tmp_path / "run" / snap.name, QWEN)
    assert got == {"mentions": 12, "requests": 10, "answered": 9, "never_answered": 1, "decided": 11,
                   "mentions_without_answer": 1, "outside_list": 0, "unknown_mentions": 0}
    made = {d["id"]: d for d in read_jsonl(tmp_path / "run" / snap.name / "decisions.jsonl")}
    assert made["bc5cdr-dis:d0:50-54"]["calls"] == made["bc5cdr-dis:d0:0-1"]["calls"]       # repeat: one call
    assert made["bc5cdr-dis:d1:60-64"] == {"id": "bc5cdr-dis:d1:60-64", "method": "single:V1", "answer": "NIL",
                                           "basis": "single", "confidence": 0.0, "calls": []}
    assert {d["method"] for d in made.values()} == {"single:V1"}
    # an independent recount straight from the log
    log = [json.loads(line) for line in open(tmp_path / "run" / snap.name / "calls.jsonl")]
    assert len({r["key"] for r in log if r["answer"]}) == 9
    done = set()
    for r in log:                                             # no duplicate work: a logged answer is never asked again
        assert r["key"] not in done
        if r["answer"]:
            done.add(r["key"])
    assert sum("CUTOFF" in r["user"] and "UnusableReply" in (r["error"] or "") for r in log) >= 2
    assert count.main(["--run-dir", str(tmp_path / "run"), "--model", QWEN, "--snapshots", str(snap), "--trial"]) == 1


def test_schema_enforced_runner_and_reuse_of_the_trial(tmp_path):
    stub, state, port = tmp_path / "stub.py", tmp_path / "state", free_port()
    stub.write_text(STUB)
    state.mkdir()
    rows = stub_rows([t for t in TEXTS if "CUTOFF" not in t])
    trial, full = tmp_path / "trial" / "bc5cdr-dis.dev", tmp_path / "full" / "bc5cdr-dis.dev"
    tiny_snapshot(trial, rows[:4])
    tiny_snapshot(full, rows)
    server = start_stub(stub, port, MEDGEMMA, state)
    try:
        assert run_single(trial, tmp_path / "T", port, MEDGEMMA, "--schema") == 0
        asked = json.loads((state / "asked").read_text())
        assert run_single(full, tmp_path / "A", port, MEDGEMMA, "--schema", "--reuse", str(tmp_path / "T")) == 0
    finally:
        server.kill()
    again = json.loads((state / "asked").read_text())
    assert all(again[m] == n for m, n in asked.items())       # nothing of the trial was asked again
    assert count.main(["--run-dir", str(tmp_path / "A"), "--model", MEDGEMMA, "--snapshots", str(full), "--trial"]) == 0
    assert json.loads((tmp_path / "A" / full.name / "manifest.json").read_text())["transport"].startswith("schema")
