"""The commands end to end against a local stand-in for the model server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from eval.debate.__main__ import main
from eval.debate.llm import Request, openai_transport
from eval.debate.snapshot import write_snapshot


class Server(BaseHTTPRequestHandler):
    seen: list = []

    served = "m"
    broken = False

    def do_GET(self):
        data = json.dumps({"data": [{"id": Server.served, "root": "r", "max_model_len": 10,
                                     "created": 1}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Server.seen.append((self.path, self.headers.get("Authorization"), body))
        if Server.broken:
            self.send_response(500)
            self.end_headers()
            return
        if self.path.startswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/v1/chat/completions")
            self.end_headers()
            return
        ids = body["tools"][0]["function"]["parameters"]["properties"]["entity_id"]["enum"]
        # views disagree: the agent that sees the graph picks the second candidate
        pick = ids[1] if "Graph relations" in body["messages"][1]["content"] else ids[0]
        answer = {"entity_id": pick, "hint": "definition", "confidence_level": "sure",
                  "confidence": 0.7, "rationale": "stand-in"}
        reply = {"choices": [{"message": {"tool_calls": [
            {"function": {"arguments": json.dumps(answer)}}]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    Server.seen = []
    Server.served = "m"
    Server.broken = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def snapshot(folder, text="alpha"):
    cands = [{"id": c, "label": c, "aliases": [], "types": "", "definition": "", "score": s}
             for c, s in (("A1", 1.0), ("A2", 0.9))]
    mentions = [{"id": f"t:d:{i}", "track": "t", "doc": "d", "text": text, "expanded": None,
                 "type": "Disease", "context": "ctx", "cands": cands} for i in range(1)]
    write_snapshot(folder, mentions, [{"doc": "d", "relations": []}],
                   [{"id": "t:d:0", "gold": ["A1"]}], {"seed": 1})


def test_run_then_analyze(tmp_path, server, capsys):
    snapshot(tmp_path / "t.dev")
    key = tmp_path / "key.env"
    key.write_text("VLLM_API_KEY=secret-key\n")
    args = ["run", "--snapshots", str(tmp_path / "t.dev"), "--run-dir", str(tmp_path / "run"),
            "--model", "m", "--base-url", server + "/v1", "--api-key-file", str(key)]
    assert main(args) == 0
    path, auth, body = Server.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer secret-key"
    assert body["tool_choice"]["function"]["name"] == "record_answer"
    asked = len(Server.seen)
    assert main(args) == 0 and len(Server.seen) == asked       # everything was logged
    assert main(["analyze", "--snapshots", str(tmp_path / "t.dev"),
                 "--run-dir", str(tmp_path / "run")]) == 0
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    methods = report["tracks"]["t"]["methods"]
    # two views pick A1, so the vote is right; the graph-seeing view holds out and the
    # stand-in judge, which also sees the relations, sides with it
    assert methods["same-views:g1:vote"]["acc1"] == 100.0
    assert methods["same-views:g1:debate"]["acc1"] == 0.0
    assert methods["same-views:g1:debate"]["calls_per_mention"] == 7.0
    assert "secret-key" not in "".join(
        p.read_text() for p in (tmp_path / "run").rglob("*") if p.is_file())


def test_a_changed_snapshot_cannot_resume_a_run(tmp_path, server):
    snapshot(tmp_path / "t.dev")
    args = ["run", "--snapshots", str(tmp_path / "t.dev"), "--run-dir", str(tmp_path / "run"),
            "--model", "m", "--base-url", server + "/v1", "--max-steps", "1"]
    assert main(args) == 0
    snapshot(tmp_path / "t.dev", text="changed")
    with pytest.raises(SystemExit, match="snapshot"):
        main(args)


def test_a_partial_run_keeps_earlier_decisions(tmp_path, server):
    snapshot(tmp_path / "t.dev")
    args = ["run", "--snapshots", str(tmp_path / "t.dev"), "--run-dir", str(tmp_path / "run"),
            "--model", "m", "--base-url", server + "/v1"]
    main(args)
    decisions = tmp_path / "run" / "t.dev" / "decisions.jsonl"
    full = decisions.read_text()
    main(args + ["--max-steps", "1"])
    assert decisions.read_text() == full


def test_a_changed_server_note_or_wrong_model_stops_the_run(tmp_path, server):
    snapshot(tmp_path / "t.dev")
    args = ["run", "--snapshots", str(tmp_path / "t.dev"), "--run-dir", str(tmp_path / "run"),
            "--model", "m", "--base-url", server + "/v1", "--max-steps", "1"]
    main(args + ["--server-note", "image A"])
    with pytest.raises(SystemExit, match="server"):
        main(args + ["--server-note", "image B"])
    Server.served = "another"
    with pytest.raises(SystemExit, match="does not serve"):
        main(args + ["--server-note", "image A"])


def test_thinking_is_switched_off_in_every_request(server):
    openai_transport({"base_url": server + "/v1"}, Request("m", "s", "u", ["A", "B"]), timeout=5)
    assert Server.seen[0][2]["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_dead_server_ends_the_run_without_partial_decisions(tmp_path, server):
    snapshot(tmp_path / "t.dev")
    Server.broken = True
    code = main(["run", "--snapshots", str(tmp_path / "t.dev"), "--run-dir", str(tmp_path / "run"),
                 "--model", "m", "--base-url", server + "/v1", "--give-up-after", "2"])
    assert code == 3
    assert not (tmp_path / "run" / "t.dev" / "decisions.jsonl").exists()


def test_a_redirect_is_not_followed(server):
    with pytest.raises(RuntimeError, match="302"):
        openai_transport({"base_url": server + "/moved", "api_key": "k"},
                         Request("m", "s", "u", ["A"]), timeout=5)
    assert len(Server.seen) == 1
