import io
import json

import pytest

from eval.debate import llm, prompts
from eval.debate.data import Snapshot
from eval.debate.llm import Caller, Request, ServerDown, iter_log


def cand(cid, label, score):
    return {"id": cid, "label": label, "aliases": [label.lower()], "types": "Disease",
            "definition": f"About {label}.", "score": score}


def mention(mid="d1:0-2", doc="d1", text="MS", expanded=None):
    return {"id": mid, "track": "t", "doc": doc, "text": text, "expanded": expanded,
            "type": "Disease", "context": "MS was confirmed.",
            "cands": [cand("D1", "Multiple Sclerosis", 0.99), cand("D2", "Mitral Stenosis", 0.98)]}


def snap():
    return Snapshot([mention()], [{"doc": "d1", "relations": [["D1", "D2", ["RO"]]]}])


def prompt_for(view):
    s = snap()
    return prompts.answer_prompt(s, s.mentions["d1:0-2"], view)[1]


def test_views_add_the_suggestion_then_the_relations():
    v1, v2, v3 = prompt_for("V1"), prompt_for("V2"), prompt_for("V3")
    assert "Mention type (given): Disease" in v1
    assert "Suggested by the tool" not in v1 and "Graph relations" not in v1
    assert "Suggested by the tool: [1] D1" in v2 and "Graph relations" not in v2
    assert "Suggested by the tool" in v3 and "D1 (Multiple Sclerosis) —[RO]— D2" in v3


def test_other_annotators_are_anonymous():
    s = snap()
    m = s.mentions["d1:0-2"]
    own = {"id": "D1", "rationale": "own reason"}
    _, user, _ = prompts.debate_prompt(s, m, "V1", own, [{"id": "D2", "rationale": "other"}])
    assert "Annotator A: D2 (Mitral Stenosis). Reason: other" in user
    assert "V3" not in user and "Qwen" not in user


def test_judge_sees_one_line_per_answer_and_the_relations():
    s = snap()
    _, user, ids = prompts.judge_prompt(s, s.mentions["d1:0-2"], [
        {"id": "D2", "rationale": "r2"}, {"id": "NIL", "rationale": "r0"}])
    assert user.count("Answer A:") == 1 and "Answer B: NIL" in user
    assert "Graph relations" in user and "vote" not in user.lower()
    assert ids == ["D1", "D2"]


def good(entity="D1"):
    return {"entity_id": entity, "hint": "definition", "confidence_level": "sure",
            "confidence": 0.9, "rationale": "because"}


@pytest.mark.parametrize("change", [
    {"entity_id": "D9"}, {"hint": "external_lookup"}, {"confidence_level": "certain"},
    {"confidence": "high"}])
def test_answers_outside_the_protocol_are_rejected(change):
    with pytest.raises(ValueError):
        prompts.validate({**good(), **change}, ["D1"])


def test_nil_is_accepted_and_confidence_clamped():
    got = prompts.validate({**good("NIL"), "confidence": 4}, ["D1"])
    assert got["id"] == "NIL" and got["confidence"] == 1.0


def request(**kw):
    base = dict(model="m", system="s", user="u", ids=["D1"])
    return Request(**{**base, **kw})


def test_seed_and_temperature_change_the_call_but_meta_does_not():
    assert request(seed=1).key != request(seed=2).key
    assert request(temperature=0.7).key != request().key
    assert request(meta={"stage": "a"}).key == request(meta={"stage": "b"}).key


class Model:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, endpoint, req, timeout):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {"prompt_tokens": 5, "completion_tokens": 2}


def caller(path, model, **kw):
    return Caller(path, {"m": {"base_url": "x"}}, transport=model, concurrency=2, **kw)


def test_an_answered_call_is_not_repeated(tmp_path):
    log = tmp_path / "calls.jsonl"
    model = Model([good()])
    assert caller(log, model).ask_many([request(), request()])[request().key]["id"] == "D1"
    assert caller(log, model).ask_many([request()])[request().key]["id"] == "D1"
    assert model.calls == 1


def test_a_failure_is_logged_not_answered_and_retried_next_run(tmp_path):
    log = tmp_path / "calls.jsonl"
    first = caller(log, Model([RuntimeError("down"), good("D9")]))
    assert first.ask_many([request()]) == {} and first.failed == 1
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [bool(r["error"]) for r in rows] == [True, True]
    assert caller(log, Model([good()])).ask_many([request()])


def test_a_torn_last_line_does_not_lose_later_answers(tmp_path):
    log = tmp_path / "calls.jsonl"
    caller(log, Model([good()])).ask_many([request()])
    with open(log, "a") as f:
        f.write('{"key": "half')
    caller(log, Model([good("NIL")])).ask_many([request(user="other")])
    again = caller(log, Model([]))
    assert len(again.ask_many([request(), request(user="other")])) == 2


def test_a_dead_server_stops_the_run_instead_of_burning_every_call(tmp_path):
    model = Model([RuntimeError("HTTP 500")] * 200)
    c = caller(tmp_path / "c.jsonl", model, give_up_after=6)
    with pytest.raises(ServerDown):
        c.ask_many([request(user=f"u{i}") for i in range(100)])
    assert model.calls < 20                       # at most the few already in flight
    with pytest.raises(ServerDown):
        c.ask_many([request(user="later")])


def test_invalid_answers_and_scattered_failures_do_not_stop_the_run(tmp_path):
    replies = [good("D9")] * 8 + [RuntimeError("x"), good(), RuntimeError("x"), good()] * 2
    c = Caller(tmp_path / "c.jsonl", {"m": {"base_url": "x"}}, transport=Model(replies),
               concurrency=1, give_up_after=3)
    c.ask_many([request(user=f"u{i}") for i in range(8)])


def test_the_log_is_read_one_line_at_a_time(tmp_path):
    log = tmp_path / "c.jsonl"
    log.write_text('{"key": "a"}\nnot json\n{"key": "b"}\n{"torn')
    lines = iter_log(log)
    assert next(lines) == {"key": "a"} and [r["key"] for r in lines] == ["b"]
    assert list(iter_log(tmp_path / "absent")) == []


def test_other_models_are_skipped_not_failed(tmp_path):
    model = Model([])
    c = caller(tmp_path / "c.jsonl", model, only_models={"someone-else"})
    assert c.ask_many([request()]) == {} and c.skipped == 1 and c.failed == 0 and model.calls == 0


def test_a_cut_off_reply_is_the_requests_problem_not_a_dead_server(tmp_path, monkeypatch):
    """A rerun of only the stuck requests fails every time; the server answered each one."""
    body = json.dumps({"choices": [{"message": {}, "finish_reason": "length"}]}).encode()

    class Opener:
        def open(self, *args, **kwargs):
            return io.BytesIO(body)

    monkeypatch.setattr(llm.urllib.request, "build_opener", lambda *a: Opener())
    c = Caller(tmp_path / "c.jsonl", {"m": {"base_url": "http://x"}}, concurrency=1,
               give_up_after=3)
    assert c.ask_many([request(user=f"u{i}") for i in range(8)]) == {}
    assert c.failed == 8
