import json

import pytest

from eval.debate.data import Snapshot
from eval.debate.llm import Caller
from eval.debate.pipeline import (Agent, Pipeline, Team, default_teams, run, teams_from_config,
                                  teams_to_config, vote)


def cand(cid, score):
    return {"id": cid, "label": f"label {cid}", "aliases": [], "types": "", "definition": "",
            "score": score}


def mention(mid, doc, text, ids, expanded=None):
    return {"id": mid, "track": "t", "doc": doc, "text": text, "expanded": expanded,
            "type": "Disease", "context": f"context of {doc}",
            "cands": [cand(c, 1.0 - i / 100) for i, c in enumerate(ids)]}


def snapshot():
    mentions = [mention("a", "d", "alpha", ["A1", "A2"]),
                mention("b", "d", "beta", ["B1", "B2"]),
                mention("a2", "d", "Alpha", ["A1", "A2"])]       # a repeat of "alpha"
    docs = [{"doc": "d", "relations": [["A2", "B1", ["RO"]], ["A1", "A2", ["RO"]]]}]
    return Snapshot(mentions, docs)


class Script:
    """Answers by rule(meta) and records every prompt it was sent."""

    def __init__(self, rule):
        self.rule, self.seen = rule, []

    def __call__(self, endpoint, request, timeout):
        self.seen.append(request)
        choice = self.rule(request.meta)
        if choice is None:
            raise RuntimeError("model down")
        return {"entity_id": choice, "hint": "definition", "confidence_level": "sure",
                "confidence": 0.8, "rationale": f"{choice} by {request.meta['agent']}"}, {}


def pipeline(tmp_path, rule, snap=None):
    script = Script(rule)
    caller = Caller(tmp_path / "calls.jsonl", {"m": {}}, transport=script, concurrency=4)
    return Pipeline(snap or snapshot(), caller, seed=1), script


TEAM = Team("same-views", tuple(Agent(v, "m", v) for v in ("V1", "V2", "V3")), "m")


def first(meta):
    return {"a": "A1", "b": "B1", "a2": "A1"}[meta["mention"]]


def split_on_a(meta):
    if meta["stage"] == "answer" and meta["agent"] == "V3" and meta["mention"] == "a":
        return "A2"
    return first(meta)


def test_agreement_needs_no_debate(tmp_path):
    p, script = pipeline(tmp_path, first)
    answers = {a.name: p.answers(a) for a in TEAM.agents}
    got = p.team_debate(TEAM, answers)
    assert got["a"]["basis"] == "agreed" and got["a"]["id"] == "A1"
    assert not [r for r in script.seen if r.meta["stage"] != "answer"]


def test_debate_ends_when_the_team_agrees(tmp_path):
    p, script = pipeline(tmp_path, split_on_a)
    got = p.team_debate(TEAM, {a.name: p.answers(a) for a in TEAM.agents})
    assert got["a"]["basis"] == "debate" and got["a"]["id"] == "A1"
    assert got["a"]["trace"]["start"]["V3"] == "A2" and len(got["a"]["trace"]["rounds"]) == 1
    assert len(got["a"]["calls"]) == 6                     # 3 answers + 3 debate replies


def stubborn(meta):
    if meta["agent"] == "V3" and meta["mention"] == "a":
        return "A2"
    if meta["agent"] == "judge":
        return "NIL"
    return first(meta)


def test_a_split_after_two_rounds_goes_to_the_judge(tmp_path):
    p, script = pipeline(tmp_path, stubborn)
    got = p.team_debate(TEAM, {a.name: p.answers(a) for a in TEAM.agents})
    assert got["a"]["basis"] == "judge_override" and got["a"]["id"] == "NIL"
    assert len(got["a"]["trace"]["rounds"]) == 2 and got["a"]["trace"]["judge"] == "NIL"
    judge = [r for r in script.seen if r.meta["agent"] == "judge"][0]
    assert judge.user.count("Reason given:") == 2          # one per distinct answer


def test_a_missing_reply_gives_no_decision(tmp_path):
    def rule(meta):
        if meta["stage"] == "debate" and meta["agent"] == "V2":
            return None
        return split_on_a(meta)

    p, _ = pipeline(tmp_path, rule)
    got = p.team_debate(TEAM, {a.name: p.answers(a) for a in TEAM.agents})
    assert "a" not in got and "b" in got


def test_graph_step_asks_only_where_other_picks_are_related(tmp_path):
    def rule(meta):
        return "A2" if meta["stage"] == "graph" and meta["mention"] == "a" else first(meta)

    p, script = pipeline(tmp_path, rule)
    agent = TEAM.agents[0]
    got = p.graph_step(agent, p.answers(agent))
    reviewed = {r.meta["mention"] for r in script.seen if r.meta["stage"] == "graph"}
    assert reviewed == {"a", "a2"}                         # B1 relates to A2; nothing to B2
    assert got["a"]["id"] == "A2" and got["a"]["before"] == "A1" and len(got["a"]["calls"]) == 2
    assert got["b"]["id"] == "B1" and "before" not in got["b"]


def test_a_repeat_of_the_same_text_never_anchors(tmp_path):
    p, _ = pipeline(tmp_path, first)
    lines = p.links("a", {"a": "A1", "b": "B2", "a2": "A2"}, "your answer")
    assert lines == []                                     # only a2 would relate to A1


def test_a_document_with_a_missing_answer_is_not_graph_reviewed(tmp_path):
    p, _ = pipeline(tmp_path, lambda m: None if m["mention"] == "b" else first(m))
    agent = TEAM.agents[0]
    assert p.graph_step(agent, p.answers(agent)) == {}


def answer(i):
    return {"id": i, "confidence": 0.5, "rationale": "", "calls": [i]}


def test_vote_ties_follow_search_rank_with_nil_last():
    m = snapshot().mentions["a"]
    assert vote(m, [answer("A2"), answer("A1"), answer("NIL")])["id"] == "A1"
    assert vote(m, [answer("NIL"), answer("A2")])["id"] == "A2"
    assert vote(m, [answer("A2"), answer("A2"), answer("A1")])["id"] == "A2"


def test_equal_calls_vote_uses_an_odd_number_of_seeded_samples(tmp_path):
    p, script = pipeline(tmp_path, first)
    got = p.samples_vote("m", {"a": {"calls": ["1", "2", "3", "4"]}})
    assert got["a"]["id"] == "A1" and len(got["a"]["calls"]) == 5
    assert sorted(r.seed for r in script.seen) == [1, 2, 3, 4, 5]
    assert {r.temperature for r in script.seen} == {0.7}


def test_equal_calls_vote_answers_nil_without_candidates(tmp_path):
    snap = Snapshot([mention("x", "d", "none", [])], [])
    p, script = pipeline(tmp_path, first, snap)
    got = p.samples_vote("m", {"x": {"calls": []}})
    assert got["x"]["id"] == "NIL" and got["x"]["calls"] == [] and not script.seen


def test_seeds_alone_do_not_make_temperature_zero_agents_differ():
    with pytest.raises(ValueError):
        teams_from_config([{"name": "x", "judge": "m", "agents": [
            {"name": "1", "model": "m", "seed": 1}, {"name": "2", "model": "m", "seed": 2}]}])


def test_run_saves_every_method_and_reuses_shared_calls(tmp_path):
    p, script = pipeline(tmp_path, stubborn)
    out = tmp_path / "decisions.jsonl"
    run(p, default_teams("m"), out, report=lambda s: None)
    methods = {json.loads(x)["method"] for x in out.read_text().splitlines()}
    for expected in ("single:V1", "graph:V3", "graph-top1:V2", "same-views:g1:vote",
                     "same-views:g1:judge", "same-views:g1:debate", "same-views:g0:debate",
                     "same-views:g1:samples-vote", "same-samples:g1:debate"):
        assert expected in methods
    assert len(script.seen) == len({r.key for r in script.seen})      # nothing asked twice


def test_teams_must_differ_and_survive_a_round_trip():
    teams = default_teams("m")
    assert teams_from_config(teams_to_config(teams)) == teams
    clone = [{"name": "x", "judge": "m", "agents": [{"name": "1", "model": "m"},
                                                    {"name": "2", "model": "m"}]}]
    with pytest.raises(ValueError):
        teams_from_config(clone)
