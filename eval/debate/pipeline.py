"""Agents, teams and the stages: answer -> graph step -> debate -> judge.

Every stage is round-synchronous: all of its calls are sent together, so one
model can serve a whole round before another takes over. A mention that lacks
any answer it needs gets no decision; nothing is ever filled in.

An *answer* is {id, hint, level, confidence, rationale, calls: [call keys]}.
A *decision* adds the method name and basis; its calls are every call it rests on.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

from eltool.llm_annotator import NIL

from . import prompts
from .data import Snapshot, independent, read_jsonl, write_jsonl
from .llm import Caller, Request

MAX_LINKS = 30
PRIMARY = "same-views"


@dataclass(frozen=True)
class Agent:
    name: str
    model: str
    view: str = "V1"
    temperature: float = 0.0
    seed: int | None = None


@dataclass(frozen=True)
class Team:
    name: str
    agents: tuple[Agent, ...]
    judge: str                 # model name
    rounds: int = 2


def default_teams(model: str) -> list[Team]:
    return [
        Team("same-views", tuple(Agent(v, model, v) for v in prompts.VIEWS), model),
        Team("same-samples", tuple(Agent(f"s{i}", model, "V3", 0.7, i) for i in (1, 2, 3)), model),
    ]


def teams_from_config(config: list[dict]) -> list[Team]:
    teams = [Team(t["name"], tuple(Agent(**a) for a in t["agents"]), t["judge"],
                  t.get("rounds", 2)) for t in config]
    for team in teams:
        # at temperature 0 a seed changes nothing, so it cannot tell two agents apart
        seen = {(a.model, a.view, a.temperature, a.seed if a.temperature else None)
                for a in team.agents}
        if len(seen) != len(team.agents):
            raise ValueError(f"team {team.name!r}: agents must differ in model, view or sampling")
        if len({a.name for a in team.agents}) != len(team.agents):
            raise ValueError(f"team {team.name!r}: agent names must differ")
    return teams


def teams_to_config(teams: list[Team]) -> list[dict]:
    return [{**asdict(t), "agents": [asdict(a) for a in t.agents]} for t in teams]


def search_rank(mention: dict, entity_id: str) -> int:
    """Position in the search list; NIL and unknown ids rank last."""
    return next((i for i, c in enumerate(mention["cands"]) if c["id"] == entity_id),
                len(mention["cands"]) + (1 if entity_id == NIL else 0))


def vote(mention: dict, answers: list[dict]) -> dict:
    """Most frequent id; ties go to the id search ranked highest, NIL last."""
    count: dict[str, int] = {}
    for a in answers:
        count[a["id"]] = count.get(a["id"], 0) + 1
    winner = min(count, key=lambda i: (-count[i], search_rank(mention, i)))
    holders = [a for a in answers if a["id"] == winner]
    return {"id": winner,
            "confidence": sum(a["confidence"] for a in holders) / len(holders),
            "rationale": holders[0]["rationale"],
            "calls": _calls(*answers), "basis": "vote"}


def _calls(*answers: dict) -> list[str]:
    return list(dict.fromkeys(k for a in answers for k in a["calls"]))


class Pipeline:
    def __init__(self, snapshot: Snapshot, caller: Caller, seed: int):
        self.snap = snapshot
        self.caller = caller
        self.seed = seed

    # -- one batch of calls -------------------------------------------------------

    def _ask(self, wanted: dict) -> dict:
        """{name: Request} -> {name: answer with its call key} for the answered ones."""
        got = self.caller.ask_many(list(wanted.values()))
        return {name: {**got[r.key], "calls": [r.key]}
                for name, r in wanted.items() if r.key in got}

    def _request(self, agent: Agent, mention: dict, prompt, stage: str, **meta) -> Request:
        system, user, ids = prompt
        return Request(agent.model, system, user, ids, agent.temperature, agent.seed,
                       {"stage": stage, "mention": mention["id"], "agent": agent.name,
                        "view": agent.view, **meta})

    def _shuffled(self, items: list, *salt) -> list:
        out = list(items)
        random.Random("|".join(str(x) for x in (self.seed, *salt))).shuffle(out)
        return out

    # -- stage 1 ----------------------------------------------------------------

    def answers(self, agent: Agent) -> dict[str, dict]:
        wanted = {}
        for mid in self.snap.order:
            m = self.snap.mentions[mid]
            if m["cands"]:
                wanted[mid] = self._request(
                    agent, m, prompts.answer_prompt(self.snap, m, agent.view), "answer")
        out = self._ask(wanted)
        for mid in self.snap.order:                   # nothing to choose from: NIL, no call
            if not self.snap.mentions[mid]["cands"]:
                out[mid] = {"id": NIL, "confidence": 0.0, "rationale": "No candidates.",
                            "hint": "guess", "level": "unsure", "calls": []}
        return out

    # -- stage 2 ----------------------------------------------------------------

    def links(self, mid: str, picks: dict[str, str], whose: str) -> list[str]:
        """Relations between this mention's candidates and the picks for other mentions."""
        m = self.snap.mentions[mid]
        lines: dict[tuple[str, str], str] = {}
        for other_id in self.snap.by_doc[m["doc"]]:
            other = self.snap.mentions[other_id]
            pick = picks.get(other_id)
            if other_id == mid or not pick or pick == NIL or not independent(m, other):
                continue
            label = next((c["label"] for c in other["cands"] if c["id"] == pick), pick)
            for c in m["cands"]:
                codes = self.snap.relation(m["doc"], c["id"], pick)
                if codes and (c["id"], pick) not in lines:
                    lines[(c["id"], pick)] = (
                        f"{c['id']} ({c['label']}) —[{', '.join(codes)}]— {pick} ({label}), "
                        f"{whose} for \"{other['text']}\"")
        return list(lines.values())[:MAX_LINKS]

    def graph_step(self, agent: Agent, base: dict[str, dict], anchors: str = "picks") -> dict:
        """Revise ``base`` answers using relations to the document's other picks.

        ``anchors``: "picks" (the agent's own answers) or "top1" (the search's first
        results). A document is reviewed only when all its mentions were answered,
        so a rerun after failures builds the same prompts.
        """
        wanted, out = {}, {}
        for doc, mids in self.snap.by_doc.items():
            if any(mid not in base for mid in mids):
                continue
            if anchors == "picks":
                picks, whose = {mid: base[mid]["id"] for mid in mids}, "your answer"
            else:
                picks = {mid: (self.snap.mentions[mid]["cands"] or [{"id": NIL}])[0]["id"]
                         for mid in mids}
                whose = "the search engine's first result"
            for mid in mids:
                lines = self.links(mid, picks, whose)
                if not lines:
                    out[mid] = base[mid]
                    continue
                m = self.snap.mentions[mid]
                wanted[mid] = self._request(
                    agent, m, prompts.graph_prompt(self.snap, m, agent.view, base[mid], lines),
                    "graph", anchors=anchors)
        for mid, answer in self._ask(wanted).items():
            out[mid] = {**answer, "calls": _calls(base[mid], answer), "reviewed": True,
                        "before": base[mid]["id"]}
        return out

    # -- team methods ------------------------------------------------------------

    def _complete(self, team: Team, answers: dict[str, dict]) -> list[str]:
        return [mid for mid in self.snap.order
                if all(mid in answers[a.name] for a in team.agents)]

    def team_vote(self, team: Team, answers: dict) -> dict[str, dict]:
        out = {}
        for mid in self._complete(team, answers):
            mine = [answers[a.name][mid] for a in team.agents]
            out[mid] = vote(self.snap.mentions[mid], mine)
        return out

    def _judge(self, team: Team, disputed: dict[str, list[dict]], stage: str) -> dict:
        """{mid: final answers of the agents} -> {mid: judge answer}."""
        wanted = {}
        for mid, mine in disputed.items():
            m = self.snap.mentions[mid]
            by_id: dict[str, list[str]] = {}
            for a in mine:
                by_id.setdefault(a["id"], []).append(a["rationale"])
            positions = [{"id": i, "rationale": self._shuffled(reasons, mid, "reason", i)[0]}
                         for i, reasons in sorted(by_id.items())]
            positions = self._shuffled(positions, mid, "judge")
            judge = Agent("judge", team.judge, "V1")
            wanted[mid] = self._request(judge, m, prompts.judge_prompt(self.snap, m, positions),
                                        stage, team=team.name)
        return self._ask(wanted)

    @staticmethod
    def _judged(mine: list[dict], ruling: dict, history: list[dict]) -> dict:
        proposed = ruling["id"] in {a["id"] for a in mine}
        return {**ruling, "calls": _calls(*history, ruling),
                "basis": "judge_proposed" if proposed else "judge_override"}

    @staticmethod
    def _unanimous(mine: list[dict], history: list[dict], basis: str) -> dict:
        return {"id": mine[0]["id"], "rationale": mine[0]["rationale"], "basis": basis,
                "confidence": sum(a["confidence"] for a in mine) / len(mine),
                "calls": _calls(*history)}

    def team_judge(self, team: Team, answers: dict) -> dict[str, dict]:
        """The judge over the starting answers, without debate."""
        out, disputed = {}, {}
        for mid in self._complete(team, answers):
            mine = [answers[a.name][mid] for a in team.agents]
            if len({a["id"] for a in mine}) == 1:
                out[mid] = self._unanimous(mine, mine, "agreed")
            else:
                disputed[mid] = mine
        for mid, ruling in self._judge(team, disputed, "judge").items():
            out[mid] = self._judged(disputed[mid], ruling, disputed[mid])
        return out

    def team_debate(self, team: Team, answers: dict) -> dict[str, dict]:
        out: dict[str, dict] = {}
        current: dict[str, dict[str, dict]] = {}
        history: dict[str, list[dict]] = {}
        trace: dict[str, dict] = {}
        for mid in self._complete(team, answers):
            mine = {a.name: answers[a.name][mid] for a in team.agents}
            trace[mid] = {"start": {n: a["id"] for n, a in mine.items()}, "rounds": []}
            history[mid] = list(mine.values())
            if len({a["id"] for a in mine.values()}) == 1:
                out[mid] = {**self._unanimous(history[mid], history[mid], "agreed"),
                            "trace": trace[mid]}
            else:
                current[mid] = mine
        for round_no in range(1, team.rounds + 1):
            wanted = {}
            for mid, mine in current.items():
                m = self.snap.mentions[mid]
                for agent in team.agents:
                    others = self._shuffled(
                        [a for n, a in mine.items() if n != agent.name],
                        mid, team.name, round_no, agent.name)
                    prompt = prompts.debate_prompt(self.snap, m, agent.view, mine[agent.name],
                                                   others)
                    wanted[(mid, agent.name)] = self._request(
                        agent, m, prompt, "debate", team=team.name, round=round_no)
            replies = self._ask(wanted)
            still: dict[str, dict[str, dict]] = {}
            for mid in current:
                if any((mid, a.name) not in replies for a in team.agents):
                    continue                          # a missing reply: no decision
                mine = {a.name: replies[(mid, a.name)] for a in team.agents}
                history[mid] += list(mine.values())
                trace[mid]["rounds"].append({n: a["id"] for n, a in mine.items()})
                if len({a["id"] for a in mine.values()}) == 1:
                    out[mid] = {**self._unanimous(list(mine.values()), history[mid], "debate"),
                                "trace": trace[mid]}
                else:
                    still[mid] = mine
            current = still
        disputed = {mid: list(mine.values()) for mid, mine in current.items()}
        for mid, ruling in self._judge(team, disputed, "judge").items():
            trace[mid]["judge"] = ruling["id"]
            out[mid] = {**self._judged(disputed[mid], ruling, history[mid]), "trace": trace[mid]}
        return out

    def samples_vote(self, model: str, spent: dict[str, dict]) -> dict[str, dict]:
        """Majority of as many sampled V3 answers as ``spent`` used calls (made odd)."""
        wanted, size = {}, {}
        empty = {}
        for mid, decision in spent.items():
            m = self.snap.mentions[mid]
            if not m["cands"]:                        # NIL like every other method
                empty[mid] = {"id": NIL, "confidence": 0.0, "rationale": "No candidates.",
                              "calls": [], "basis": "vote"}
                continue
            n = len(decision["calls"])
            size[mid] = n if n % 2 else n + 1
            prompt = prompts.answer_prompt(self.snap, m, "V3")
            for i in range(1, size[mid] + 1):
                agent = Agent(f"s{i}", model, "V3", 0.7, i)
                wanted[(mid, i)] = self._request(agent, m, prompt, "answer")
        replies = self._ask(wanted)
        out = dict(empty)
        for mid, n in size.items():
            if all((mid, i) in replies for i in range(1, n + 1)):
                out[mid] = vote(self.snap.mentions[mid], [replies[(mid, i)] for i in range(1, n + 1)])
        return out


def run(pipeline: Pipeline, teams: list[Team], decisions_path, *, report=print) -> None:
    """All comparisons, in the design's priority order, saved after every step."""
    for _ in steps(pipeline, teams, decisions_path, report=report):
        pass


def steps(pipeline: Pipeline, teams: list[Team], decisions_path, *, report=print):
    """The same as a generator: it yields a step's name once its decisions are saved,
    so several tracks can finish each step before any starts the next."""
    # A partial run keeps what earlier runs decided; a method computed again is replaced.
    decisions: dict[tuple[str, str], dict] = {
        (d["id"], d["method"]): d
        for d in (read_jsonl(decisions_path) if Path(decisions_path).exists() else [])}

    def keep(method: str, got: dict[str, dict]) -> None:
        for key in [k for k in decisions if k[1] == method]:
            del decisions[key]
        for mid, d in got.items():
            record = {"id": mid, "method": method, "answer": d["id"],
                      "basis": d.get("basis", "single"), "confidence": d["confidence"],
                      "calls": d["calls"]}
            for extra in ("trace", "before"):
                if extra in d:
                    record[extra] = d[extra]
            decisions[(mid, method)] = record

    def save(step: str) -> str:
        write_jsonl(decisions_path, [decisions[k] for k in sorted(decisions)])
        report(f"{step}: {len(decisions)} decisions saved, {pipeline.caller.failed} failed calls, "
               f"{pipeline.caller.skipped} skipped")
        return step

    def team_methods(team: Team, answers: dict, graph: str) -> dict:
        keep(f"{team.name}:{graph}:vote", pipeline.team_vote(team, answers))
        keep(f"{team.name}:{graph}:judge", pipeline.team_judge(team, answers))
        debated = pipeline.team_debate(team, answers)
        keep(f"{team.name}:{graph}:debate", debated)
        return debated

    def prepare(team: Team):
        start = {a.name: pipeline.answers(a) for a in team.agents}
        graphed = {a.name: pipeline.graph_step(a, start[a.name]) for a in team.agents}
        return start, graphed

    ordered = sorted(teams, key=lambda t: t.name != PRIMARY)    # the primary team first
    first = ordered[0]
    start, graphed = prepare(first)
    for a in first.agents:
        keep(f"single:{a.name}", start[a.name])
        keep(f"graph:{a.name}", graphed[a.name])
    debated = team_methods(first, graphed, "g1")
    yield save(f"{first.name} with graph step (primary)")

    team_methods(first, start, "g0")
    yield save(f"{first.name} without graph step")

    keep(f"{first.name}:g1:samples-vote", pipeline.samples_vote(first.judge, debated))
    yield save("equal-calls sample vote")

    def other_team(team: Team):
        s, g = prepare(team)
        team_methods(team, g, "g1")
        team_methods(team, s, "g0")
        yield save(team.name)

    # design order: same-samples, then the anchor variant, then any other (mixed) team
    for team in ordered[1:]:
        if team.name == "same-samples":
            yield from other_team(team)

    for a in first.agents:
        keep(f"graph-top1:{a.name}", pipeline.graph_step(a, start[a.name], anchors="top1"))
    yield save("graph step with search-top-1 anchors")

    for team in ordered[1:]:
        if team.name != "same-samples":
            yield from other_team(team)
