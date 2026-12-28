import json

import pytest

from eval.debate import prompts, relexp
from eval.debate.data import Snapshot
from eval.debate.llm import Caller, Request


def cand(cid, score=0.9):
    return {"id": cid, "label": f"label {cid}", "aliases": [], "types": "Disease",
            "definition": "", "score": score}


def mention(mid, text, ids, doc="d"):
    return {"id": mid, "track": "t", "doc": doc, "text": text, "expanded": None,
            "type": "Disease", "context": "alpha and beta.", "cands": [cand(c) for c in ids]}


MENTIONS = [mention("a", "alpha", ["A1", "A2"]), mention("b", "beta", ["B1", "B2"]),
            mention("a2", "Alpha", ["A1", "A2"])]
LINKS = [["A1", "B1", ["may treat"], ["RO"]], ["B1", "A1", ["may be treated by"], ["RO"]]]


def evidence(added=None):
    snap = Snapshot(MENTIONS, [{"doc": "d", "relations": []}])
    return relexp.Evidence(snap, [{"doc": "d", "links": LINKS}], added or {}, {"X1": cand("X1", 0)})


PICKS = {"a": "A2", "b": "B1", "a2": "A1"}


def user(arm, mid="a", ev=None, picks=PICKS):
    return relexp.arm_prompt(ev or evidence(), ev_m(ev, mid), arm, picks, seed=1)


def ev_m(ev, mid):
    return (ev or evidence()).snap.mentions[mid]


def test_none_is_the_v1_prompt_byte_for_byte():
    ev = evidence()
    assert user("none") == prompts.answer_prompt(ev.snap, ev.snap.mentions["a"], "V1")


def test_named_links_sit_under_their_candidate_with_direction():
    system, text, ids = user("named")
    a1 = text.split("[1] A1")[1].split("[2] A2")[0]
    assert "this candidate → may treat → B1 label B1 ('beta')" in a1
    assert "links:" not in text.split("[2] A2")[1]
    assert "A link is evidence, not proof" in system and ids == ["A1", "A2"]


def test_a_repeat_of_the_same_text_is_never_an_anchor():
    picks = {"a": "A1", "b": "B2", "a2": "B1"}          # only the repeat "Alpha" picks B1
    assert user("named", picks=picks) is None


def test_coded_shows_the_same_links_as_codes():
    _, text, _ = user("coded")
    assert "this candidate —[RO]— B1 label B1 ('beta')" in text and "may treat" not in text


def test_shuffled_moves_the_block_to_another_candidate():
    _, text, _ = user("shuffled")
    head, tail = text.split("[2] A2")
    assert "may treat" in tail and "may treat" not in head


def test_added_candidates_come_from_the_picks_of_other_mentions():
    ev = evidence({"a": {"B1": [["X1", 0.7]], "A1": [["Z9", 0.99]]}})
    _, text, ids = relexp.arm_prompt(ev, ev.snap.mentions["a"], "named+added", PICKS, seed=1)
    assert ids == ["A1", "A2", "X1"] and "[3] X1" in text and "Z9" not in text


def test_document_prompt_asks_once_per_distinct_text():
    ev = evidence()
    parts = relexp.document_parts(ev, "d")
    assert len(parts) == 1
    part = parts[0]
    assert part.mentions == {"m1": ["a", "a2"], "m2": ["b"]}
    assert part.schema["properties"]["m1"]["enum"] == ["A1", "A2", "NIL"]
    assert part.user.count("[A1]") == 1 and "A1 → may treat → B1" in part.user


def test_document_answers_outside_the_candidates_are_rejected():
    part = relexp.document_parts(evidence(), "d")[0]
    assert part.validate({"m1": "A1", "m2": "NIL"}) == {"picks": {"m1": "A1", "m2": "NIL"}}
    with pytest.raises(ValueError):
        part.validate({"m1": "B1", "m2": "NIL"})
    with pytest.raises(ValueError):
        part.validate({"m1": "A1"})


class Script:
    def __init__(self):
        self.seen = []

    def __call__(self, endpoint, request, timeout):
        self.seen.append(request)
        if request.meta["stage"] == "document":
            return {k: v["enum"][0] for k, v in request.tool_schema["properties"].items()}, {}
        return {"entity_id": {"a": "A1", "b": "B1", "a2": "A1"}[request.meta["mention"]],
                "hint": "definition", "confidence_level": "sure", "confidence": 0.8,
                "rationale": "r"}, {}


def test_a_run_reuses_the_none_answer_where_there_is_nothing_to_show(tmp_path):
    script = Script()
    caller = Caller(tmp_path / "calls.jsonl", {"m": {}}, transport=script)
    got = relexp.run_arms(evidence(), caller, "m", ["named", "document"], tmp_path / "d.jsonl", 1)
    assert got == 0
    rows = [json.loads(x) for x in open(tmp_path / "d.jsonl")]
    by = {(r["method"], r["id"]): r for r in rows}
    assert {m for m, _ in by} == {"none", "named", "document"} and len(rows) == 9
    assert by[("document", "a2")]["answer"] == "A1"
    asked = [r for r in script.seen if r.meta.get("arm") == "named"]
    assert {r.meta["mention"] for r in asked} == {"a", "b", "a2"}   # all three have a link


def test_old_requests_keep_their_cache_key():
    import hashlib

    from eval.debate import llm
    r = Request("m", "s", "u", ["D1"])
    body = ["m", "s", "u", ["D1"], 0.0, None, llm.MAX_TOKENS, llm.TOOL, llm.TOOL_DESCRIPTION,
            prompts.schema(["D1"]), llm.EXTRA_BODY]
    assert r.key == hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()


def test_an_mrrel_row_reads_from_the_second_concept_to_the_first():
    from eval.debate import relsnap

    rows = ["C1|A|CUI|RO|C2|A|CUI|may_treat|R|", "C2|A|CUI|PAR|C1|A|CUI||R|",
            "C1|A|CUI|SIB|C2|A|CUI||R|"]
    got = relsnap.read_links(rows, {"C1", "C2"})
    assert got == {("C2", "C1"): {("may treat", "RO")}, ("C1", "C2"): {("is parent of", "PAR")}}
    links = relsnap.concept_links(["D1", "D2"], {"D1": {"C1"}, "D2": {"C2"}}.get, got)
    assert links == [["D1", "D2", ["is parent of"], ["PAR"]], ["D2", "D1", ["may treat"], ["RO"]]]
