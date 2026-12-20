"""The rotated study design: every block under every condition, once per annotator slot."""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd
import pytest

from eval.build_study_sessions import (
    condition_order, main, rotation_plan, study_session_config,
)

CONDS = ["C1", "C2", "C3"]


def _plan():
    return rotation_plan(CONDS, 6, 3)


def test_each_annotator_meets_each_condition_equally_early_and_late():
    plan = _plan()
    for a in "ABC":
        mine = sorted((r for r in plan if r["annotator"] == a), key=lambda r: r["position"])
        assert [r["block"] for r in mine] == [1, 2, 3, 4, 5, 6]
        assert Counter(r["condition"] for r in mine) == {"C1": 2, "C2": 2, "C3": 2}
        # one early block (1-3) and one late block (4-6) per condition
        for cond in CONDS:
            slots = [r["position"] for r in mine if r["condition"] == cond]
            assert sorted(s <= 3 for s in slots) == [False, True]


def test_every_block_is_done_once_under_every_condition():
    plan = _plan()
    for block in range(1, 7):
        assert sorted(r["condition"] for r in plan if r["block"] == block) == CONDS


def test_the_first_annotator_keeps_the_original_abc_cba_order():
    first = [r["condition"] for r in _plan() if r["annotator"] == "A"]
    assert first == condition_order(CONDS)


def test_the_others_are_rotations():
    assert [r["condition"] for r in _plan() if r["annotator"] == "B"] == \
        ["C2", "C3", "C1", "C1", "C3", "C2"]
    assert [r["condition"] for r in _plan() if r["annotator"] == "C"] == \
        ["C3", "C1", "C2", "C2", "C1", "C3"]


@pytest.mark.parametrize("annotators,blocks", [(2, 6), (4, 6), (3, 5)])
def test_an_unbalanced_rotation_is_refused(annotators, blocks):
    with pytest.raises(ValueError):
        rotation_plan(CONDS, blocks, annotators)


BASE = {
    "session_name": "src", "annotator": "x", "input_path": "/a/in.csv", "delimiter": ",",
    "label_column": "entity_text", "doc_id_col": "document_id", "context_folder": "/ctx",
    "kbs": [{"name": "umls", "endpoint_url": "http://127.0.0.1:8765/query"}],
    # what the November sessions inherited
    "debug_show_gold": True, "gold_col": "gold", "graph_switch_margin": 0.10,
    "graph": {"uri": "bolt://localhost:7687"},
}


@pytest.mark.parametrize("cond", CONDS)
def test_a_study_session_never_shows_gold_and_uses_the_tested_graph_rule(cond):
    cfg = study_session_config(BASE, "s", "/a/s.csv", cond, False)
    assert cfg["debug_show_gold"] is False
    assert cfg["gold_col"] is None
    assert cfg["graph_switch_margin"] == 0.02
    assert cfg["graph_pin_threshold"] == 0.90


def test_server_overrides_apply_to_the_search_server_and_only_graph_arms():
    graph = {"uri": "bolt://neo4j-study:7687", "user": "neo4j", "password": "pw"}
    ov = {"kb_url": "http://kb-study:8765/query", "graph": graph, "context_folder": "/app/s/ctx"}
    c3 = study_session_config(BASE, "s", "/p", "C3", False, overrides=ov)
    c1 = study_session_config(BASE, "s", "/p", "C1", False, overrides=ov)
    assert c3["kbs"][0]["endpoint_url"] == "http://kb-study:8765/query"
    assert c3["graph"] == graph and c3["enable_graph"] is True
    assert c1["graph"] is None and c1["enable_graph"] is False
    assert c1["context_folder"] == "/app/s/ctx"


def _corpus(tmp_path):
    root = tmp_path / "root"
    (root / "sessions" / "medmentions-st21pv").mkdir(parents=True)
    (root / "eval" / "out").mkdir(parents=True)
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    rows = []
    for doc in range(40):
        (ctx / f"d{doc}.txt").write_text(f"text {doc}")
        for m in range(5):
            rows.append({"document_id": f"d{doc}", "entity_text": f"m{m}", "entity_type": "T103",
                         "entity_span": f"{m}-{m + 3}", "gold_cui": f"C{doc:03d}{m}"})
    inp = tmp_path / "all.csv"
    pd.DataFrame(rows).to_csv(inp, index=False)
    cfg = {**BASE, "input_path": str(inp), "context_folder": str(ctx), "graph": None}
    (root / "sessions" / "medmentions-st21pv" / "session.json").write_text(json.dumps(cfg))
    return root


def test_the_rotated_build_writes_eighteen_blind_sessions_and_the_assignments(
        tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    monkeypatch.setenv("STUDY_GRAPH_PASSWORD", "pw")
    out = tmp_path / "out"
    main(["--rotate", "--size", "10", "--prefix", "t", "--root", str(root), "--out-dir", str(out),
          "--kb-url", "http://kb-study:8765/query", "--graph-uri", "bolt://neo4j-study:7687",
          "--deploy-root", "/app/sessions"])
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 18 and names[0] == "t-1-c1"
    for block in range(1, 7):      # the three sessions of a block hold the same mentions
        files = [pd.read_csv(out / f"t-{block}-{c}" / f"input_t-{block}-{c}.csv", dtype=str)
                 for c in ("c1", "c2", "c3")]
        assert files[0].equals(files[1]) and files[1].equals(files[2])
        assert "gold_cui" not in files[0].columns
    cfg = json.loads((out / "t-1-c3" / "session.json").read_text())
    assert cfg["input_path"] == "/app/sessions/t-1-c3/input_t-1-c3.csv"
    assert cfg["context_folder"] == "/app/sessions/t-1-c3/context"
    assert cfg["graph"]["uri"] == "bolt://neo4j-study:7687" and cfg["debug_show_gold"] is False
    assert json.loads((out / "t-1-c1" / "session.json").read_text())["graph"] is None
    docs = set(pd.read_csv(out / "t-1-c1" / "input_t-1-c1.csv", dtype=str)["document_id"])
    assert {p.stem for p in (out / "t-1-c1" / "context").iterdir()} == docs
    plan = pd.read_csv(root / "eval" / "out" / "t_assignments.csv")
    assert len(plan) == 18 and set(plan["annotator"]) == {"A", "B", "C"}
    gold = pd.read_csv(root / "eval" / "out" / "study_gold.csv", dtype=str)
    assert len(gold) == 6 * 10


def test_a_graph_address_without_its_password_is_refused(tmp_path, monkeypatch):
    root = _corpus(tmp_path)
    monkeypatch.delenv("STUDY_GRAPH_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        main(["--rotate", "--size", "10", "--root", str(root), "--out-dir", str(tmp_path / "o"),
              "--graph-uri", "bolt://x:7687"])


def test_documents_of_an_excluded_session_are_left_out(tmp_path):
    root = _corpus(tmp_path)
    old = root / "sessions" / "old-one"
    old.mkdir()
    pd.DataFrame({"document_id": ["d0", "d1", "d2"]}).to_csv(old / "input_old-one.csv", index=False)
    out = tmp_path / "out"
    main(["--rotate", "--size", "10", "--prefix", "t", "--root", str(root), "--out-dir", str(out),
          "--exclude-session", "old-one"])
    used = set()
    for p in out.glob("t-*-c1/input_*.csv"):
        used |= set(pd.read_csv(p, dtype=str)["document_id"])
    assert not used & {"d0", "d1", "d2"}


def test_excluding_an_unknown_session_is_refused(tmp_path):
    root = _corpus(tmp_path)
    with pytest.raises(SystemExit):
        main(["--rotate", "--root", str(root), "--out-dir", str(tmp_path / "o"),
              "--exclude-session", "nope"])


@pytest.mark.parametrize("flags,asks", [([], True), (["--no-feedback"], False)])
def test_study_sessions_ask_for_reason_and_confidence_unless_told_not_to(tmp_path, flags, asks):
    root = _corpus(tmp_path)
    out = tmp_path / "out"
    main(["--rotate", "--size", "10", "--prefix", "t", "--root", str(root), "--out-dir", str(out), *flags])
    assert {json.loads(p.read_text())["collect_feedback"] for p in out.glob("*/session.json")} == {asks}
