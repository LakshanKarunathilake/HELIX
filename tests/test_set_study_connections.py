import json
import runpy
from pathlib import Path

import pytest

mod = runpy.run_path(str(Path(__file__).resolve().parent.parent / "scripts" / "set_study_connections.py"))
apply, main = mod["apply"], mod["main"]


def _make(root, name, graph_on):
    d = root / name
    d.mkdir()
    (d / "session.json").write_text(json.dumps({
        "session_name": name, "enable_graph": graph_on, "label_column": "x",
        "kbs": [{"name": "umls", "endpoint_url": "http://old", "headers": "{}"}]}))


@pytest.fixture
def sessions(tmp_path):
    _make(tmp_path, "s3-1-c1", False)
    _make(tmp_path, "s3-1-c3", True)
    _make(tmp_path, "other-1-c3", True)
    return tmp_path


def _cfg(root, name):
    return json.loads((root / name / "session.json").read_text())


def test_search_server_is_set_on_every_session_of_the_prefix_only(sessions):
    changed = apply(sessions, "s3", kb_url="http://kb-study:8765/query", kb_headers='{"A": "b"}')
    assert changed == ["s3-1-c1", "s3-1-c3"]
    assert _cfg(sessions, "s3-1-c1")["kbs"][0]["endpoint_url"] == "http://kb-study:8765/query"
    assert _cfg(sessions, "s3-1-c1")["kbs"][0]["headers"] == '{"A": "b"}'
    assert _cfg(sessions, "other-1-c3")["kbs"][0]["endpoint_url"] == "http://old"


def test_the_graph_goes_only_to_sessions_with_it_on(sessions):
    graph = {"uri": "bolt://n:7687", "user": "neo4j", "password": "pw"}
    assert apply(sessions, "s3", graph=graph) == ["s3-1-c3"]
    assert _cfg(sessions, "s3-1-c3")["graph"] == graph
    assert "graph" not in _cfg(sessions, "s3-1-c1")


def test_nothing_else_changes_and_a_second_run_changes_nothing(sessions):
    apply(sessions, "s3", kb_url="http://new")
    assert _cfg(sessions, "s3-1-c3")["label_column"] == "x"
    assert apply(sessions, "s3", kb_url="http://new") == []


def test_a_graph_address_needs_its_password_from_the_environment(sessions, monkeypatch):
    monkeypatch.delenv("STUDY_GRAPH_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        main(["--sessions-dir", str(sessions), "--prefix", "s3", "--graph-uri", "bolt://n:7687"])
    monkeypatch.setenv("STUDY_GRAPH_PASSWORD", "pw")
    main(["--sessions-dir", str(sessions), "--prefix", "s3", "--graph-uri", "bolt://n:7687"])
    assert _cfg(sessions, "s3-1-c3")["graph"]["password"] == "pw"


def test_headers_must_be_a_json_object(sessions):
    with pytest.raises(SystemExit):
        main(["--sessions-dir", str(sessions), "--prefix", "s3", "--kb-headers", "[1]"])


def test_the_questions_after_each_decision_can_be_switched_on(sessions):
    assert apply(sessions, "s3", collect_feedback=True) == ["s3-1-c1", "s3-1-c3"]
    assert _cfg(sessions, "s3-1-c1")["collect_feedback"] is True
    assert "collect_feedback" not in _cfg(sessions, "other-1-c3")
    main(["--sessions-dir", str(sessions), "--prefix", "other", "--collect-feedback"])
    assert _cfg(sessions, "other-1-c3")["collect_feedback"] is True
    main(["--sessions-dir", str(sessions), "--prefix", "other", "--kb-url", "http://new"])
    assert _cfg(sessions, "other-1-c3")["collect_feedback"] is True      # left alone


def test_better_search_is_switched_on_only_when_asked(sessions):
    main(["--sessions-dir", str(sessions), "--prefix", "s3", "--type-col", "entity_type", "--expand-abbreviations"])
    cfg = _cfg(sessions, "s3-1-c1")
    assert cfg["entity_type_col"] == "entity_type"
    assert cfg["kbs"][0]["search_in_type"] and cfg["kbs"][0]["expand_abbreviations"]
    assert "search_in_type" not in _cfg(sessions, "other-1-c3")["kbs"][0]
