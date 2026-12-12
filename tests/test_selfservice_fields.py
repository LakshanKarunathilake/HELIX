"""The field allow-list for self-service create and update (§5.5)."""
import copy

import pytest

from eltool.selfservice import clamp_for_self_service

KB = {"name": "umls", "endpoint_url": "https://kb.example.org/search"}


def _body(**extra):
    return {"kbs": [dict(KB)], **extra}


def test_unknown_and_admin_only_fields_are_dropped():
    out = clamp_for_self_service(
        _body(study_condition="A", review_mode=True, collect_feedback=True,
              llm_cache_only=True, context_folder="/etc",
              owner_id=1, input_path="/x", session_name="evil", junk=1,
              review_spotcheck_rate=0.9),
        owner_name="Ann")
    for key in ("owner_id", "input_path", "session_name", "junk", "review_spotcheck_rate"):
        assert key not in out
    assert out["study_condition"] == ""
    assert out["review_mode"] is False
    assert out["collect_feedback"] is False
    assert out["llm_cache_only"] is False
    assert out["context_folder"] is None


def test_allowed_fields_pass_through():
    body = _body(
        delimiter=";", label_column="mention", info_columns=["a", "b"],
        doc_id_col="doc", span_col="span", entity_type_col="type",
        auto_select_secs=3, score_tie_threshold=0.05, enable_auto_select=False,
        enable_graph=True,
        graph={"uri": "neo4j+s://x.databases.neo4j.io", "user": "neo4j",
               "password": "pw", "node_label": "Concept", "id_prop": "cui",
               "rel_type": "R", "rel_prop": "rel", "name_prop": "n"},
        graph_pin_threshold=0.8, graph_switch_margin=0.01,
        enable_llm_rerank=True, llm_provider="openai",
        llm_base_url="https://api.example.org/v1", llm_model="m", llm_top_n=5,
        llm_prompt="p", llm_api_key="k")
    out = clamp_for_self_service(body, owner_name="Ann")
    for key, value in body.items():
        assert out[key] == value, key


def test_kb_extra_keys_are_dropped():
    kb = dict(KB, method="GET", top_k=7, headers='{"a": "b"}', enable_dense=False,
              enable_lexical=True, request_template="{}", response_path="r",
              id_field="i", label_field="l", score_field="s",
              secret_flag=True, timeout=999)
    out = clamp_for_self_service({"kbs": [kb]}, owner_name="Ann")
    assert set(out["kbs"][0]) == set(kb) - {"secret_flag", "timeout"}


def test_graph_extra_keys_are_dropped():
    out = clamp_for_self_service(
        _body(enable_graph=True, graph={"uri": "bolt+s://h", "user": "u",
                                        "password": "p", "evil": 1}),
        owner_name="Ann")
    assert out["graph"] == {"uri": "bolt+s://h", "user": "u", "password": "p"}


def test_a_kb_is_required():
    for body in ({}, {"kbs": []}, {"kbs": None}, {"kbs": ["not a dict"]}):
        with pytest.raises(ValueError, match="Add your own search server"):
            clamp_for_self_service(body, owner_name="Ann")


def test_annotator_is_the_owner_name():
    out = clamp_for_self_service(_body(annotator="someone else"), owner_name="Ann")
    assert out["annotator"] == "Ann"


def test_input_is_not_mutated():
    body = _body(study_condition="A", graph={"uri": "bolt+s://h", "x": 1})
    before = copy.deepcopy(body)
    out = clamp_for_self_service(body, owner_name="Ann")
    assert body == before
    out["kbs"][0]["name"] = "changed"
    out["graph"]["uri"] = "changed"
    assert body == before


def test_gold_preview_fields_pass_through():
    out = clamp_for_self_service(_body(debug_show_gold=True, gold_col="gold"), owner_name="Ann")
    assert out["debug_show_gold"] is True
    assert out["gold_col"] == "gold"
