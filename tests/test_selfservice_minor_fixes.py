"""Final-review fixes 9-16 (the cheap minors)."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import shutil
import socket

import httpx
import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import limits, llm_reranker, pinning, selfservice, userdb
from eltool.config import GraphConnection
from eltool.graph_pool import GraphClientPool
from eltool.hosting import _is_public
from eltool.llm_reranker import LLMReranker
from eltool.outbound import ADMIN, OutboundPolicy
from eltool.session import session_config_path, session_dir

KB = "https://kb.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"


def _owner(uid: int) -> OutboundPolicy:
    return OutboundPolicy(strict=True, owner_id=uid)


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_CALLS_PER_HOUR",
              "HELIX_SELF_MAX_UPLOAD_MB", "HELIX_SELF_MAX_ROWS", "HELIX_SELF_MAX_CONTEXT_MB",
              "HELIX_SELF_PARALLEL_CALLS", "HELIX_SELF_MAX_SESSIONS", "HELIX_MAX_ACCOUNTS",
              "HELIX_SELF_MAX_RESPONSE_KB", "HELIX_SELF_TESTS_PER_HOUR",
              "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "llm-cache")
    limits.reset_for_tests()
    yield
    limits.reset_for_tests()


@pytest.fixture
def owned(auth_env, monkeypatch, make_user, login_as):
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)

    def dns(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", dns)
    owner = make_user("owner@x.org", "annotator", "Owner")
    admin = make_user("admin@x.org", "admin", "Admin")
    c = login_as(TestClient(main.app), owner)
    r = c.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    up = r.json()
    r = c.post("/api/sessions", json={
        "session_name": "mine", "annotator": "x", "tmp_path": up["tmp_path"],
        "original_filename": up["filename"], "delimiter": up["delimiter"],
        "label_column": "entity_text", "kbs": [{"name": "UMLS", "endpoint_url": KB}]})
    assert r.status_code == 200, r.text
    return {"owner": c, "admin": login_as(TestClient(main.app), admin),
            "owner_user": owner, "admin_user": admin}, r.json()["session_name"]


# ── 9. an admin acting on a self-service session uses its strict policy ─────

def test_admin_test_and_save_of_a_self_service_session_are_strict(owned, monkeypatch):
    clients, name = owned
    sent = []
    monkeypatch.setattr("eltool.kb_client.requests.post", lambda url, **k: sent.append(url))
    monkeypatch.setattr("eltool.kb_client.requests.get", lambda url, **k: sent.append(url))
    internal = {"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}
    r = clients["admin"].post("/api/kb/test", json={"kb_config": internal, "session_name": name})
    assert r.json()["ok"] is False and "not allowed" in r.json()["error"]
    assert sent == []
    r = clients["admin"].post("/api/graph/test", json={
        "graph": {"uri": "bolt://127.0.0.1:7687", "password": "x"}, "session_name": name})
    assert r.json()["ok"] is False and "not allowed" in r.json()["error"]

    stored = json.loads(session_config_path(name).read_text())
    r = clients["admin"].put(f"/api/sessions/{name}", json={**stored, "kbs": [internal]})
    assert r.status_code == 400 and "not allowed" in r.json()["detail"]
    assert json.loads(session_config_path(name).read_text())["kbs"][0]["endpoint_url"] == KB


def test_admin_policy_for_a_test_without_an_owned_session_is_unchanged(owned):
    clients, name = owned
    admin = clients["admin_user"]
    assert main._test_policy(admin, None) == ADMIN
    assert main._test_policy(admin, "demo") == ADMIN
    assert main._test_policy(admin, name) == _owner(clients["owner_user"].id)


# ── 10. site-local and 6to4 addresses ────────────────────────────────────────

@pytest.mark.parametrize("addr,public", [
    ("fec0::1", False), ("fed0::5", False),
    ("2002:a00:5::1", False),          # 6to4 of 10.0.0.5
    ("2002:7f00:1::1", False),         # 6to4 of 127.0.0.1
    ("2002:5db8:d822::1", True),       # 6to4 of 93.184.216.34
    ("2606:2800:220:1:248:1893:25c8:1946", True),
])
def test_site_local_and_6to4_are_judged_by_what_they_reach(addr, public):
    assert _is_public(ipaddress.ip_address(addr)) is public


# ── 11. settings are clamped ─────────────────────────────────────────────────

def test_negative_and_absurd_settings_are_clamped(monkeypatch):
    for k in ("HELIX_SELF_MAX_UPLOAD_MB", "HELIX_SELF_MAX_ROWS", "HELIX_SELF_MAX_CONTEXT_MB",
              "HELIX_SELF_PARALLEL_CALLS", "HELIX_SELF_MAX_RESPONSE_KB",
              "HELIX_SELF_GLOBAL_PARALLEL_CALLS", "HELIX_SELF_LLM_PARALLEL"):
        monkeypatch.setenv(k, "-5")
    for k in ("HELIX_SELF_MAX_SESSIONS", "HELIX_MAX_ACCOUNTS", "HELIX_SELF_TESTS_PER_HOUR",
              "HELIX_SELF_CALLS_PER_HOUR"):
        monkeypatch.setenv(k, "-1")
    s = selfservice.settings()
    assert (s.max_upload_mb, s.max_rows, s.max_context_mb, s.parallel_calls,
            s.max_response_kb, s.global_parallel_calls, s.llm_parallel) == (1,) * 7
    assert (s.max_sessions, s.max_accounts, s.tests_per_hour, s.calls_per_hour) == (0,) * 4
    monkeypatch.setenv("HELIX_SELF_MAX_UPLOAD_MB", str(10 ** 12))
    monkeypatch.setenv("HELIX_SELF_MAX_CONTEXT_MB", str(10 ** 12))
    s = selfservice.settings()
    assert s.max_upload_mb == 1024 and s.max_context_mb == 1024
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "0")      # 0 still means none
    assert selfservice.settings().calls_per_hour == 0


def test_a_negative_upload_limit_does_not_read_the_whole_upload(owned, monkeypatch):
    clients, _ = owned
    monkeypatch.setenv("HELIX_SELF_MAX_UPLOAD_MB", "-1")
    big = b"entity_text\n" + b"x" * (2 * 1024 * 1024) + b"\n"
    r = clients["owner"].post("/api/sessions/parse-file",
                              files={"file": ("in.csv", big, "text/csv")})
    assert r.status_code == 413 and "over 1 MB" in r.json()["detail"]


# ── 12. the strict LLM cache key holds the owner ────────────────────────────

def test_strict_cache_keys_differ_per_owner_and_admin_keys_are_unchanged():
    cands = [{"id": "C1", "label": "lung"}]

    def key(policy, allow):
        r = LLMReranker(model="m", api_key="k", allow_server_key=allow, policy=policy)
        return r._cache_key("lung", "", cands)

    assert key(_owner(1), False) != key(_owner(2), False)
    assert key(_owner(1), False) == key(_owner(1), False)
    body = {"provider": "anthropic", "base_url": "", "model": "m",
            "prompt": llm_reranker.DEFAULT_SYSTEM_PROMPT, "mention": "lung", "context": "",
            "candidates": cands}
    expected = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False)
                              .encode("utf-8")).hexdigest()
    assert key(ADMIN, True) == expected


# ── 13. strict Anthropic calls send no server credential ────────────────────

def test_strict_anthropic_calls_drop_the_server_auth_token(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "server-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "select_entity",
                         "input": {"entity_id": "C1", "confidence": 0.9, "rationale": "r"}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    monkeypatch.setattr(llm_reranker, "_base_transport", lambda: httpx.MockTransport(handler))
    r = LLMReranker(model="m", api_key="sk-own", allow_server_key=False, policy=_owner(1),
                    use_cache=False)
    assert r.rank("lung", "", [{"id": "C1", "label": "lung"}]).entity_id == "C1"
    headers = {k.lower(): v for k, v in seen[-1].items()}
    assert "authorization" not in headers
    assert headers["x-api-key"] == "sk-own"
    assert "server-token" not in json.dumps(headers) and "server-key" not in json.dumps(headers)


# ── 14. self-service graph clients cannot evict admin ones ──────────────────

def test_strict_graph_clients_have_their_own_pool_partition(monkeypatch):
    closed = []
    monkeypatch.setattr("eltool.graph_client.Neo4jGraphClient.close",
                        lambda self: closed.append(self))
    pool = GraphClientPool(max_size=2)
    admin = pool.get(GraphConnection(uri="bolt://localhost:7687", password="x"))
    strict = [pool.get(GraphConnection(uri=f"neo4j+s://g{i}.example.org:7687", password="x"),
                       _owner(i)) for i in range(5)]
    assert admin not in closed and closed == strict[:3]
    assert pool.get(GraphConnection(uri="bolt://localhost:7687", password="x")) is admin


# ── 15. an admin membership edit keeps an owner in their own sessions ───────

def test_owner_membership_survives_an_admin_membership_edit(owned):
    clients, name = owned
    owner = clients["owner_user"]
    r = clients["admin"].put(f"/api/admin/users/{owner.id}/sessions",
                             json={"session_names": []})
    assert r.status_code == 200, r.text
    assert userdb.is_member(name, owner.id)
    assert userdb.replace_memberships(owner.id, []) == [name]
    assert clients["owner"].get(f"/api/sessions/{name}").status_code == 200


# ── 16. a stranded slot can be cleared ──────────────────────────────────────

@pytest.mark.parametrize("who", ["owner", "admin"])
def test_a_slot_whose_folder_is_gone_can_be_cleared(owned, who):
    clients, name = owned
    owner = clients["owner_user"]
    shutil.rmtree(session_dir(name))
    assert userdb.count_owned(owner.id) == 1
    r = clients[who].delete(f"/api/sessions/{name}")
    assert r.status_code == 200, r.text
    assert userdb.owner_of(name) is None and userdb.count_owned(owner.id) == 0
    assert clients[who].delete(f"/api/sessions/{name}").status_code == 404
