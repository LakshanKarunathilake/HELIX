"""Regression tests for the application fixes from the 2026-12-01 security audit."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.main as m
import eltool.store as store
from eltool import decisions, idtoken, llm_reranker, userdb
from eltool.config import KBConfig
from eltool.graph_client import GraphSchema, Neo4jGraphClient
from eltool.hosting import UnsafeURLError, check_neo4j_uri, check_outbound_url
from eltool.kb_client import KBClient, fetch_entity

ROOT = Path(__file__).resolve().parent.parent
NO_ORIGIN = {"x-test-no-origin": "1"}


# ── fixtures ─────────────────────────────────────────────────────────────────

def _make_session(root: Path, name: str = "s1", rows=("lung", "DM"), **extra) -> Path:
    sdir = root / name
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": list(rows), "document_id": ["d1"] * len(rows)}).to_csv(
        inp, index=False)
    cfg = {"session_name": name, "annotator": "a", "input_path": str(inp), "delimiter": ",",
           "label_column": "entity_text", "doc_id_col": "document_id",
           "kbs": [{"name": "UMLS", "endpoint_url": "http://127.0.0.1:8765/query"}], **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))
    return sdir


@pytest.fixture
def world(auth_env, make_user, login_as):
    _make_session(auth_env, collect_feedback=True, enable_graph=True)
    admin = make_user("root@x.org", "admin", "Root")
    alice = make_user("alice@x.org", "annotator", "Alice")
    userdb.add_member("s1", alice.id)

    def client(user=None):
        c = TestClient(m.app, raise_server_exceptions=False)
        return login_as(c, user) if user else c

    return {"root": auth_env, "admin": admin, "alice": alice, "client": client,
            "layer": auth_env / "s1" / "annotations" / f"{alice.id}.csv"}


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _save(c, value="C1", idx=0, **extra):
    return c.post(f"/api/sessions/s1/rows/{idx}",
                  json={"annotations": {"UMLS": value}, **extra})


# ── 1. outbound URL guard ────────────────────────────────────────────────────

BAD_URLS = [
    "http://evil.test:1234\\@kb:8765/../../v1/probe",
    "http://kb:8765/a\\b",
    "http://kb:8765/que ry",
    " http://kb:8765/query",
    "http://kb:8765/query\n",
    "http://kb:8765/\tquery",
    "http://kb:8765/\x00query",
    "http://kb:8765/\x7fquery",
    "http://user@kb:8765/query",
    "http://user:pw@kb:8765/query",
]


@pytest.mark.parametrize("hosted", ["", "1"])
@pytest.mark.parametrize("url", BAD_URLS)
def test_url_guard_rejects_ambiguous_urls(monkeypatch, hosted, url):
    monkeypatch.setenv("HELIX_HOSTED", hosted)
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765")
    with pytest.raises(UnsafeURLError):
        check_outbound_url(url)


def test_url_guard_applies_to_neo4j_uris(monkeypatch):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "neo4j:7687")
    with pytest.raises(UnsafeURLError):
        check_neo4j_uri("bolt://evil.test:1\\@neo4j:7687")


def test_url_guard_returns_the_rebuilt_url(monkeypatch):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765")
    assert check_outbound_url("HTTP://KB:8765/x/../query?a=1#frag") == "http://kb:8765/query?a=1"


def test_url_guard_refuses_when_parsers_disagree(monkeypatch):
    import urllib3.util
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765")
    real = urllib3.util.parse_url
    monkeypatch.setattr("eltool.hosting.parse_url",
                        lambda u: real("http://elsewhere.test:8765/query"))
    with pytest.raises(UnsafeURLError):
        check_outbound_url("http://kb:8765/query")


class _Resp:
    status_code = 404
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return []


def test_kb_client_never_sends_a_rejected_url(monkeypatch):
    sent = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: sent.append(a))
    monkeypatch.setattr(requests, "get", lambda *a, **k: sent.append(a))
    cfg = KBConfig(name="K", endpoint_url="http://evil.test:1\\@kb:8765/query")
    with pytest.raises(UnsafeURLError):
        KBClient(cfg).query("x")
    with pytest.raises(UnsafeURLError):
        fetch_entity(cfg, "C1")
    assert sent == []


def test_kb_client_sends_the_rebuilt_url(monkeypatch):
    sent = []

    def post(url, **kw):
        sent.append(url)
        r = _Resp()
        r.status_code = 200
        return r
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.delenv("HELIX_HOSTED", raising=False)
    KBClient(KBConfig(name="K", endpoint_url="http://KB:8765/a/../query")).query("x")
    assert sent == ["http://kb:8765/query"]


def test_kb_client_drops_oversized_candidate_ids(monkeypatch):
    r = _Resp()
    r.status_code = 200
    r.json = lambda: [{"id": "A" * 4097, "label": "big"}, {"id": "ok", "label": "ok"}]
    monkeypatch.setattr(requests, "post", lambda url, **kw: r)
    monkeypatch.delenv("HELIX_HOSTED", raising=False)
    out = KBClient(KBConfig(name="K", endpoint_url="http://127.0.0.1:1/query")).query("x")
    assert [c.id for c in out] == ["ok"]


# ── 2. LLM API keys ──────────────────────────────────────────────────────────

TRUSTED = "http://model.internal:8000/v1"


@pytest.fixture
def llm_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-server")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test-gemini")
    monkeypatch.delenv("HELIX_LLM_ENV_KEY_BASE_URL", raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "cache")


def _openai(**kw):
    return llm_reranker.LLMReranker(provider="openai", model="m", **kw)


@pytest.mark.parametrize("base_url", ["https://other.test/v1", TRUSTED + "/", TRUSTED.upper()])
def test_server_key_is_not_used_for_other_base_urls(llm_env, monkeypatch, base_url):
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", TRUSTED)
    r = _openai(base_url=base_url)
    assert r._api_key is None
    with pytest.raises(llm_reranker.LLMRerankError):
        r._client_lazy()


def test_server_key_is_not_used_when_no_trusted_url_is_configured(llm_env):
    assert _openai(base_url="https://other.test/v1")._api_key is None


def test_server_key_is_used_for_the_operator_base_url(llm_env, monkeypatch):
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", TRUSTED)
    client = _openai(base_url=TRUSTED)._client_lazy()
    assert client.api_key == "sk-test-server"


@pytest.mark.parametrize("base_url", [None, "", "   "])
@pytest.mark.parametrize("api_key", [None, "sk-session"])
def test_openai_provider_needs_a_base_url(llm_env, base_url, api_key):
    r = _openai(base_url=base_url, api_key=api_key)
    with pytest.raises(llm_reranker.LLMRerankError, match="[Bb]ase URL"):
        r._client_lazy()


def test_session_key_still_works_with_any_base_url(llm_env):
    client = _openai(base_url="https://other.test/v1", api_key="sk-session")._client_lazy()
    assert client.api_key == "sk-session"


def test_llm_clients_do_not_retry(llm_env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")
    assert _openai(base_url="https://other.test/v1", api_key="k")._client_lazy().max_retries == 0
    anth = llm_reranker.LLMReranker(provider="anthropic")._client_lazy()
    assert anth.max_retries == 0 and anth.api_key == "sk-test-anthropic"


def test_concurrent_llm_calls_are_limited(llm_env, monkeypatch):
    monkeypatch.setattr(llm_reranker, "_LLM_SLOTS", threading.BoundedSemaphore(2))
    monkeypatch.setattr(llm_reranker, "LLM_QUEUE_SECONDS", 0.2)
    release, entered = threading.Event(), []

    def slow(self, *a):
        entered.append(1)
        release.wait(5)
        return {"entity_id": "a", "confidence": 1, "rationale": "r"}
    monkeypatch.setattr(llm_reranker.LLMReranker, "_request_openai", slow)
    results = []

    def run(i):
        try:
            _openai(base_url=TRUSTED, use_cache=False).rank(f"m{i}", None, [{"id": "a"}])
            results.append("ok")
        except llm_reranker.LLMRerankError as e:
            results.append(str(e))
    threads = [threading.Thread(target=run, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.8)
    assert len(entered) == 2
    assert len(results) == 1 and "busy" in results[0]
    release.set()
    for t in threads:
        t.join(5)
    assert sorted(results).count("ok") == 2
    run(9)                                   # the slots were given back
    assert results[-1] == "ok"


# ── 3. CSRF ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("headers", [
    {"origin": "https://evil.test"},
    {"origin": "null"},
    {"origin": "https://testserver"},          # scheme differs
    {"origin": "http://testserver:81"},        # port differs
    {"origin": "http://testserver.evil.test"},
    {"referer": "http://evil.test/page"},
    {"origin": "https://evil.test", "referer": "http://testserver/page"},
    NO_ORIGIN,
])
def test_state_changes_from_elsewhere_are_refused(world, headers):
    c = world["client"](world["alice"])
    r = c.post("/api/sessions/s1/rows/0", json={"annotations": {"UMLS": "C1"}}, headers=headers)
    assert r.status_code == 403, r.text
    assert not world["layer"].exists()


@pytest.mark.parametrize("headers", [
    {"origin": "http://testserver"},
    {"origin": "HTTP://TESTSERVER:80"},
    {**NO_ORIGIN, "referer": "http://testserver/annotate/s1"},
])
def test_state_changes_from_helix_are_accepted(world, headers):
    c = world["client"](world["alice"])
    r = c.post("/api/sessions/s1/rows/0", json={"annotations": {"UMLS": "C1"}}, headers=headers)
    assert r.status_code == 200, r.text


def test_reads_need_no_origin(world):
    r = world["client"](world["alice"]).get("/api/sessions/s1/rows/0", headers=NO_ORIGIN)
    assert r.status_code == 200


@pytest.mark.parametrize("method, path", [
    ("put", "/api/sessions/s1/reflection"), ("patch", "/api/admin/users/1"),
    ("delete", "/api/sessions/s1"), ("post", "/api/auth/logout"),
    ("post", "/api/auth/session"),
])
def test_every_state_changing_method_is_checked(world, method, path):
    c = world["client"](world["admin"])
    r = c.request(method.upper(), path, headers={"origin": "https://evil.test"})
    assert r.status_code == 403 and "origin" in r.json()["detail"].lower()


def test_public_url_with_path_compares_by_origin(world, monkeypatch):
    monkeypatch.setenv("HELIX_PUBLIC_URL", "https://helix.example.org/app/")
    c = world["client"](world["alice"])
    assert c.post("/api/sessions/s1/rows/0", json={"annotations": {"UMLS": "C1"}},
                  headers={"origin": "https://helix.example.org"}).status_code == 200


def test_hosted_without_public_url_refuses_writes(world, monkeypatch):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.delenv("HELIX_PUBLIC_URL", raising=False)
    c = world["client"](world["alice"])
    r = c.post("/api/auth/logout", headers={"origin": "http://localhost:5173"})
    assert r.status_code == 403


def test_local_single_user_mode_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("HELIX_AUTH", raising=False)
    monkeypatch.delenv("HELIX_HOSTED", raising=False)
    monkeypatch.setattr("eltool.session.SESSIONS_DIR", tmp_path)
    _make_session(tmp_path)
    r = TestClient(m.app).post("/api/sessions/s1/rows/0",
                               json={"annotations": {"UMLS": "C1"}}, headers=NO_ORIGIN)
    assert r.status_code == 200, r.text


# ── 4. writes ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("idx", [-1, 2, 999999])
def test_save_row_rejects_rows_outside_the_input(world, idx):
    c = world["client"](world["alice"])
    assert _save(c).status_code == 200
    before = world["layer"].read_bytes()
    assert _save(c, "JUNK", idx=idx).status_code == 404
    assert world["layer"].read_bytes() == before
    assert [d.row_idx for d in decisions.list_decisions("s1")] == [0]


@pytest.mark.parametrize("path", [
    "/api/sessions/s1/rows/0", "/api/sessions/s1/progress",
    "/api/sessions/s1/documents/mentions?idx=0",
])
def test_reads_never_create_or_rewrite_the_layer(world, path):
    c = world["client"](world["alice"])
    assert c.get(path).status_code == 200
    assert not world["layer"].exists()
    world["layer"].parent.mkdir(parents=True, exist_ok=True)
    stale = "entity_text,document_id\nlung,d1\n"      # missing columns, short
    world["layer"].write_text(stale)
    assert c.get(path).status_code == 200
    assert world["layer"].read_text() == stale


def test_export_still_works_after_only_reading(world):
    c = world["client"](world["alice"])
    c.get("/api/sessions/s1/rows/0")
    r = c.get("/api/sessions/s1/export")
    assert r.status_code == 200, r.text
    assert list(_read(io.StringIO(r.text))["entity_text"]) == ["lung", "DM"]


def test_save_output_is_atomic(tmp_path, monkeypatch):
    out = tmp_path / "annotated.csv"
    out.write_text("a\nold\n")
    out.chmod(0o640)

    def half_written(self, path, **kw):
        Path(path).write_text("a\nhal")
        raise OSError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_csv", half_written)
    with pytest.raises(OSError):
        store.save_output(out, pd.DataFrame({"a": ["new"]}))
    assert out.read_text() == "a\nold\n"
    assert [p.name for p in tmp_path.iterdir()] == ["annotated.csv"]
    monkeypatch.undo()
    store.save_output(out, pd.DataFrame({"a": ["new"]}))
    assert out.read_text() == "a\nnew\n"
    assert out.stat().st_mode & 0o777 == 0o640


def test_every_api_csv_write_holds_the_write_lock(world, monkeypatch):
    unlocked, real = [], store.save_output

    def checked(path, df):
        if not m._WRITE_LOCK.locked():
            unlocked.append(str(path))
        real(path, df)
    monkeypatch.setattr(store, "save_output", checked)
    monkeypatch.setattr(m, "save_output", checked)
    monkeypatch.setattr(m, "_retrieve_fused", lambda cfg, label: [])
    monkeypatch.setattr(m, "resolve_graph_client", lambda cfg, pool: object())
    a, boss = world["client"](world["alice"]), world["client"](world["admin"])
    assert _save(a).status_code == 200
    assert a.post("/api/sessions/s1/rows/batch",
                  json={"updates": [{"idx": 1, "annotations": {"UMLS": "C2"}}]}).status_code == 200
    assert a.post("/api/sessions/s1/rows/0/feedback",
                  json={"hint": "name_match", "confidence": "sure"}).status_code in (200, 422)
    assert a.post("/api/sessions/s1/auto-annotate").status_code == 200
    assert a.post("/api/sessions/s1/graph/optimize-all").status_code == 200
    cfg = boss.get("/api/sessions/s1").json()
    assert boss.put("/api/sessions/s1", json=cfg).status_code == 200
    up = boss.post("/api/sessions/parse-file", files={"file": ("n.csv", b"t\nx\n")}).json()
    assert boss.post("/api/sessions", json={
        "session_name": "s2", "annotator": "x", "tmp_path": up["tmp_path"],
        "original_filename": "n.csv", "delimiter": ",", "label_column": "t",
        "kbs": [{"name": "K", "endpoint_url": "http://127.0.0.1:1/q"}]}).status_code == 200
    assert unlocked == []


@pytest.mark.parametrize("name", ["../../evil.csv", "/etc/evil.csv", "a/b/evil.csv"])
def test_uploaded_file_names_lose_their_folders(world, name):
    r = world["client"](world["admin"]).post(
        "/api/sessions/parse-file", files={"file": (name, b"a,b\n1,2\n")})
    assert r.status_code == 200, r.text
    assert r.json()["filename"] == "evil.csv"
    tmp = Path(r.json()["tmp_path"])
    assert tmp.parent == m._TMP and tmp.name.endswith("_evil.csv")


# ── 5. CSV exports ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [
    "＝1+1", "＋1+cmd", "－1+1", "＠x", " =1+1", "   @x", "　=1",
    "\n=1+1", "\nplain", "\r\n=1", " \t=1",
])
def test_spreadsheet_guard_covers_fullwidth_and_leading_space(value):
    assert store.spreadsheet_safe_cell(value) == "'" + value


@pytest.mark.parametrize("value", ["-1", " -1", " lung", "a=b", "C0001", ""])
def test_spreadsheet_guard_leaves_data_alone(value):
    assert store.spreadsheet_safe_cell(value) == value


def test_legacy_export_is_guarded(world):
    (world["root"] / "s1" / "annotated.csv").write_text("entity_text,UMLS\ncold,=1+1\n")
    r = world["client"](world["admin"]).get("/api/sessions/s1/export?legacy=1")
    assert _read(io.StringIO(r.text)).at[0, "UMLS"] == "'=1+1"


BIG = "A" * 4097


@pytest.mark.parametrize("path, body", [
    ("/api/sessions/s1/rows/0", {"annotations": {"UMLS": BIG}}),
    ("/api/sessions/s1/rows/0", {"annotations": {"UMLS": "C1"}, "llm_used": BIG}),
    ("/api/sessions/s1/rows/0", {"annotations": {"UMLS": "C1"}, "top1_id": BIG}),
    ("/api/sessions/s1/rows/0", {"annotations": {"UMLS": "C1"}, "llm_id": BIG}),
    ("/api/sessions/s1/rows/batch", {"updates": [{"idx": 0, "annotations": {"UMLS": BIG}}]}),
])
def test_oversized_values_are_not_saved(world, path, body):
    r = world["client"](world["alice"]).post(path, json=body)
    assert r.status_code == 422, r.text
    assert not world["layer"].exists()
    assert BIG not in r.text


def test_oversized_review_and_reflection_text_is_refused(world):
    a, boss = world["client"](world["alice"]), world["client"](world["admin"])
    assert a.put("/api/sessions/s1/reflection",
                 json={"ranking": [], "comment": BIG}).status_code == 422
    for body in ({"kb_values": {"UMLS": BIG}}, {"kb_values": {"UMLS": "C1"}, "note": BIG}):
        r = boss.post("/api/sessions/s1/adjudications",
                      json={"row_idx": 0, "version": "v", **body})
        assert r.status_code == 422, r.text


def test_longest_allowed_value_is_saved(world):
    assert _save(world["client"](world["alice"]), "A" * 4096).status_code == 200


def test_export_survives_an_oversized_stored_cell(world):
    a = world["client"](world["alice"])
    _save(a)
    df = _read(world["layer"])
    df.at[0, "UMLS"] = "A" * 200_000
    df.to_csv(world["layer"], index=False)
    assert a.get("/api/sessions/s1/export").status_code == 200


# ── 6. resource limits ───────────────────────────────────────────────────────

@pytest.mark.parametrize("body", [
    {"label": "x" * 257, "kb_name": "UMLS"},
    {"label": "x", "kb_name": "UMLS", "context": "y" * 20_001},
])
def test_candidate_requests_are_size_limited(world, monkeypatch, body):
    monkeypatch.setattr(m.KBClient, "query", lambda self, label: pytest.fail("KB called"))
    r = world["client"](world["alice"]).post("/api/sessions/s1/candidates", json=body)
    assert r.status_code == 422
    assert "x" * 257 not in r.text and "y" * 100 not in r.text


def test_candidate_requests_at_the_limit_pass(world, monkeypatch):
    monkeypatch.setattr(m.KBClient, "query", lambda self, label: [])
    r = world["client"](world["alice"]).post("/api/sessions/s1/candidates", json={
        "label": "x" * 256, "kb_name": "UMLS", "context": "y" * 20_000})
    assert r.status_code == 200, r.text


def test_kb_test_label_is_limited(world):
    r = world["client"](world["admin"]).post("/api/kb/test", json={
        "label": "x" * 257,
        "kb_config": {"name": "K", "endpoint_url": "http://127.0.0.1:1/q"}})
    assert r.status_code == 422


@pytest.mark.parametrize("path, body", [
    ("candidates", {"ids": ["a"] * 201}),
    ("candidates", {"ids": ["a"], "neighbor_limit": 0}),
    ("candidates", {"ids": ["a"], "neighbor_limit": 101}),
    ("document", {"cuis": ["a"] * 2001}),
])
def test_graph_requests_are_limited(world, path, body):
    r = world["client"](world["alice"]).post(f"/api/sessions/s1/graph/{path}", json=body)
    assert r.status_code == 422


def test_graph_client_clamps_candidate_queries():
    c = Neo4jGraphClient.__new__(Neo4jGraphClient)
    c.schema = GraphSchema()
    seen = []
    c._run = lambda cypher, **p: seen.append(p) or []
    c.candidate_graph([f"C{i}" for i in range(500)], neighbor_limit=10_000)
    assert max(len(p["ids"]) for p in seen) == 200
    assert seen[-1]["lim"] == 100
    c.candidate_graph(["C1"], neighbor_limit=-5)
    assert seen[-1]["lim"] == 1


def test_graph_queries_have_a_timeout():
    seen = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, query, **params):
            seen.append((query, params))
            return []

    class Driver:
        def session(self, database=None):
            return Session()
    c = Neo4jGraphClient.__new__(Neo4jGraphClient)
    c.database, c._driver, c._closed = None, Driver(), False
    c._run("RETURN $x", x=1)
    query, params = seen[0]
    assert (query.text, query.timeout, params) == ("RETURN $x", 30, {"x": 1})


@pytest.mark.parametrize("skip", ["true", "false"])
def test_optimize_all_retrieves_unlocked_and_keeps_saves_made_meanwhile(
        world, monkeypatch, skip):
    a = world["client"](world["alice"])
    locked = []

    def retrieve(cfg, label):
        got = m._WRITE_LOCK.acquire(timeout=1)
        locked.append(not got)
        if got:
            try:
                if label == "lung":                     # a human saves during the run
                    df = pd.read_csv(m._out("s1", world["alice"]), dtype=str,
                                     keep_default_na=False)
                    df.at[0, "UMLS"] = "HUMAN"
                    store.save_output(world["layer"], df)
            finally:
                m._WRITE_LOCK.release()
        return []

    class Graph:
        def optimize_selection(self, mentions, **kw):
            return {"selections": {"0": "G0", "1": "G1"}, "edges_before": 0, "edges_after": 0}
    monkeypatch.setattr(m, "_retrieve_fused", retrieve)
    monkeypatch.setattr(m, "resolve_graph_client", lambda cfg, pool: Graph())
    assert _save(a, "", idx=1).status_code in (200, 400)
    world["layer"].parent.mkdir(parents=True, exist_ok=True)
    store.init_output(world["layer"], _read(world["root"] / "s1" / "input.csv"),
                      ["UMLS"], "Alice")
    r = a.post(f"/api/sessions/s1/graph/optimize-all?skip_annotated={skip}")
    assert r.status_code == 200, r.text
    assert locked and not any(locked)
    assert list(_read(world["layer"])["UMLS"]) == ["HUMAN", "G1"]
    assert r.json()["mentions_written"] == 1


def test_validation_errors_do_not_echo_input(world):
    r = world["client"]().post("/api/auth/session", json={"id_token": "s" * 4097})
    assert r.status_code == 422
    assert "ssss" not in r.text


@pytest.mark.parametrize("hosted, expected", [("1", "404 404 404"), ("", "200 200 200")])
def test_api_docs_are_off_on_a_hosted_server(hosted, expected):
    code = ("from fastapi.testclient import TestClient; from api.main import app; "
            "c = TestClient(app); "
            "print(*[c.get(p).status_code for p in ('/docs', '/redoc', '/openapi.json')])")
    env = {**os.environ, "HELIX_HOSTED": hosted, "HELIX_AUTH": "",
           "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == expected, out.stderr


# search server

@pytest.fixture
def kb_server():
    sys.path.insert(0, str(ROOT / "kb"))
    from kb import server
    return server


@pytest.mark.parametrize("route", ["/query", "/query/dense", "/query/lexical"])
def test_search_server_refuses_long_labels_and_bad_bodies(kb_server, monkeypatch, route):
    monkeypatch.setattr(kb_server, "_cached_search", lambda *a: [])
    monkeypatch.setattr(kb_server, "lexical", object())
    c = kb_server.app.test_client()
    assert c.post(route, json={"label": "x" * 256}).status_code == 200
    assert c.post(route, json={"label": "x" * 257}).status_code == 400
    assert c.post(route, json=["x"]).status_code == 400
    assert c.post(route, json={"label": "x", "top_k": "many"}).status_code == 400


def test_search_server_cache_is_small_by_default(kb_server):
    assert "KB_CACHE_MAX" not in os.environ
    assert kb_server._CACHE_MAX == 5000


def test_search_server_limits_request_bodies(kb_server, monkeypatch, tmp_path):
    import waitress
    seen = {}

    class Fake:
        metadata, use_adapter = [], False

        def __init__(self, **kw):
            pass

        def load_index(self, path):
            return {}

        def warm_up(self):
            pass
    cfg = tmp_path / "c.yaml"
    cfg.write_text("lexical:\n  enabled: false\n")
    monkeypatch.setattr(kb_server, "SAPBERTIndexSearcher", Fake)
    monkeypatch.setattr(kb_server, "_parse_args", lambda: Namespace(config=str(cfg)))
    monkeypatch.setattr(kb_server, "_resolve_config", lambda a: dict(
        index_path="x", adapter_path=None, adapter_name=None, host="127.0.0.1", port=1))
    monkeypatch.setattr(waitress, "serve", lambda *a, **k: seen.update(k))
    monkeypatch.delenv("KB_AUTH_TOKEN", raising=False)
    kb_server.main()
    assert seen["max_request_body_size"] == 65536


# ── 7. tokens and sessions ───────────────────────────────────────────────────

def _payload(**over):
    return {"sub": "u1", "email": "a@x.org", "email_verified": True, "name": "A",
            "iss": "https://securetoken.google.com/proj-1", "auth_time": int(time.time()),
            "firebase": {"sign_in_provider": "google.com"}, **over}


@pytest.fixture
def firebase(monkeypatch):
    import google.oauth2.id_token as gid
    monkeypatch.setenv("HELIX_FIREBASE_PROJECT_ID", "proj-1")
    state = {"payload": _payload(), "calls": 0}

    def verify(token, request, audience=None, **kw):
        state["calls"] += 1
        return state["payload"]
    monkeypatch.setattr(gid, "verify_firebase_token", verify)
    return state


@pytest.mark.parametrize("token", ["", "abc", "a.b", "a.b.c.d", "a..c", "a b.c.d", "a.b.c\n"])
def test_non_jwt_strings_are_refused_before_verification(firebase, token):
    with pytest.raises(idtoken.IdTokenError):
        idtoken.verify_id_token(token)
    assert firebase["calls"] == 0


def test_overlong_tokens_are_refused_before_verification(firebase):
    with pytest.raises(idtoken.IdTokenError):
        idtoken.verify_id_token("a." + "b" * 4096 + ".c")
    assert firebase["calls"] == 0


@pytest.mark.parametrize("age, ok", [(0, True), (290, True), (302, False), (3600, False)])
def test_sign_in_must_be_recent(firebase, age, ok):
    firebase["payload"] = _payload(auth_time=int(time.time()) - age)
    if ok:
        assert idtoken.verify_id_token("a.b.c")["uid"] == "u1"
    else:
        with pytest.raises(idtoken.IdTokenError):
            idtoken.verify_id_token("a.b.c")


@pytest.mark.parametrize("value", [None, "now", True])
def test_sign_in_time_is_required(firebase, value):
    firebase["payload"] = _payload(auth_time=value)
    with pytest.raises(idtoken.IdTokenError):
        idtoken.verify_id_token("a.b.c")


def test_google_certificates_are_cached(monkeypatch):
    import google.auth.transport.requests as greq
    import google.oauth2.id_token as gid
    monkeypatch.setenv("HELIX_FIREBASE_PROJECT_ID", "proj-1")
    idtoken._CERT_CACHE.clear()
    fetched, clock, status = [], [1000.0], [200]

    class Response:
        headers = {"cache-control": "public, max-age=100, must-revalidate"}
        data = b"{}"

        def __init__(self):
            self.status = status[0]

    def parent_call(self, url, method="GET", body=None, headers=None, timeout=120, **kw):
        fetched.append(url)
        return Response()
    monkeypatch.setattr(greq.Request, "__call__", parent_call)
    monkeypatch.setattr(idtoken.time, "monotonic", lambda: clock[0])

    def verify(token, request, audience=None, **kw):
        request("https://certs.test/x509")
        return _payload()
    monkeypatch.setattr(gid, "verify_firebase_token", verify)

    status[0] = 503                                    # failures are not cached
    idtoken.verify_id_token("a.b.c")
    status[0] = 200
    idtoken.verify_id_token("a.b.c")
    idtoken.verify_id_token("a.b.c")
    assert len(fetched) == 2
    clock[0] += 101
    idtoken.verify_id_token("a.b.c")
    assert len(fetched) == 3
    idtoken._CERT_CACHE.clear()


def _set_session_times(token, **columns):
    conn = userdb.connect()
    with conn:
        for column, value in columns.items():
            conn.execute(f"UPDATE auth_sessions SET {column} = ? WHERE token_hash = ?",
                         (value, userdb.token_hash(token)))
    conn.close()


def _ago(hours):
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")


def test_idle_sessions_expire_after_a_day(make_user):
    u = make_user("a@x.org")
    token = userdb.create_auth_session(u.id)
    _set_session_times(token, last_seen_at=_ago(25))
    assert userdb.user_for_token(token) is None


def test_use_keeps_a_session_alive(make_user):
    u = make_user("a@x.org")
    token = userdb.create_auth_session(u.id)
    _set_session_times(token, created_at=_ago(72), last_seen_at=_ago(23))
    assert userdb.user_for_token(token).id == u.id
    conn = userdb.connect()
    seen = conn.execute("SELECT last_seen_at FROM auth_sessions").fetchone()[0]
    conn.close()
    assert seen > _ago(0.1)


def test_sessions_from_before_the_upgrade_age_from_creation(make_user):
    u = make_user("a@x.org")
    token = userdb.create_auth_session(u.id)
    _set_session_times(token, created_at=_ago(25), last_seen_at=None)
    assert userdb.user_for_token(token) is None


def test_a_busy_database_does_not_sign_people_out(make_user):
    u = make_user("a@x.org")
    token = userdb.create_auth_session(u.id)
    _set_session_times(token, last_seen_at=_ago(2))
    writer = userdb.connect()
    writer.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        assert userdb.user_for_token(token).id == u.id
        assert time.monotonic() - started < 2
    finally:
        writer.rollback()
        writer.close()


def test_new_sign_in_ends_earlier_sessions(make_user):
    a, b = make_user("a@x.org"), make_user("b@x.org")
    first, other = userdb.create_auth_session(a.id), userdb.create_auth_session(b.id)
    second = userdb.create_auth_session(a.id)
    assert userdb.user_for_token(first) is None
    assert userdb.user_for_token(second).id == a.id
    assert userdb.user_for_token(other).id == b.id


def test_sign_in_ends_the_session_in_the_browser(world, monkeypatch):
    admin_client = world["client"](world["admin"])
    old = admin_client.cookies.get("helix_session")
    monkeypatch.setattr(idtoken, "verify_id_token", lambda t: {
        "uid": "u-alice", "email": "alice@x.org", "email_verified": True,
        "name": "Alice", "provider": "google.com"})
    assert admin_client.post("/api/auth/session", json={"id_token": "a.b.c"}).status_code == 200
    assert userdb.user_for_token(old) is None


# ── found in review ──────────────────────────────────────────────────────────

class _OneRowGraph:
    def optimize_selection(self, mentions, **kw):
        return {"selections": {"0": "G0"}, "edges_before": 0, "edges_after": 0}


@pytest.mark.parametrize("route, params", [
    ("graph/optimize-all", ""), ("auto-annotate", ""),
])
@pytest.mark.parametrize("change", ["deleted", "edited"])
def test_bulk_runs_write_nothing_if_the_session_changed_meanwhile(
        world, monkeypatch, route, params, change):
    a = world["client"](world["alice"])
    config = world["root"] / "s1" / "session.json"

    def interfere():
        if change == "deleted":
            import shutil
            shutil.rmtree(world["root"] / "s1", ignore_errors=True)
        else:
            data = json.loads(config.read_text())
            data["kbs"][0]["name"] = "OTHER"
            config.write_text(json.dumps(data))

    def retrieve(cfg, label):
        interfere()
        return []

    def query(self, label):
        interfere()
        return [SimpleNamespace(id="C9", score=1.0, semantic_groups="")]
    monkeypatch.setattr(m, "_retrieve_fused", retrieve)
    monkeypatch.setattr(m, "resolve_graph_client", lambda cfg, pool: _OneRowGraph())
    monkeypatch.setattr(m.KBClient, "query", query)
    r = a.post(f"/api/sessions/s1/{route}{params}")
    assert r.status_code == (404 if change == "deleted" else 409), r.text
    assert decisions.list_decisions("s1") == []
    if change == "deleted":
        assert not (world["root"] / "s1" / "annotations").exists()


@pytest.mark.parametrize("url", [
    "http://Model.Internal:8000/v1", "http://model.internal:8000/a/./v1"])
def test_hosted_server_key_matches_the_url_as_typed(llm_env, monkeypatch, url):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "model.internal:8000")
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", url)
    monkeypatch.setattr(m, "_RERANKERS", {})
    r = m._get_reranker("m", 5, None, None, provider="openai", base_url=url)
    assert r.base_url == url and r._api_key == "sk-test-server"


def test_large_documents_can_still_be_graphed(world, monkeypatch):
    class Graph:
        def document_graph(self, cuis):
            return SimpleNamespace(to_dict=lambda: {"nodes": cuis, "edges": []})
    monkeypatch.setattr(m, "resolve_graph_client", lambda cfg, pool: Graph())
    r = world["client"](world["alice"]).post(
        "/api/sessions/s1/graph/document", json={"cuis": [f"C{i}" for i in range(600)]})
    assert r.status_code == 200 and len(r.json()["nodes"]) == 600


def test_eval_client_trims_long_context(monkeypatch):
    sys.path.insert(0, str(ROOT / "eval"))
    from helix_api import HelixAPI
    sent = []
    api = HelixAPI("http://x")
    api._cfg["s"] = {"kbs": []}
    monkeypatch.setattr(api, "_post", lambda url, body: sent.append(body) or {})
    api.candidates("s", "x", "K", "y" * 25_000)
    api.candidates("s", "x", "K", None)
    assert [None if b["context"] is None else len(b["context"]) for b in sent] == [20_000, None]


def test_batch_scripts_may_ask_for_retries(llm_env):
    client = _openai(base_url="https://other.test/v1", api_key="k",
                     max_retries=2)._client_lazy()
    assert client.max_retries == 2


@pytest.mark.parametrize("value, expected", [("", "3"), ("5", "5")])
def test_llm_concurrency_setting(value, expected):
    code = "from eltool import llm_reranker as r; print(r.MAX_CONCURRENT_CALLS)"
    env = {**os.environ, "HELIX_LLM_MAX_CONCURRENCY": value, "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == expected, out.stderr


@pytest.mark.parametrize("user_param", [False, True])
def test_export_shows_a_newly_added_kb_column(world, user_param):
    a, boss = world["client"](world["alice"]), world["client"](world["admin"])
    assert _save(a).status_code == 200
    config = world["root"] / "s1" / "session.json"
    data = json.loads(config.read_text())
    data["kbs"].append({"name": "MESH", "endpoint_url": "http://127.0.0.1:1/q"})
    config.write_text(json.dumps(data))
    before = world["layer"].read_bytes()
    r = (boss.get(f"/api/sessions/s1/export?user={world['alice'].id}") if user_param
         else a.get("/api/sessions/s1/export"))
    assert list(_read(io.StringIO(r.text))["MESH"]) == ["", ""]
    assert world["layer"].read_bytes() == before


def test_long_non_ascii_file_names_fit_the_filesystem(world):
    boss = world["client"](world["admin"])
    name = "\u533b" * 150 + ".csv"
    r = boss.post("/api/sessions/parse-file", files={"file": (name, b"t\nx\n")})
    assert r.status_code == 200, r.text
    kept = r.json()["filename"]
    assert kept.endswith(".csv") and len(kept.encode()) <= 150
    made = boss.post("/api/sessions", json={
        "session_name": "s3", "annotator": "x", "tmp_path": r.json()["tmp_path"],
        "original_filename": name, "delimiter": ",", "label_column": "t", "kbs": []})
    assert made.status_code == 200, made.text


def test_a_host_that_cannot_be_encoded_is_refused_cleanly(monkeypatch):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    with pytest.raises(UnsafeURLError):
        check_outbound_url("https://./q")


def test_sign_ins_do_not_queue_behind_a_stuck_certificate_fetch(monkeypatch):
    import google.oauth2.id_token as gid
    monkeypatch.setenv("HELIX_FIREBASE_PROJECT_ID", "proj-1")
    monkeypatch.setattr(idtoken, "CERT_FETCH_TIMEOUT", 0.2)
    idtoken._CERT_CACHE.clear()
    monkeypatch.setattr(gid, "verify_firebase_token",
                        lambda t, request, **kw: request("https://certs.test/x509"))
    outcome = []

    def sign_in():
        try:
            idtoken.verify_id_token("a.b.c")
        except idtoken.IdTokenError as e:
            outcome.append(str(e))
    assert idtoken._CERT_LOCK.acquire(timeout=1)      # another fetch is hanging
    try:
        t = threading.Thread(target=sign_in, daemon=True)
        t.start()
        t.join(2)
        assert outcome and not t.is_alive()
    finally:
        idtoken._CERT_LOCK.release()
