"""Final-review fixes 5-6: the reranker cache is bounded; annotate-time errors
of a self-service session show designed text only to non-admins.

A failing KB, graph or LLM call of a self-service session returns, to its
non-admin owner, the designed message or a fixed sentence, never the exception
detail (a library's or the remote server's text). Admins see what they saw
before.
"""
from __future__ import annotations

import json
import socket

import pytest
import requests
from fastapi.testclient import TestClient

import api.main as main
from eltool import limits, pinning
from eltool.graph_client import GraphDriverError, GraphError
from eltool.llm_reranker import LLMReranker, LLMRerankError
from eltool.session import session_config_path

KB = "https://kb.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"
SECRET = "SECRET-DETAIL from 10.1.2.3 with token abc"
_BODY = json.dumps([{"id": "C1", "label": "lung", "score": 0.9}]).encode()


# ── 5. the reranker cache ────────────────────────────────────────────────────

def test_reranker_cache_is_a_bounded_lru_that_closes_what_it_drops(monkeypatch):
    main._RERANKERS.clear()
    closed = []
    monkeypatch.setattr(LLMReranker, "close", lambda self: closed.append(self), raising=False)
    first = main._get_reranker("m", 5, None, "k0")
    second = main._get_reranker("m", 5, None, "k1")
    for i in range(2, 64):
        main._get_reranker("m", 5, None, f"k{i}")
    assert len(main._RERANKERS) == 64 and closed == []
    assert main._get_reranker("m", 5, None, "k0") is first      # used: now the newest
    main._get_reranker("m", 5, None, "k64")                     # one too many
    assert len(main._RERANKERS) == 64
    assert closed == [second]                                   # the least recently used
    assert first in main._RERANKERS.values() and second not in main._RERANKERS.values()
    main._RERANKERS.clear()


def test_closing_a_reranker_closes_its_sdk_client():
    class Client:
        closed = False

        def close(self):
            self.closed = True

    r = LLMReranker(model="m", api_key="k")
    c = r._client = Client()
    r.close()
    assert c.closed and r._client is None
    r.close()                                                   # twice is fine


# ── 6. annotate-time error text ─────────────────────────────────────────────

class _Resp:
    status_code = 200

    def __init__(self):
        self.headers: dict = {}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=1, decode_unicode=False):
        yield _BODY

    def close(self):
        pass


class _Session:
    """The pinned session's stand-in: fails (with a detailed library error)
    while ``fail`` is set."""

    fail = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def request(self, verb, url, **kw):
        if _Session.fail:
            raise requests.ConnectionError(f"HTTPSConnectionPool: {SECRET}")
        return _Resp()

    def close(self):
        pass


class _BadGraph:
    def candidate_graph(self, *a, **k):
        raise GraphDriverError(f"Cypher query failed: {SECRET}")

    document_graph = optimize_selection = candidate_graph


class _BadReranker:
    def __init__(self, exc):
        self.exc = exc

    def rank(self, *a, **k):
        raise self.exc


@pytest.fixture
def owned(auth_env, monkeypatch, make_user, login_as):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_CALLS_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)

    def dns(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", dns)
    monkeypatch.setattr(pinning, "pinned_requests_session", lambda url: _Session())
    _Session.fail = False
    limits.reset_for_tests()

    owner = make_user("owner@x.org", "annotator", "Owner")
    admin = make_user("admin@x.org", "admin", "Admin")
    c = login_as(TestClient(main.app), owner)
    r = c.post("/api/sessions/parse-file", files={"file": ("in.csv", CSV, "text/csv")})
    up = r.json()
    r = c.post("/api/sessions", json={
        "session_name": "mine", "annotator": "x", "tmp_path": up["tmp_path"],
        "original_filename": up["filename"], "delimiter": up["delimiter"],
        "label_column": "entity_text",
        "kbs": [{"name": "UMLS", "endpoint_url": KB, "enable_lexical": False}]})
    assert r.status_code == 200, r.text
    name = r.json()["session_name"]
    path = session_config_path(name)
    cfg = json.loads(path.read_text())
    cfg.update(enable_graph=True, doc_id_col="document_id",
               graph={"uri": "neo4j+s://db.example.org:7687", "password": "x"},
               enable_llm_rerank=True, llm_provider="openai",
               llm_base_url="https://llm.example.org/v1", llm_api_key="sk-own")
    path.write_text(json.dumps(cfg))
    yield {"owner": c, "admin": login_as(TestClient(main.app), admin)}, name
    limits.reset_for_tests()


def _no_secret(body) -> None:
    assert "SECRET" not in json.dumps(body)


def test_a_failing_kb_shows_the_owner_generic_text_and_the_admin_the_detail(owned):
    clients, name = owned
    _Session.fail = True
    r = clients["owner"].post(f"/api/sessions/{name}/candidates",
                              json={"label": "lung", "kb_name": "UMLS"})
    assert r.status_code == 200
    assert r.json()["retrieval_errors"]["dense"] == main.GENERIC_KB_CALL_ERROR
    _no_secret(r.json())
    r = clients["owner"].get(f"/api/sessions/{name}/kb/UMLS/entity/C1")
    assert r.status_code == 502 and r.json()["detail"] == main.GENERIC_KB_CALL_ERROR

    r = clients["admin"].post(f"/api/sessions/{name}/candidates",
                              json={"label": "lung", "kb_name": "UMLS"})
    assert SECRET in r.json()["retrieval_errors"]["dense"]
    r = clients["admin"].get(f"/api/sessions/{name}/kb/UMLS/entity/C1")
    assert r.status_code == 502 and r.json()["detail"].startswith("KB unreachable: ")
    assert SECRET in r.json()["detail"]


def test_a_designed_kb_message_is_still_shown(owned, monkeypatch):
    clients, name = owned
    monkeypatch.setenv("HELIX_SELF_CALLS_PER_HOUR", "0")
    r = clients["owner"].post(f"/api/sessions/{name}/candidates",
                              json={"label": "lung", "kb_name": "UMLS"})
    assert r.json()["retrieval_errors"]["dense"] == limits.TOO_MANY_CALLS


def test_a_failing_graph_shows_the_owner_generic_text(owned, monkeypatch):
    clients, name = owned
    monkeypatch.setattr(main, "resolve_graph_client", lambda *a, **k: _BadGraph())
    for route, body in (("graph/candidates", {"ids": ["C1"]}),
                        ("graph/document", {"cuis": ["C1"]}),
                        ("graph/optimize", {"idx": 0, "kb_name": "UMLS"}),
                        ("graph/optimize-all", None)):
        r = clients["owner"].post(f"/api/sessions/{name}/{route}", json=body)
        assert r.status_code == 200, (route, r.text)
        assert r.json()["error"] == main.GENERIC_GRAPH_CALL_ERROR, route
        _no_secret(r.json())
        r = clients["admin"].post(f"/api/sessions/{name}/{route}", json=body)
        assert SECRET in r.json()["error"], route

    def no_graph(*a, **k):
        raise GraphDriverError(f"Could not connect to Neo4j at x: {SECRET}")
    monkeypatch.setattr(main, "resolve_graph_client", no_graph)
    r = clients["owner"].post(f"/api/sessions/{name}/graph/optimize-all")
    assert r.json()["error"] == main.GENERIC_GRAPH_CALL_ERROR

    def designed(*a, **k):
        raise GraphError("This session has no Neo4j connection configured.")
    monkeypatch.setattr(main, "resolve_graph_client", designed)
    r = clients["owner"].post(f"/api/sessions/{name}/graph/candidates", json={"ids": ["C1"]})
    assert r.json()["error"] == "This session has no Neo4j connection configured."


def test_a_failing_llm_shows_the_owner_generic_text(owned, monkeypatch):
    clients, name = owned
    bad = _BadReranker(LLMRerankError(f"LLM request failed: {SECRET}"))
    monkeypatch.setattr(main, "_get_reranker", lambda *a, **k: bad)
    body = {"label": "lung", "kb_name": "UMLS"}
    r = clients["owner"].post(f"/api/sessions/{name}/candidates", json=body)
    assert r.json()["llm"] == {"error": main.GENERIC_LLM_CALL_ERROR}
    r = clients["admin"].post(f"/api/sessions/{name}/candidates", json=body)
    assert SECRET in r.json()["llm"]["error"]

    # the re-ranker's own messages are shown as they are
    for exc in (LLMRerankError(limits.TOO_SLOW, public=True),
                LLMRerankError("Add your API key to turn on re-ranking", public=True)):
        monkeypatch.setattr(main, "_get_reranker", lambda *a, _e=exc, **k: _BadReranker(_e))
        r = clients["owner"].post(f"/api/sessions/{name}/candidates", json=body)
        assert r.json()["llm"] == {"error": str(exc)}


def test_the_reranker_marks_its_own_messages_public():
    r = LLMReranker(model="m", provider="openai", base_url="https://llm.example.org/v1",
                    allow_server_key=False)
    with pytest.raises(LLMRerankError) as e:
        r.rank("lung", "", [{"id": "C1", "label": "lung"}])
    assert e.value.public and str(e.value) == "Add your API key to turn on re-ranking"
    assert LLMRerankError("x").public is False
