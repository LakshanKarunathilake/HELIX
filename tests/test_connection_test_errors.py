"""What a failed connection test tells the caller (plan Task 13 review).

A self-service owner sees a fixed sentence for any failure the code did not
design (a library's or the remote server's text can name hosts, error codes and
urls); designed messages (address refusals, limits, the KB client's own checks)
pass through. An admin's replies are unchanged: the detail.
"""
from __future__ import annotations

import pytest
import requests
from fastapi.testclient import TestClient

import api.main as main
from eltool import limits
from eltool.graph_client import GraphDriverError, GraphError, Neo4jGraphClient
from eltool.hosting import UnsafeURLError

KB = {"kb_config": {"name": "UMLS", "endpoint_url": "https://kb.example.org/query"}}
GRAPH = {"graph": {"uri": "neo4j+s://g.example.org:7687"}}
DETAIL = "SECRET-DETAIL-4711"


@pytest.fixture
def env(auth_env, monkeypatch):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_TESTS_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    limits.reset_for_tests()
    yield auth_env
    limits.reset_for_tests()


def _as(login_as, make_user, role):
    return login_as(TestClient(main.app), make_user(f"{role}@x.org", role, role.title()))


def _kb_fails(monkeypatch, exc):
    def boom(self, label):
        raise exc
    monkeypatch.setattr(main.KBClient, "query", boom)


def _graph_fails(monkeypatch, exc):
    class Fake:
        def ping(self):
            raise exc

        def close(self):
            pass

    monkeypatch.setattr(Neo4jGraphClient, "from_connection", classmethod(lambda cls, *a, **k: Fake()))


KB_FAILURES = [
    requests.HTTPError(f"401 Client Error: Unauthorized for url: https://{DETAIL}.example/q"),
    requests.ConnectionError(f"HTTPSConnectionPool(host='{DETAIL}', port=443): Max retries"),
    ValueError(f"Expecting value: line 1 column 1 {DETAIL}"),
    RuntimeError(DETAIL),
]
GRAPH_FAILURES = [
    GraphDriverError(f"Could not connect to Neo4j at neo4j+s://h:7687: {{code: Neo.ClientError.Security.Unauthorized}} {DETAIL}"),
    GraphDriverError(f"Cypher query failed: {DETAIL}"),
    RuntimeError(DETAIL),
]


@pytest.mark.parametrize("exc", KB_FAILURES)
def test_kb_test_failure_is_generic_for_a_non_admin_and_detailed_for_an_admin(
        env, make_user, login_as, monkeypatch, exc):
    _kb_fails(monkeypatch, exc)
    owner = _as(login_as, make_user, "annotator")
    r = owner.post("/api/kb/test", json=KB)
    assert r.status_code == 200 and r.json() == {"ok": False, "error": main.GENERIC_KB_TEST_ERROR}
    assert DETAIL not in r.text

    admin = _as(login_as, make_user, "admin")
    r = admin.post("/api/kb/test", json=KB)
    assert r.json()["ok"] is False and DETAIL in r.json()["error"]


@pytest.mark.parametrize("exc", GRAPH_FAILURES)
def test_graph_test_failure_is_generic_for_a_non_admin_and_detailed_for_an_admin(
        env, make_user, login_as, monkeypatch, exc):
    _graph_fails(monkeypatch, exc)
    owner = _as(login_as, make_user, "annotator")
    r = owner.post("/api/graph/test", json=GRAPH)
    assert r.status_code == 200 and r.json() == {"ok": False, "error": main.GENERIC_GRAPH_TEST_ERROR}
    assert DETAIL not in r.text

    admin = _as(login_as, make_user, "admin")
    r = admin.post("/api/graph/test", json=GRAPH)
    assert r.json()["ok"] is False and DETAIL in r.json()["error"]


@pytest.mark.parametrize("exc,kind", [
    (UnsafeURLError("Host 'x' resolves to a non-public address"), "kb"),
    (ValueError(limits.TOO_LARGE), "kb"),
    (ValueError("KB redirected to https://elsewhere/; redirects are not followed"), "kb"),
    (limits.LimitExceeded(limits.TOO_MANY_AT_ONCE), "kb"),
    (UnsafeURLError("Could not verify this connection, so it was not made."), "graph"),
    (GraphError("neo4j driver not installed (pip install neo4j)."), "graph"),
])
def test_designed_messages_still_reach_a_non_admin(env, make_user, login_as, monkeypatch, exc, kind):
    owner = _as(login_as, make_user, "annotator")
    if kind == "kb":
        _kb_fails(monkeypatch, exc)
        r = owner.post("/api/kb/test", json=KB)
    else:
        _graph_fails(monkeypatch, exc)
        r = owner.post("/api/graph/test", json=GRAPH)
    assert r.json() == {"ok": False, "error": str(exc)}
