"""Self-service sessions: strict outbound rules and no server keys (spec §5.6).

A session with a ``session_owners`` row may only reach public https KB and LLM
addresses and encrypted Neo4j, whatever HELIX_URL_ALLOWLIST or hosted mode say,
and never uses the server's own LLM keys. Admin-made sessions are unchanged.
"""
from __future__ import annotations

import json
import socket

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eltool.session as session_mod
from eltool import llm_reranker, userdb
from eltool.config import GraphConnection, KBConfig
from eltool.graph_client import GraphError, Neo4jGraphClient
from eltool.graph_pool import GraphClientPool
from eltool.hosting import UnsafeURLError, check_neo4j_uri, check_outbound_url
from eltool.kb_client import KBClient, fetch_entity
from eltool.llm_reranker import LLMRerankError, LLMReranker, _candidate_dict
from eltool.outbound import ADMIN, OutboundPolicy, policy_for

STRICT = OutboundPolicy(strict=True, owner_id=1)
ADD_KEY = "Add your API key to turn on re-ranking"


def _resolve_to(monkeypatch, *addrs):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ad, port or 0)) for ad in addrs]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "OPENAI_API_KEY", "GEMINI_API_KEY",
              "ANTHROPIC_API_KEY", "HELIX_LLM_ENV_KEY_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_reranker, "_CACHE_DIR", tmp_path / "llm-cache")


@pytest.fixture
def cands():
    return [_candidate_dict({"id": f"C{i}", "label": f"label {i}"}) for i in (1, 2)]


# ── hosting: strict URL checks ───────────────────────────────────────────────

def test_strict_ignores_the_allowlist(monkeypatch):
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "kb:8765,graph:7687")
    _resolve_to(monkeypatch, "172.17.0.1")
    assert check_outbound_url("http://kb:8765/query") == "http://kb:8765/query"
    check_neo4j_uri("bolt://graph:7687")
    with pytest.raises(UnsafeURLError):
        check_outbound_url("http://kb:8765/query", strict=True)
    with pytest.raises(UnsafeURLError):
        check_outbound_url("https://kb:8765/query", strict=True)
    with pytest.raises(UnsafeURLError):
        check_neo4j_uri("neo4j+s://graph:7687", strict=True)


@pytest.mark.parametrize("hosted", [None, "1"])
@pytest.mark.parametrize("url", [
    "http://kb.example.org/query",            # public, but not https
    "https://127.0.0.1/query",
    "https://localhost:8765/query",
    "https://10.0.0.5/query",
    "https://169.254.169.254/latest",
    "https://172.17.0.1:8000/query",          # the DGX tunnel address
    "https://[::1]/query",
])
def test_strict_refuses_http_private_loopback_and_dgx_tunnel_address(monkeypatch, hosted, url):
    if hosted:
        monkeypatch.setenv("HELIX_HOSTED", hosted)
    # a name resolves to the address it would in the lab, a public name to a public one
    _resolve_to(monkeypatch, "127.0.0.1" if "localhost" in url else "93.184.216.34")
    with pytest.raises(UnsafeURLError):
        check_outbound_url(url, strict=True)


def test_strict_refuses_a_name_that_resolves_privately(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34", "172.17.0.1")
    with pytest.raises(UnsafeURLError):
        check_outbound_url("https://kb.example.org/query", strict=True)


@pytest.mark.parametrize("uri", [
    "bolt://graph.example.org:7687", "neo4j://graph.example.org:7687",
    "neo4j+s://127.0.0.1:7687", "bolt+s://10.1.2.3:7687",
])
def test_strict_refuses_unencrypted_neo4j(monkeypatch, uri):
    _resolve_to(monkeypatch, "93.184.216.34")
    with pytest.raises(UnsafeURLError):
        check_neo4j_uri(uri, strict=True)


def test_strict_accepts_public_https_and_neo4j_plus_s(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34")
    assert check_outbound_url("https://kb.example.org/query", strict=True) \
        == "https://kb.example.org/query"
    for scheme in ("neo4j+s", "bolt+s", "neo4j+ssc", "bolt+ssc"):
        assert check_neo4j_uri(f"{scheme}://db.example.org:7687", strict=True) \
            == f"{scheme}://db.example.org:7687"


def test_admin_behaviour_is_unchanged(monkeypatch):
    # local: anything with an allowed scheme
    assert check_outbound_url("http://127.0.0.1:8765/query") == "http://127.0.0.1:8765/query"
    check_neo4j_uri("bolt://localhost:7687")
    # hosted: the allow-list still lets an operator name a private address
    monkeypatch.setenv("HELIX_HOSTED", "1")
    monkeypatch.setenv("HELIX_URL_ALLOWLIST", "172.17.0.1:8000")
    check_outbound_url("http://172.17.0.1:8000/query")
    with pytest.raises(UnsafeURLError):
        check_outbound_url("http://10.0.0.5/query")
    # the server keys still serve admin sessions as before
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-anthropic")
    monkeypatch.setenv("OPENAI_API_KEY", "server-openai")
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", "https://llm.example.org/v1")
    assert LLMReranker(model="m")._api_key == "server-anthropic"
    assert LLMReranker(model="m", provider="openai",
                       base_url="https://llm.example.org/v1")._api_key == "server-openai"


# ── clients carry the policy ─────────────────────────────────────────────────

class _Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, url, **kw):
        self.calls.append(url)
        raise AssertionError("no request may be sent")


def test_kb_client_and_entity_lookup_are_strict_for_self_service(monkeypatch):
    rec = _Rec()
    monkeypatch.setattr("eltool.kb_client.requests.post", rec)
    monkeypatch.setattr("eltool.kb_client.requests.get", rec)
    cfg = KBConfig(name="UMLS", endpoint_url="http://127.0.0.1:8765/query")
    with pytest.raises(UnsafeURLError):
        KBClient(cfg, policy=STRICT).query("lung")
    with pytest.raises(UnsafeURLError):
        fetch_entity(cfg, "C1", policy=STRICT)
    assert rec.calls == []


def test_graph_client_is_strict_for_self_service():
    conn = GraphConnection(uri="bolt://localhost:7687", password="x")
    client = Neo4jGraphClient.from_connection(conn, policy=STRICT)
    with pytest.raises(GraphError, match="not allowed"):
        client.ping()


def test_pool_never_shares_a_strict_client_with_an_admin_one():
    pool = GraphClientPool()
    conn = GraphConnection(uri="bolt://localhost:7687", password="x")
    admin = pool.get(conn)
    strict = pool.get(conn, policy=STRICT)
    assert admin is not strict
    assert pool.get(conn) is admin
    assert pool.get(conn, policy=STRICT) is strict
    assert strict.strict is True and admin.strict is False


# ── LLM keys ────────────────────────────────────────────────────────────────

def test_server_keys_are_never_used_for_self_service(monkeypatch, cands):
    base = "https://llm.example.org/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "server-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "server-gemini")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-anthropic")
    monkeypatch.setenv("HELIX_LLM_ENV_KEY_BASE_URL", base)
    for kw in ({"provider": "openai", "base_url": base}, {"provider": "anthropic"}):
        r = LLMReranker(model="m", allow_server_key=False, **kw)
        assert r._api_key is None
        with pytest.raises(LLMRerankError, match=ADD_KEY):
            r.rank("lung", "", cands)

    # and through the API's reranker cache: an admin instance is never reused
    from api import main
    _resolve_to(monkeypatch, "93.184.216.34")
    main._RERANKERS.clear()
    admin = main._get_reranker("m", 5, None, None, provider="openai", base_url=base)
    assert admin._api_key == "server-openai"
    strict = main._get_reranker("m", 5, None, None, provider="openai", base_url=base,
                                policy=STRICT)
    assert strict is not admin and strict._api_key is None
    with pytest.raises(LLMRerankError, match=ADD_KEY):
        strict.rank("lung", "", cands)


def test_own_key_is_used_for_self_service(cands):
    r = LLMReranker(model="m", api_key="mine", allow_server_key=False)
    assert r._api_key == "mine"


def test_openai_compatible_needs_a_base_url(monkeypatch, cands):
    r = LLMReranker(model="m", provider="openai", api_key="mine", allow_server_key=False)
    with pytest.raises(LLMRerankError, match="Base URL"):
        r.rank("lung", "", cands)


def test_get_reranker_checks_the_base_url_strictly_even_when_not_hosted(monkeypatch):
    from api import main
    main._RERANKERS.clear()
    with pytest.raises(LLMRerankError, match="llm_base_url"):
        main._get_reranker("m", 5, None, "mine", provider="openai",
                           base_url="http://127.0.0.1:11434/v1", policy=STRICT)
    # an admin session on a laptop may still use a local model server
    main._get_reranker("m", 5, None, "mine", provider="openai",
                       base_url="http://127.0.0.1:11434/v1")


# ── policy_for and the routes ────────────────────────────────────────────────

@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path)
    return tmp_path


def test_policy_for_reads_the_owner_row(sessions_dir):
    assert policy_for("lab-session") is ADMIN
    assert ADMIN == OutboundPolicy(strict=False, owner_id=None)
    u = userdb.create_user("owner@example.org", "Owner", "annotator")
    userdb.set_owner("u1-mine", u.id)
    assert policy_for("u1-mine") == OutboundPolicy(strict=True, owner_id=u.id)
    assert policy_for("lab-session") is ADMIN


def _make_session(root, name, kb_url, **extra):
    sdir = root / name
    sdir.mkdir(parents=True)
    inp = sdir / "input.csv"
    pd.DataFrame({"entity_text": ["lung"], "document_id": ["d1"]}).to_csv(inp, index=False)
    cfg = {"session_name": name, "annotator": "a", "input_path": str(inp), "delimiter": ",",
           "label_column": "entity_text",
           "kbs": [{"name": "UMLS", "endpoint_url": kb_url}], **extra}
    (sdir / "session.json").write_text(json.dumps(cfg))


@pytest.fixture
def client(sessions_dir):
    from api.main import app
    return TestClient(app)


class _FakeResp:
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return [{"id": "C1", "label": "lung", "score": 0.9}]


def test_routes_use_strict_rules_for_a_self_service_session(client, sessions_dir, monkeypatch):
    sent = []

    def fake(url, **kw):
        sent.append(url)
        return _FakeResp()

    monkeypatch.setattr("eltool.kb_client.requests.post", fake)
    monkeypatch.setattr("eltool.kb_client.requests.get", fake)
    _make_session(sessions_dir, "lab", "http://127.0.0.1:8765/query")
    _make_session(sessions_dir, "u1-mine", "http://127.0.0.1:8765/query")
    u = userdb.create_user("owner@example.org", "Owner", "annotator")
    userdb.set_owner("u1-mine", u.id)

    body = {"label": "lung", "kb_name": "UMLS", "enable_lexical": False}
    admin = client.post("/api/sessions/lab/candidates", json=body).json()
    assert admin["error"] is None and admin["dense_candidates"]
    n_admin = len(sent)
    own = client.post("/api/sessions/u1-mine/candidates", json=body).json()
    assert own["dense_candidates"] == [] and "blocked" in own["error"]
    assert client.get("/api/sessions/u1-mine/kb/UMLS/entity/C1").status_code == 400
    assert len(sent) == n_admin                 # nothing was sent for the owned session
