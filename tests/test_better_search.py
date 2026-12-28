"""Searching inside the mention's type, more index lists, and abbreviations by their long form."""
import json
import os
import sys
import warnings
from pathlib import Path

import pytest
from starlette.testclient import TestClient

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kb"))
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", "builtin type [Ss]wig", DeprecationWarning)
    import faiss
import numpy as np

import search_sapbert_index as ssi
from type_filter import TypeFilter

DISEASE, NEOPLASM, DRUG = "T047:Disease or Syndrome", "T191:Neoplastic Process", "T121:Pharmacologic Substance"


def unit(angle):
    return [np.cos(angle), np.sin(angle)]


def searcher(rows, index=None):
    """``rows``: (concept, angle to the query, semantic_types)."""
    s = ssi.SAPBERTIndexSearcher()
    s.index = index or faiss.IndexFlatIP(2)
    s.index.add(np.array([unit(a) for _, a, _ in rows], dtype=np.float32))
    s.metadata = [{"entity_id": c, "all_aliases": [c], "semantic_types": t} for c, _, t in rows]
    s.type_filter = TypeFilter(s.metadata)
    s._load_model = lambda: None
    s._generate_single_embedding = lambda *a: np.array([1, 0], dtype=np.float32)
    return s


def ids(results):
    return [r["entity_id"] for r in results]


ROWS = [("DRUG", .1, DRUG), ("DIS", .2, DISEASE), ("CANCER", .3, NEOPLASM), ("UNTYPED", .4, "")]


@pytest.mark.parametrize("given, found", [
    ("T047", ["DIS", "CANCER", "UNTYPED"]),            # a type allows the types below it
    ("Disease or Syndrome", ["DIS", "CANCER", "UNTYPED"]),
    ("T191", ["CANCER", "UNTYPED"]),                   # but not the one above
    ("DISO", ["DIS", "CANCER", "UNTYPED"]),
    ("disease", ["DIS", "CANCER", "UNTYPED"]),
    ("Chemical", ["DRUG", "UNTYPED"]),
    ("something else", ["DRUG", "DIS", "CANCER", "UNTYPED"]),   # unknown: no filter
    (None, ["DRUG", "DIS", "CANCER", "UNTYPED"]),
])
def test_only_fitting_concepts_are_searched(given, found):
    assert ids(searcher(ROWS).search("x", k=10, entity_type=given)) == found


def test_the_type_is_applied_before_the_cut_to_k():
    rows = [(f"DRUG{i}", .01 * i, DRUG) for i in range(50)] + [("DIS", 1.0, DISEASE)]
    assert ids(searcher(rows).search("x", k=1, entity_type="T047")) == ["DIS"]


def test_k_counts_concepts_not_names_inside_a_type():
    rows = [("A", .001 * i, DISEASE) for i in range(30)] + [("B", .5, DISEASE)]
    assert ids(searcher(rows).search("x", k=2, entity_type="T047")) == ["A", "B"]


def test_an_index_without_types_is_not_filtered():
    s = searcher([(c, a, "") for c, a, _ in ROWS])
    assert not s.type_filter.available
    assert s.type_key("T047") is None
    assert len(s.search("x", k=10, entity_type="T047")) == 4


def ivf_searcher():
    """The nearest name sits just across a list border, so one list misses it."""
    quantizer = faiss.IndexFlatIP(2)
    quantizer.add(np.array([unit(-.3), unit(.35)], dtype=np.float32))
    index = faiss.IndexIVFFlat(quantizer, 2, 2, faiss.METRIC_INNER_PRODUCT)
    index.is_trained = True
    s = searcher([("FAR", -.2, DISEASE), ("NEAR", .1, DISEASE), ("DRUG", .15, DRUG)], index)
    s.quantizer, s.nlist = quantizer, 2                # keep the quantizer alive
    return s


def test_searching_more_lists_finds_the_nearer_name():
    s = ivf_searcher()
    s.nprobe = 1
    assert ids(s.search("x", k=1)) == ["FAR"]
    for lists in (0, 32):                              # all; more than there are
        s.nprobe = lists
        assert ids(s.search("x", k=1)) == ["NEAR"]


def test_type_filter_on_an_ivf_index():
    s = ivf_searcher()
    assert ids(s.search("x", k=5, entity_type="T121")) == ["DRUG"]
    assert ids(s.search("x", k=5, entity_type="T047")) == ["NEAR", "FAR"]


def test_loading_an_index_finds_its_lists_and_types(tmp_path):
    import pickle
    s = ivf_searcher()
    faiss.write_index(s.index, str(tmp_path / "i.faiss"))
    (tmp_path / "i_metadata.pkl").write_bytes(pickle.dumps(s.metadata))
    (tmp_path / "i_config.json").write_text(json.dumps({"embedding_dim": 2, "normalized": True}))
    fresh = ssi.SAPBERTIndexSearcher()
    fresh.load_index(str(tmp_path / "i"))
    stats = fresh.get_index_stats()
    assert (stats["lists"], stats["lists_searched"], stats["type_filter"]) == (2, 2, True)


# ── the server ───────────────────────────────────────────────────────────────

@pytest.fixture
def kb(monkeypatch):
    from kb import server
    monkeypatch.setattr(server, "searcher", searcher(ROWS))
    server._dense_cache.clear()
    return server.app.test_client()


@pytest.mark.parametrize("route", ["/query", "/query/dense"])
def test_server_filters_and_says_so(kb, route):
    def ask(**body):
        r = kb.post(route, json={"label": "x", "top_k": 1, **body}).get_json()
        return r["results"][0]["id"], r["type_filter"]
    assert ask() == ("DRUG", None)
    assert ask(type="Disease") == ("DIS", "DISO")
    assert ask() == ("DRUG", None)                     # the cache keeps them apart
    assert ask(type="nonsense") == ("DRUG", None)


@pytest.mark.parametrize("env, file, expected", [(None, {}, 0), (None, {"search": {"nprobe": 8}}, 8),
                                                 ("1", {"search": {"nprobe": 8}}, 1),
                                                 ("0", {"search": {"nprobe": 8}}, 0)])
def test_number_of_lists_setting(monkeypatch, tmp_path, env, file, expected):
    from argparse import Namespace
    from kb import server
    cfg = tmp_path / "c.yaml"
    cfg.write_text(json.dumps(file))
    monkeypatch.setenv("KB_NPROBE", env) if env else monkeypatch.delenv("KB_NPROBE", raising=False)
    args = Namespace(config=str(cfg), index_path="x", adapter_path=None, adapter_name=None, host=None, port=None)
    assert server._resolve_config(args)["nprobe"] == expected


# ── HELIX ────────────────────────────────────────────────────────────────────

@pytest.fixture
def helix(tmp_path, monkeypatch):
    """A session on one document that defines HD; ``sent`` collects the search requests."""
    from api import main
    from eltool import kb_client
    from eltool.config import KBConfig, SessionConfig
    monkeypatch.delenv("HELIX_AUTH", raising=False)
    monkeypatch.delenv("HELIX_HOSTED", raising=False)
    monkeypatch.setattr("eltool.session.SESSIONS_DIR", tmp_path)
    (tmp_path / "ctx").mkdir()
    (tmp_path / "ctx" / "d1.txt").write_text("Huntington disease (HD) is inherited. HD has no cure.")
    (tmp_path / "in.csv").write_text("doc,mention,type\nd1,HD,T047\nd1,cure,\n")
    sent = []

    class Reply:
        status_code, headers = 200, {}
        def raise_for_status(self): pass
        def json(self): return {"results": [{"id": "C1", "label": "one", "score": .9}]}

    monkeypatch.setattr(kb_client.requests, "post", lambda url, **kw: sent.append(kw["json"]) or Reply())

    def make(**kb_settings):
        cfg = SessionConfig(
            session_name="s", annotator="a", input_path=str(tmp_path / "in.csv"), label_column="mention",
            doc_id_col="doc", entity_type_col="type", context_folder=str(tmp_path / "ctx"),
            kbs=[KBConfig(name="UMLS", endpoint_url="http://127.0.0.1:1/query", response_path="results",
                          **kb_settings)])
        monkeypatch.setattr(main, "_load_cfg", lambda name: cfg)
        return TestClient(main.app), sent
    return make


def ask(client, idx, label):
    r = client.post("/api/sessions/s/candidates",
                    json={"label": label, "kb_name": "UMLS", "enable_lexical": False, "row_idx": idx})
    assert r.status_code == 200, r.text
    return r.json()


def test_existing_sessions_search_as_before(helix):
    client, sent = helix()
    assert ask(client, 0, "HD")["searched_as"] is None
    assert sent == [{"label": "HD", "top_k": 10}]


def test_type_and_long_form_are_sent(helix):
    client, sent = helix(search_in_type=True, expand_abbreviations=True)
    assert ask(client, 0, "HD")["searched_as"] == "Huntington disease"
    ask(client, 1, "cure")                             # no type, no abbreviation
    assert sent == [{"label": "Huntington disease", "top_k": 10, "type": "T047"},
                    {"label": "cure", "top_k": 10}]


def test_bad_row_is_refused(helix):
    client, sent = helix(search_in_type=True)
    r = client.post("/api/sessions/s/candidates", json={"label": "HD", "kb_name": "UMLS", "row_idx": 9})
    assert r.status_code == 404 and sent == []
