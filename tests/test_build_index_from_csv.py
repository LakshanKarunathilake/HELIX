"""The CSV index builder writes an index the search server can load."""
import importlib.util
import json
import os, sys
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kb"))

with warnings.catch_warnings():  # FAISS's SWIG bindings warn on import
    warnings.filterwarnings("ignore", "builtin type [Ss]wig", DeprecationWarning)
    import faiss
import numpy as np
import pytest

import search_sapbert_index as ssi

_spec = importlib.util.spec_from_file_location(
    "build_index_from_csv",
    Path(__file__).resolve().parent.parent / "scripts" / "build_index_from_csv.py",
)
bic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bic)

_positions: dict[str, int] = {}


@pytest.fixture(autouse=True)
def fresh_positions():
    _positions.clear()


def fake_embed(texts):
    """One-hot per distinct text, so a test may hold at most 32 terms."""
    rows = np.zeros((len(texts), 32), dtype=np.float32)
    for row, text in zip(rows, texts):
        row[_positions.setdefault(text, len(_positions))] = 1
    return rows


def load(prefix):
    searcher = ssi.SAPBERTIndexSearcher()
    searcher.load_index(str(prefix))
    return searcher


def write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def build(tmp_path, text, **kw):
    kw.setdefault("id_column", "id")
    kw.setdefault("name_column", "name")
    kw.setdefault("alias_column", "synonyms")
    csv_path = write_csv(tmp_path / "terms.csv", text)
    prefix = tmp_path / "out" / "terms"
    return bic.build_index_from_csv(csv_path, prefix, embed=fake_embed, **kw), prefix


THREE = (
    "id,name,synonyms\n"
    "C1,Chronic obstructive pulmonary disease,COPD|chronic bronchitis\n"
    "C2,Asthma,\n"
    "C3,Type 2 diabetes,T2DM\n"
)


def test_csv_with_aliases_builds_loadable_files(tmp_path):
    result, prefix = build(tmp_path, THREE)
    for suffix in (".faiss", "_metadata.pkl", "_config.json"):
        assert Path(f"{prefix}{suffix}").is_file()
    assert (result["num_entities"], result["entities"], result["skipped_rows"]) == (6, 3, 0)
    assert result["use_adapter"] is False

    s = load(prefix)
    assert s.index.ntotal == len(s.metadata) == 6
    # the position of a record is the position of its vector
    for i, record in enumerate(s.metadata):
        assert record["index_id"] == i
        expected = fake_embed([record["processed_text"]])[0]
        assert np.allclose(s.index.reconstruct(i), expected)
    pairs = [(r["entity_id"], r["processed_text"]) for r in s.metadata]
    assert pairs == [("C1", "Chronic obstructive pulmonary disease"), ("C1", "COPD"),
                     ("C1", "chronic bronchitis"), ("C2", "Asthma"),
                     ("C3", "Type 2 diabetes"), ("C3", "T2DM")]


def test_records_carry_the_demo_keys_and_a_search_finds_an_alias(tmp_path):
    _, prefix = build(tmp_path, THREE)
    s = load(prefix)
    assert set(s.metadata[0]) == {
        "entity_id", "primary_alias", "all_aliases", "original_aliases", "processed_text",
        "index_id", "semantic_groups", "semantic_types", "definition"}
    entity = s.get_entity_by_id("C1")
    assert entity["primary_alias"] == "Chronic obstructive pulmonary disease"
    assert entity["aliases"] == ["Chronic obstructive pulmonary disease", "COPD", "chronic bronchitis"]
    assert s.get_entity_by_id("nope") is None

    s._load_model = lambda: None
    s._generate_single_embedding = lambda text, n: fake_embed([text])[0]
    top = s.search("COPD", k=3)[0]
    assert (top["entity_id"], top["primary_alias"], top["processed_text"]) == (
        "C1", "Chronic obstructive pulmonary disease", "COPD")


def test_config_is_plain_sapbert_without_an_adapter(tmp_path):
    _, prefix = build(tmp_path, THREE)
    cfg = json.loads(Path(f"{prefix}_config.json").read_text(encoding="utf-8"))
    assert (cfg["use_adapter"], cfg["adapter_path"], cfg["adapter_name"]) == (False, None, None)
    assert (cfg["normalized"], cfg["pooling"], cfg["distinct_entities"]) == (True, "cls", True)
    assert cfg["model_name"] == bic.MODEL_NAME and cfg["model_revision"] == bic.MODEL_REVISION
    assert "mesh_version" not in cfg and cfg["source"] == "terms.csv"


def test_missing_id_or_empty_name_rows_are_skipped_and_reported(tmp_path):
    text = ("id,name,synonyms\n"
            "C1,Asthma,\n"
            ",No id,\n"
            "C2,   ,x\n"
            "  ,  ,\n"
            "C3,Gout,\n")
    result, prefix = build(tmp_path, text)
    assert (result["entities"], result["skipped_rows"], result["num_entities"]) == (2, 3, 2)
    assert [r["entity_id"] for r in load(prefix).metadata] == ["C1", "C3"]


def test_duplicate_ids_share_one_entity_and_keep_every_alias(tmp_path):
    text = ("id,name,synonyms\n"
            "C1,Asthma,Bronchial asthma|asthma\n"
            "C2,Gout,\n"
            "C1,Reactive airway disease,Bronchial asthma|Wheeze\n")
    result, prefix = build(tmp_path, text)
    assert (result["entities"], result["skipped_rows"]) == (2, 0)
    s = load(prefix)
    entity = s.get_entity_by_id("C1")
    assert entity["primary_alias"] == "Asthma"     # the first name stays primary
    assert entity["aliases"] == ["Asthma", "Bronchial asthma", "Reactive airway disease", "Wheeze"]
    assert [r["processed_text"] for r in s.metadata if r["entity_id"] == "C1"] == entity["aliases"]
    assert [r["entity_id"] for r in s.metadata].count("C2") == 1
    assert [r["index_id"] for r in s.metadata] == list(range(len(s.metadata)))


def test_semicolon_delimiter(tmp_path):
    text = "code;term;other names\nC1;Asthma, bronchial;Reactive airway disease|Wheeze\n"
    result, prefix = build(tmp_path, text, delimiter=";", id_column="code",
                           name_column="term", alias_column="other names")
    assert result["entities"] == 1
    assert load(prefix).get_entity_by_id("C1")["aliases"] == [
        "Asthma, bronchial", "Reactive airway disease", "Wheeze"]


def test_no_alias_column_and_a_byte_order_mark(tmp_path):
    csv_path = tmp_path / "terms.csv"
    csv_path.write_bytes("﻿id,name\nC1,Asthma\n".encode("utf-8"))
    prefix = tmp_path / "plain"
    result = bic.build_index_from_csv(csv_path, prefix, id_column="id", name_column="name",
                                      alias_column=None, embed=fake_embed)
    assert result["entities"] == 1
    assert load(prefix).get_entity_by_id("C1")["aliases"] == ["Asthma"]


@pytest.mark.parametrize("text, message", [
    ("id,title\nC1,Asthma\n", "name"),            # the name column is not there
    ("id,name\n,\n", "no usable rows"),            # nothing left after skipping
    ("id,name\n", "no usable rows"),               # a header only
])
def test_unusable_files_fail_before_embedding_and_leave_no_index(tmp_path, text, message):
    def boom(texts):
        raise AssertionError("embedded before the file was checked")
    csv_path = write_csv(tmp_path / "terms.csv", text)
    prefix = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        bic.build_index_from_csv(csv_path, prefix, id_column="id", name_column="name",
                                 alias_column=None, embed=boom)
    assert not list(tmp_path.glob("out*"))


def test_main_builds_with_the_command_line_names(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bic, "sapbert_embedder", lambda *a: fake_embed)
    csv_path = write_csv(tmp_path / "t.csv", "c;n;a\nC1;Asthma;Wheeze\nC2;;\n")
    prefix = tmp_path / "idx"
    bic.main(["--csv", str(csv_path), "--out", str(prefix), "--id-column", "c",
              "--name-column", "n", "--alias-column", "a", "--delimiter", ";"])
    assert load(prefix).get_entity_by_id("C1")["aliases"] == ["Asthma", "Wheeze"]
    out = capsys.readouterr().out
    assert "Indexed 2 terms" in out and "1 entity" in out and "skipped 1 row" in out


def test_main_does_not_load_the_model_for_a_missing_file(tmp_path, monkeypatch):
    def no_model(*a):
        raise AssertionError("model loaded")
    monkeypatch.setattr(bic, "sapbert_embedder", no_model)
    with pytest.raises(SystemExit, match="not found"):
        bic.main(["--csv", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "i"),
                  "--id-column", "id", "--name-column", "name"])
