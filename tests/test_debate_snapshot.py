import json
from pathlib import Path

import pytest

from eval.debate.data import read_jsonl
from eval.debate.snapshot import (check_baseline, concept_texts, default_out, definitions,
                                  fill_names, hints_path, semantic_types, track_records, write_snapshot)


def conso(cui, text, sab="NCI", code="x", tty="SY", lat="ENG", ts="S", stt="VO", pref="N",
          suppress="N"):
    cols = [cui, lat, ts, "L", stt, "S", pref, "A", "", "", "", sab, tty, code, text, "0",
            suppress, ""]
    return "|".join(cols) + "|"


@pytest.fixture
def meta(tmp_path):
    rows = [conso("C1", "a synonym"),
            conso("C1", "Multiple Sclerosis", ts="P", stt="PF", pref="Y"),
            conso("C1", "MULTIPLE SCLEROSIS"),
            conso("C1", "Sclerose", lat="FRE"),
            conso("C1", "old name", suppress="O"),
            conso("C2", "Mitral entry term", sab="MSH", code="D2", tty="ET"),
            conso("C2", "Mitral Valve Stenosis", sab="MSH", code="D2", tty="MH")]
    rows += [conso("C1", f"syn {i}") for i in range(12)]
    (tmp_path / "MRCONSO.RRF").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (tmp_path / "MRDEF.RRF").write_text(
        "C1|A|AT||CSP|a short definition|N||\nC1|A|AT||MSH|the MeSH definition|N||\n",
        encoding="utf-8")
    (tmp_path / "MRSTY.RRF").write_text(
        "C1|T047|B2|Disease or Syndrome|AT||\nC2|T047|B2|Disease or Syndrome|AT||\n",
        encoding="utf-8")
    return tmp_path


def test_preferred_names_and_a_capped_synonym_list(meta):
    got = concept_texts(meta / "MRCONSO.RRF", umls={"C1"}, mesh={"D2"})
    label, aliases = got["C1"]
    assert label == "Multiple Sclerosis"
    assert len(aliases) == 8 and "Sclerose" not in aliases and "old name" not in aliases
    assert "MULTIPLE SCLEROSIS" not in aliases                # same words as the label
    assert got["D2"][0] == "Mitral Valve Stenosis"


def test_definitions_prefer_mesh_and_types_are_named(meta):
    assert definitions(meta / "MRDEF.RRF", {"C1"})["C1"] == "the MeSH definition"
    names, by_cui = semantic_types(meta / "MRSTY.RRF")
    assert names["T047"] == "Disease or Syndrome" and by_cui["C2"] == {"T047"}


def prepared():
    text = "Alpha (AB) causes beta. AB again."
    rows = [{"document_id": "d1", "entity_span": "7-9", "entity_text": "AB",
             "entity_type": "T047", "gold_cui": "C9"},
            {"document_id": "d1", "entity_span": "18-22", "entity_text": "beta",
             "entity_type": "T047", "gold_cui": "C2"}]
    ms = [{"row": rows[0], "gold": {"C9"}, "expanded": "Alpha", "abbrev": [("C1", 0.9)]},
          {"row": rows[1], "gold": {"C2"}, "expanded": None, "abbrev": [("C2", 0.8), ("C1", 0.1)]}]
    kb = {"cuis": {"C1": {"C1"}, "C2": {"C2"}}, "rel": {"C1": {"C2": {"RO"}}}}
    return {"ms": ms, "kb": kb, "by_doc": {"d1": [0, 1]}}, {"d1": text}


def test_records_hold_evidence_but_no_gold(tmp_path):
    prep, texts = prepared()
    lookup = {"C1": ("One", ["uno"]), "C2": ("Two", [])}
    mentions, docs, gold = track_records(
        "medmentions", prep, texts, ["d1"], lookup, {"C1": "def one"},
        {"T047": "Disease or Syndrome"}, {"C1": {"T047"}})
    assert mentions[0]["id"] == "medmentions:d1:7-9" and mentions[0]["expanded"] == "Alpha"
    assert mentions[0]["type"] == "Disease or Syndrome"
    assert mentions[0]["cands"][0] == {"id": "C1", "label": "One", "aliases": ["uno"],
                                       "types": "Disease or Syndrome",
                                       "type_names": ["Disease or Syndrome"],
                                       "definition": "def one",
                                       "score": 0.9}
    assert docs == [{"doc": "d1", "relations": [["C1", "C2", ["RO"]]]}]
    assert gold == [{"id": mentions[0]["id"], "gold": ["C9"]},
                    {"id": mentions[1]["id"], "gold": ["C2"]}]
    assert "C9" not in json.dumps(mentions) + json.dumps(docs)
    write_snapshot(tmp_path / "s", mentions, docs, gold, {"seed": 1})
    assert read_jsonl(tmp_path / "s" / "gold.jsonl") == gold
    assert "gold" not in (tmp_path / "s" / "mentions.jsonl").read_text()


def test_a_span_annotated_twice_keeps_both_mentions_under_distinct_ids():
    prep, texts = prepared()
    prep["ms"].append(prep["ms"][1])
    prep["by_doc"] = {"d1": [0, 1, 2]}
    mentions, _, gold = track_records("medmentions", prep, texts, ["d1"], {}, {}, {}, {})
    ids = [m["id"] for m in mentions]
    assert ids[1:] == ["medmentions:d1:18-22", "medmentions:d1:18-22#2"]
    assert [g["id"] for g in gold] == ids


def test_a_baseline_that_differs_from_the_paper_stops_the_build():
    check_baseline("t", 59.79, 59.79)
    with pytest.raises(SystemExit):
        check_baseline("t", 59.10, 59.79)


def test_a_dataset_index_checks_its_own_baseline_and_gets_its_own_folder():
    assert hints_path("medmentions", "full", "test").name == "medmentions.full.test.hints.json"
    assert hints_path("bc5cdr-chem", "dataset-{split}", "test").name == \
        "bc5cdr-chem.dataset-test.test.hints.json"
    assert default_out(Path("r"), "full") == Path("r/eval/out/debate/snapshots")
    for index in ("dataset", "dataset-{split}"):
        assert default_out(Path("r"), index) == Path("r/eval/out/debate/snapshots-dataset")


def test_an_older_release_names_only_what_the_current_one_lacks(tmp_path):
    old = tmp_path / "MRCONSO.RRF"
    old.write_text(conso("C0000001", "Old name", pref="Y", ts="P", stt="PF", tty="PT") + "\n"
                   + conso("C0000002", "Retired concept", pref="Y", ts="P", stt="PF", tty="PT") + "\n",
                   encoding="utf-8")
    lookup = {"C0000001": ("Current name", [])}
    got = fill_names(lookup, {"C0000001", "C0000002", "C0000003"}, old)
    assert got == 1
    assert lookup == {"C0000001": ("Current name", []), "C0000002": ("Retired concept", [])}
