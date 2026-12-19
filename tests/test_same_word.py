import pandas as pd

from eltool import graph_client
from eltool.same_word import fill_targets, heads, norm_label, repeats


def test_norm_label_matches_graph_client():
    for x in ["Metformin", "metformin,", "Type-2 DM", "type 2 dm", "  NSAID ", ""]:
        assert norm_label(x) == graph_client._norm_label(x)
    assert norm_label("Type-2 DM") == "type 2 dm"


def _df(rows):
    return pd.DataFrame(rows, columns=["doc", "label"])


def test_heads_group_within_document_ignoring_case_and_punctuation():
    df = _df([("d1", "Metformin"), ("d1", "insulin"), ("d1", "metformin,"), ("d2", "Metformin")])
    assert heads(df, "doc", "label") == {0: 0, 1: 1, 2: 0, 3: 3}


def test_empty_doc_or_label_is_own_head():
    df = _df([("", "x"), ("", "x"), ("d1", "--")])
    assert heads(df, "doc", "label") == {0: 0, 1: 1, 2: 2}


def test_repeats_in_order():
    m = {0: 0, 1: 1, 2: 0, 3: 0}
    assert repeats(m, 0) == [2, 3]
    assert repeats(m, 1) == []


def test_fill_targets():
    df = pd.DataFrame({"UMLS": ["C1", "", "C2", "C3"], "_filled_from": ["", "", "0", ""]})
    assert fill_targets(df, [1, 2, 3], "UMLS") == [1, 2]
    assert fill_targets(df.drop(columns="_filled_from"), [1, 3], "UMLS") == [1]
