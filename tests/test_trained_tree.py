import numpy as np
import pytest

pytest.importorskip("sklearn")
from eval.trained import choose, tree  # noqa: E402


def small_corpus():
    data = tree.Corpus.__new__(tree.Corpus)
    row = lambda i, doc, gold: {"id": i, "doc": doc, "text": "cold", "query": "cold", "type": "T", "gold": {gold},
                                "cands": [("A", 0.9), ("B", 0.8)]}
    data.rows = {"train": [row("1", "d1", "A"), row("2", "d2", "B")], "dev": [row("3", "d3", "A")]}
    data.kb, data.adj, data.types, data.similar = {"names": {}, "degree": {}}, {}, ["T"], {}
    data.names = {"A": {"cold"}, "B": {"common cold"}}
    data.set_folds(["d1", "d2"])
    return data


def test_a_training_document_never_counts_its_own_annotation():
    data = small_corpus()
    X, pools = data.features("train", 10)
    share = X[:, tree.FEATURES.index("mem_share")]
    assert share.tolist() == [0.0, 1.0, 1.0, 0.0]          # d1 (answer A) sees only d2's answer B, and the reverse
    dev, _ = data.features("dev", 10)
    assert dev[:, tree.FEATURES.index("mem_share")].tolist() == [0.5, 0.5]


def test_name_overlap_and_accuracy():
    data = small_corpus()
    assert data.similarity("cold", "A") == (1.0, 1.0)
    assert data.similarity("cold", "B")[0] == 0.5
    pools = [[("A", 0.9), ("B", 0.8)], []]
    rows = [{"gold": {"B"}}, {"gold": {"A"}}]
    assert tree.accuracy(np.array([0.1, 0.7]), pools, rows) == 50.0      # an empty list counts as wrong


def test_the_choice_prefers_fewer_requests_near_the_best():
    setting = lambda mean, requests, ranker="T": {"mean": mean, "requests": requests, "ranker": ranker, "lists": "retrieval",
                                                  "nil": "replaced", "base": None, "a": 0.0}
    chosen, best, near = choose.choose([setting(80.0, 900), setting(79.95, 10, "T+S"), setting(79.5, 0)])
    assert (chosen["requests"], best, near) == (10, 80.0, 2)
