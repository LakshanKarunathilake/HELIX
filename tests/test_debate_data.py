from eval.debate.data import context_window, doc_relations, independent, sample_docs


def test_sample_takes_whole_documents_until_minimum_and_is_seeded():
    sizes = {f"d{i}": 3 for i in range(20)}
    first = sample_docs(sizes, min_mentions=10, seed=7, exclude=set())
    assert sum(sizes[d] for d in first) == 12          # 4 whole documents
    assert sample_docs(sizes, min_mentions=10, seed=7, exclude=set()) == first
    assert sample_docs(sizes, min_mentions=10, seed=8, exclude=set()) != first


def test_sample_prefix_is_stable_when_the_minimum_shrinks():
    sizes = {f"d{i}": 2 for i in range(20)}
    long = sample_docs(sizes, 20, 1, set())
    assert sample_docs(sizes, 8, 1, set()) == long[:4]


def test_no_minimum_means_every_document_in_the_same_seeded_order():
    sizes = {f"d{i}": 2 for i in range(12)}
    full = sample_docs(sizes, None, 1, set())
    assert sorted(full) == sorted(sizes) and full[:4] == sample_docs(sizes, 8, 1, set())


def test_sample_never_chooses_excluded_documents():
    sizes = {f"d{i}": 1 for i in range(10)}
    got = sample_docs(sizes, 100, 1, {"d3", "d4"})
    assert len(got) == 8 and not {"d3", "d4"} & set(got)


def test_short_text_is_returned_whole():
    assert context_window("abc def", "4-7", limit=100) == "abc def"


def test_long_text_is_windowed_around_the_mention():
    text = "x" * 5000 + " TARGET " + "y" * 5000
    span = f"{5001}-{5007}"
    got = context_window(text, span, limit=400)
    assert "TARGET" in got
    assert len(got) <= 400


def test_window_survives_a_bad_span():
    assert context_window("a" * 900, "oops", limit=100) == "a" * 100


def test_relations_merge_both_directions():
    cuis = {"A": {"c1"}, "B": {"c2"}}
    rel = {"c1": {"c2": {"RO"}}, "c2": {"c1": {"PAR"}}}
    assert doc_relations(["A", "B"], cuis, rel) == [["A", "B", ["PAR", "RO"]]]


def test_no_relation_between_ids_that_are_one_concept():
    cuis = {"D1|9": {"c1", "c9"}, "D1": {"c1"}, "E": {"c9"}, "F": {"c2"}}
    rel = {"c1": {"c9": {"RO"}, "c2": {"RO"}}}
    got = doc_relations(["D1|9", "D1", "E", "F"], cuis, rel)
    pairs = {(a, b) for a, b, _ in got}
    assert ("D1", "D1|9") not in pairs and ("D1|9", "E") not in pairs
    assert ("D1", "F") in pairs and ("D1|9", "F") in pairs


def test_mentions_sharing_text_are_not_independent():
    a = {"text": "NO", "expanded": "nitric oxide"}
    b = {"text": "Nitric Oxide", "expanded": None}
    c = {"text": "aspirin", "expanded": None}
    assert not independent(a, b)
    assert independent(a, c)
