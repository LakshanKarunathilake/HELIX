from eval.mesh_ids.build import current_ids


def conso(code, concept, name, tty="MH", source="MSH"):
    x = [""] * 18
    x[9], x[10], x[11], x[12], x[14] = concept, code, source, tty, name
    return "|".join(x)


def test_concept_number_comes_first_then_a_unique_label():
    records = {"C1": {"concept": "M1", "label": {"@value": "[OBSOLETE] one"}}, "C2": {"concept": "M2", "label": "Two"},
               "C3": {"concept": "", "label": "shared"}, "C4": {"error": "timed out"}}
    lines = [conso("D1", "M1", "uno"), conso("D9", "M9", "One"), conso("D2", "M8", "two"),
             conso("D3", "M3", "Shared"), conso("D4", "M4", "shared")]
    known = {"D1", "D2", "D3", "D4", "D9"}
    assert current_ids(records, known, lines) == {"C1": ["D1"], "C2": ["D2"]}


def test_an_id_outside_the_index_or_from_another_source_is_not_used():
    records = {"C1": {"concept": "M1", "label": "one"}}
    assert current_ids(records, set(), [conso("D1", "M1", "one")]) == {}
    assert current_ids(records, {"D1"}, [conso("D1", "M1", "one", source="OMIM")]) == {}
