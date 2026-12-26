from eval.index.mesh_names import mesh_names


def conso(code, name, language="ENG", source="MSH", suppress="N"):
    x = [""] * 18
    x[1], x[11], x[13], x[14], x[16] = language, source, code, name, suppress
    return "|".join(x) + "\n"


def test_english_unsuppressed_mesh_names_once_and_sorted():
    lines = [conso("D2", "Zeta  Two"), conso("D2", "alpha"), conso("D2", "ALPHA"), conso("D1", "one"),
             conso("D1", "ein", language="GER"), conso("D1", "I", suppress="Y"), conso("D1", "uno", source="OMIM")]
    assert list(mesh_names(lines).items()) == [("D2", ["alpha", "zeta two"]), ("D1", ["one"])]
