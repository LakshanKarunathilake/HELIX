"""The names of every MeSH concept in UMLS as the CSV that create_sapbert_index.py reads (columns SourceID, Terms).

English names of source MSH that are not suppressed, lower case, white space collapsed, each once per MeSH id, sorted, joined by "||".

  python -m eval.index.mesh_names MRCONSO.RRF full_mesh_eng.csv
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict


def mesh_names(lines) -> dict[str, list[str]]:
    names: dict[str, set[str]] = defaultdict(set)
    for line in lines:
        x = line.rstrip("\n").split("|")
        if x[11] == "MSH" and x[1] == "ENG" and x[16] == "N":
            name = " ".join(x[14].split()).lower()
            if name:
                names[x[13]].add(name)
    return {code: sorted(terms) for code, terms in names.items()}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m eval.index.mesh_names MRCONSO.RRF out.csv")
    with open(sys.argv[1], encoding="utf-8") as f:
        table = mesh_names(f)
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("SourceID", "Terms"))
        out.writerows((code, "||".join(terms)) for code, terms in table.items())
    print(f"{len(table)} concepts, {sum(map(len, table.values()))} names")
