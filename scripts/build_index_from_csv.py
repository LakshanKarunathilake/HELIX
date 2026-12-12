#!/usr/bin/env python
"""Build a search index from a CSV of concept ids and names.

Runs inside the search-server container:

    python scripts/build_index_from_csv.py --csv terms.csv --out /data/out/my-terms \\
        --id-column id --name-column name --alias-column synonyms

One row per concept: an id, a preferred name and, optionally, other names separated by "|".
Several rows may share an id; they become one concept that keeps every name. Rows with no id
or no name are skipped and counted. Each name is embedded with SapBERT (no adapter) and the
result is written as <out>.faiss, <out>_metadata.pkl and <out>_config.json, the files
kb/search_sapbert_index.py loads, in the format of scripts/build_demo_index.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build_demo_index as demo  # noqa: E402
from build_demo_index import MAX_LENGTH, MODEL_NAME, MODEL_REVISION, sapbert_embedder  # noqa: E402,F401
from eltool.mesh import Descriptor  # noqa: E402

ALIAS_SEPARATOR = "|"
DELIMITER_WORDS = {"tab": "\t", "\\t": "\t"}


def read_concepts(csv_path: Path, *, id_column: str, name_column: str,
                  alias_column: str | None, delimiter: str = ",") -> tuple[list[Descriptor], int]:
    """The concepts in file order, and how many rows were skipped.

    A row with an empty id or an empty name is skipped. Rows with the same id are one
    concept: its first name is the preferred one, every other name and alias follows,
    each once (ignoring case).
    """
    if len(delimiter) != 1:
        raise ValueError(f"the delimiter must be one character, not {delimiter!r}")
    names: dict[str, list[str]] = {}
    skipped = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        columns = reader.fieldnames or []
        wanted = [id_column, name_column] + ([alias_column] if alias_column else [])
        for column in wanted:
            if column not in columns:
                raise ValueError(f"column {column!r} is not in {csv_path.name}; "
                                 f"its columns are: {', '.join(columns) or '(none)'}")
        for row in reader:
            concept_id = (row[id_column] or "").strip()
            name = (row[name_column] or "").strip()
            if not concept_id or not name:
                skipped += 1
                continue
            aliases = [a.strip() for a in (row[alias_column] or "").split(ALIAS_SEPARATOR)] \
                if alias_column else []
            terms = names.setdefault(concept_id, [])
            seen = {t.casefold() for t in terms}
            for term in [name, *aliases]:
                if term and term.casefold() not in seen:
                    seen.add(term.casefold())
                    terms.append(term)
    concepts = [Descriptor(ui=concept_id, name=terms[0], terms=tuple(terms), tree_numbers=(),
                           definition="", see_also=())
                for concept_id, terms in names.items()]
    return concepts, skipped


def build_index_from_csv(csv_path: Path, out_prefix: Path, *, id_column: str, name_column: str,
                         alias_column: str | None,
                         embed: Callable[[list[str]], np.ndarray],
                         delimiter: str = ",", batch_size: int = 64) -> dict:
    """Write the index files for ``csv_path`` at ``out_prefix``.

    Returns the index config plus ``entities`` (concepts indexed) and ``skipped_rows``.
    The file is read and checked before anything is embedded or an old index removed.
    """
    concepts, skipped = read_concepts(csv_path, id_column=id_column, name_column=name_column,
                                      alias_column=alias_column, delimiter=delimiter)
    if not concepts:
        raise ValueError(f"no usable rows in {csv_path.name} "
                         f"(skipped {skipped} without an id or a name)")
    config = demo.build_index(concepts, embed, out_prefix, mesh_version="", batch_size=batch_size)
    del config["mesh_version"]            # a MeSH release number means nothing for a CSV
    config["source"] = csv_path.name
    config_path = Path(f"{out_prefix}_config.json")
    demo._write(config_path, lambda tmp: tmp.write_text(json.dumps(config, indent=2),
                                                        encoding="utf-8"))
    return {**config, "entities": len(concepts), "skipped_rows": skipped}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True, help="the CSV file")
    parser.add_argument("--out", type=Path, required=True,
                        help="index path prefix, e.g. /data/out/my-terms")
    parser.add_argument("--id-column", required=True, help="column with the concept id")
    parser.add_argument("--name-column", required=True, help="column with the preferred name")
    parser.add_argument("--alias-column",
                        help='column with other names, separated by "|" (optional)')
    parser.add_argument("--delimiter", default=",",
                        help='column separator: "," (default), ";", or "tab"')
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    if not args.csv.is_file():  # before the model loads and an old index is removed
        raise SystemExit(f"CSV file not found: {args.csv}")
    delimiter = DELIMITER_WORDS.get(args.delimiter, args.delimiter)

    def embed(texts: list[str]) -> np.ndarray:
        """Loads the model on first use, after the CSV has been read and checked."""
        if not hasattr(embed, "model"):
            embed.model = sapbert_embedder(MODEL_NAME, MODEL_REVISION, MAX_LENGTH)
        return embed.model(texts)

    try:
        config = build_index_from_csv(args.csv, args.out, id_column=args.id_column,
                                      name_column=args.name_column,
                                      alias_column=args.alias_column, embed=embed,
                                      delimiter=delimiter, batch_size=args.batch_size)
    except ValueError as error:
        raise SystemExit(f"Cannot build the index: {error}")
    entities, skipped = config["entities"], config["skipped_rows"]
    print(f"Indexed {config['num_entities']} terms to {args.out}: "
          f"{entities} {'entity' if entities == 1 else 'entities'}, "
          f"skipped {skipped} {'row' if skipped == 1 else 'rows'} without an id or a name")


if __name__ == "__main__":
    main()
