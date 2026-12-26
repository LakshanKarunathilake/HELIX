"""Where the evaluation programs find their data. Every location can be set in the environment.

Nothing licensed is in this repository: the UMLS files, the search indexes and everything derived from them stay
under ``HELIX_DATA_ROOT`` (its ``eval/out/`` and ``data/`` are git-ignored here). See eval/README-article.md.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                              # this repository


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


DATA_ROOT = _path("HELIX_DATA_ROOT", ROOT)                              # holds eval/out/: inputs and results
OUT = DATA_ROOT / "eval/out"
UMLS_META = _path("UMLS_META", DATA_ROOT / "data/umls/META")            # MRCONSO, MRREL, MRSTY, MRDEF, MRCUI (2025AA)
SEMGROUPS = _path("UMLS_SEMGROUPS", DATA_ROOT / "data/umls/SemGroups.txt")
INDEXES = _path("SAPBERT_INDEXES", DATA_ROOT / "data/indexes")          # the two name indexes, see INDEX
CDR_PUBTATOR = _path("BC5CDR_PUBTATOR", DATA_ROOT / "data/CDR_Data/CDR.Corpus.v010516")
MESH_ID_MAP = ROOT / "eval/mesh_ids/mesh_old_to_new.json"               # retired MeSH id -> current ids (public)

INDEX = {"umls": INDEXES / "umls_full_2025aa/umls_full_2025aa",         # each: <path>.faiss, _metadata.pkl, _config.json
         "mesh": INDEXES / "full_mesh_eng_adapter/full_mesh_eng_adapter"}
