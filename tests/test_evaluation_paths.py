"""The released evaluation code: where it looks for data, and that it names no private location."""
import hashlib
import importlib
import json
import re
from pathlib import Path

from eval import paths

ROOT = Path(__file__).resolve().parents[1]


def test_locations_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HELIX_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("UMLS_META", str(tmp_path / "umls"))
    monkeypatch.delenv("SAPBERT_INDEXES", raising=False)
    try:
        p = importlib.reload(paths)
        assert p.OUT == tmp_path / "eval/out" and p.UMLS_META == tmp_path / "umls"
        assert p.INDEXES == tmp_path / "data/indexes"
        assert p.MESH_ID_MAP == ROOT / "eval/mesh_ids/mesh_old_to_new.json"      # shipped with the code
    finally:
        monkeypatch.undo()
        importlib.reload(paths)


def test_no_program_names_a_home_folder():
    bad = [f"{p.relative_to(ROOT)}:{n}" for p in (ROOT / "eval").rglob("*") if p.suffix in (".py", ".sh", ".md")
           and "out" not in p.relative_to(ROOT).parts
           for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
           if re.search(r"/Users/|/home/|/private/tmp", line)]
    assert not bad


def test_protocols_are_the_ones_whose_checksums_were_logged():
    folder = ROOT / "eval/revision"
    last = {}
    for line in (folder / "PROTOCOL.sha256").read_text().splitlines():
        digest, name = line.split()[:2]
        last[name] = digest
    assert set(last) == {"PROTOCOL.md", "PROTOCOL-2.md"}
    for name, digest in last.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_mesh_table_holds_identifiers_only():
    table = json.loads(paths.MESH_ID_MAP.read_text())
    ids = set(table) | {n for new in table.values() for n in new}
    assert len(table) == 75 and all(re.fullmatch(r"[CD]\d{6,9}", i) for i in ids)
