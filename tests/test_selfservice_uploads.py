"""Upload limits and pending uploads for self-service sessions (plan Task 7).

A non-admin's ``parse-file`` stops reading at HELIX_SELF_MAX_UPLOAD_MB, refuses
more than HELIX_SELF_MAX_ROWS rows and an unreadable or header-only file, and
leaves no temp file behind on any failure. A pending upload belongs to whoever
made it. The context zip of a non-admin owner is capped by
HELIX_SELF_MAX_CONTEXT_MB. Admins keep today's behaviour.
"""
from __future__ import annotations

import io
import os
import socket
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import userdb
from eltool.session import session_config_path, session_dir

KB = "https://kb.example.org/query"
CSV = b"entity_text,document_id\nlung,d1\nheart,d1\n"
GONE = "Uploaded file not found — please re-upload."
OVER_5 = "That file is over 5 MB. Split it or remove columns you don't need."
MB = 1024 * 1024


@pytest.fixture
def env(auth_env, monkeypatch):
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_MAX_SESSIONS",
              "HELIX_SELF_MAX_UPLOAD_MB", "HELIX_SELF_MAX_ROWS", "HELIX_SELF_MAX_CONTEXT_MB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    up = auth_env / "_uploads"
    up.mkdir()
    monkeypatch.setattr(main, "_TMP", up)

    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)
    return auth_env


@pytest.fixture
def alice(env, make_user):
    return make_user("alice@x.org", "annotator", "Alice")


@pytest.fixture
def bob(env, make_user):
    return make_user("bob@x.org", "annotator", "Bob")


@pytest.fixture
def admin(env, make_user):
    return make_user("admin@x.org", "admin", "The Admin")


def _client(login_as, user):
    return login_as(TestClient(main.app), user)


def _post(c, data: bytes, name="in.csv"):
    return c.post("/api/sessions/parse-file", files={"file": (name, data, "text/csv")})


def _pending() -> list[str]:
    return sorted(p.name for p in main._TMP.iterdir())


def _csv_of_size(n: int) -> bytes:
    """A valid two-column CSV of exactly ``n`` bytes (one long row)."""
    head = b"entity_text,document_id\n"
    return head + b"x" * (n - len(head) - 1) + b"\n"


def _create_body(up: dict, name="mine") -> dict:
    return {"session_name": name, "annotator": "x", "tmp_path": up["tmp_path"],
            "original_filename": up["filename"], "delimiter": up["delimiter"],
            "label_column": "entity_text", "kbs": [{"name": "K", "endpoint_url": KB}]}


# ── the size cap ─────────────────────────────────────────────────────────────

def test_file_at_the_limit_passes_and_one_byte_over_is_413(alice, login_as):
    c = _client(login_as, alice)
    r = _post(c, _csv_of_size(5 * MB))
    assert r.status_code == 200, r.text
    n = len(_pending())
    r = _post(c, _csv_of_size(5 * MB + 1))
    assert r.status_code == 413
    assert r.json()["detail"] == OVER_5
    assert len(_pending()) == n          # the failed upload left nothing


def test_the_cap_follows_the_setting(alice, login_as, monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_UPLOAD_MB", "1")
    c = _client(login_as, alice)
    assert _post(c, _csv_of_size(MB)).status_code == 200
    r = _post(c, _csv_of_size(MB + 1))
    assert r.status_code == 413
    assert r.json()["detail"] == "That file is over 1 MB. Split it or remove columns you don't need."


def test_a_non_admin_upload_is_not_read_whole_into_memory(alice, login_as, monkeypatch):
    sizes = []
    from starlette.datastructures import UploadFile as Upload
    real = Upload.read

    async def spy(self, size=-1):
        sizes.append(size)
        return await real(self, size)
    monkeypatch.setattr(Upload, "read", spy)
    assert _post(_client(login_as, alice), CSV).status_code == 200
    assert sizes and all(0 < s <= MB for s in sizes)


# ── rows and unreadable files ────────────────────────────────────────────────

def test_too_many_rows_is_413(alice, login_as, monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_ROWS", "3")
    c = _client(login_as, alice)
    ok = b"a,b\n" + b"1,2\n" * 3
    assert _post(c, ok).status_code == 200
    n = len(_pending())
    r = _post(c, b"a,b\n" + b"1,2\n" * 4)
    assert r.status_code == 413
    assert "3 rows" in r.json()["detail"]
    assert len(_pending()) == n


@pytest.mark.parametrize("data", [
    b"entity_text,document_id\n",                 # header only
    b"",                                          # empty
    b"\n\n\n",                                    # blank lines
    bytes(range(256)) * 40,                       # binary
    b"\x00\x01\x02\xff\xfe" * 200,                # binary with NULs
    b"PK\x03\x04" + os.urandom(512),              # a zip, not a CSV
])
def test_header_only_and_binary_files_are_400_and_leave_no_temp_file(
        alice, login_as, data):
    c = _client(login_as, alice)
    r = _post(c, data)
    assert r.status_code == 400, r.text
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]
    assert _pending() == []


def test_bom_and_semicolon_delimiter_files_parse(alice, login_as):
    c = _client(login_as, alice)
    r = _post(c, b"\xef\xbb\xbfentity_text;document_id\nlung;d1\nheart;d2\n")
    assert r.status_code == 200, r.text
    assert r.json()["delimiter"] == ";"
    assert r.json()["columns"] == ["entity_text", "document_id"]   # no BOM in the name
    assert r.json()["total_rows"] == 2
    t = _post(c, b"entity_text\tdocument_id\nlung\td1\n", "in.tsv")
    assert t.status_code == 200 and t.json()["delimiter"] == "\t"


def test_duplicate_column_names_are_handled(alice, login_as):
    c = _client(login_as, alice)
    r = _post(c, b"term,term,doc\nlung,x,d1\nheart,y,d2\n")
    assert r.status_code == 200, r.text
    cols = r.json()["columns"]
    assert len(cols) == 3 and len(set(cols)) == 3          # the preview lists them, distinct
    assert len(r.json()["preview"]) == 2


# ── pending uploads belong to their uploader ─────────────────────────────────

def test_a_pending_upload_cannot_be_used_by_another_user(alice, bob, login_as):
    up = _post(_client(login_as, alice), CSV).json()
    b = _client(login_as, bob)
    r = b.post("/api/sessions", json=_create_body(up))
    assert r.status_code == 400 and r.json()["detail"] == GONE
    assert Path(up["tmp_path"]).exists()                    # still alice's
    assert userdb.count_owned(bob.id) == 0
    assert not session_dir(f"u{bob.id}-mine").exists()
    # alice can still use it
    a = _client(login_as, alice)
    assert a.post("/api/sessions", json=_create_body(up)).status_code == 200


def test_an_admins_pending_upload_cannot_be_used_by_a_non_admin(admin, alice, login_as):
    up = _post(_client(login_as, admin), CSV).json()
    r = _client(login_as, alice).post("/api/sessions", json=_create_body(up))
    assert r.status_code == 400 and r.json()["detail"] == GONE


def test_a_file_name_that_mimics_the_prefix_does_not_reach_another_users_file(
        alice, bob, login_as):
    """The user id prefix is written by the server in front of a random part;
    a client file name can only ever appear after it."""
    c = _client(login_as, alice)
    up = _post(c, CSV, f"u{bob.id}-{'0' * 32}_x.csv").json()
    name = Path(up["tmp_path"]).name
    assert name.startswith(f"u{alice.id}-")
    b = _client(login_as, bob)
    assert b.post("/api/sessions", json=_create_body(up)).json()["detail"] == GONE
    # a hand-made file in the upload dir with bob's prefix is bob's, nobody else's
    # prefix confusion: u1- must not match u12-...
    other = main._TMP / f"u{alice.id}2-{'a' * 32}_in.csv"
    other.write_bytes(CSV)
    forged = dict(up, tmp_path=str(other))
    assert c.post("/api/sessions", json=_create_body(forged)).json()["detail"] == GONE
    # and a path that is not a direct child of the upload folder is still refused
    sub = main._TMP / "sub"
    sub.mkdir()
    (sub / name).write_bytes(CSV)
    assert c.post("/api/sessions", json=_create_body(
        dict(up, tmp_path=str(sub / name)))).json()["detail"] == GONE


def test_stale_pending_uploads_are_removed(alice, bob, admin, login_as):
    old_a = _post(_client(login_as, alice), CSV).json()["tmp_path"]
    old_b = _post(_client(login_as, bob), CSV).json()["tmp_path"]
    old_admin = _post(_client(login_as, admin), CSV).json()["tmp_path"]
    fresh = _post(_client(login_as, bob), CSV).json()["tmp_path"]
    ctx = main._TMP / f"{'b' * 32}_ctx.zip"       # an in-flight context upload, not a pending file
    ctx.write_bytes(b"z")
    past = time.time() - 3601
    for p in (old_a, old_b, old_admin, str(ctx)):
        os.utime(p, (past, past))
    _post(_client(login_as, alice), CSV)           # any parse-file run sweeps
    assert not Path(old_a).exists()
    assert not Path(old_b).exists()
    assert Path(fresh).exists()
    assert Path(old_admin).exists()                # admin files are left as today
    assert ctx.exists()


def test_a_file_just_under_an_hour_old_is_kept(alice, login_as):
    c = _client(login_as, alice)
    p = _post(c, CSV).json()["tmp_path"]
    soon = time.time() - 3500
    os.utime(p, (soon, soon))
    _post(c, CSV)
    assert Path(p).exists()


def test_at_most_three_pending_uploads_per_user(alice, bob, login_as):
    a, b = _client(login_as, alice), _client(login_as, bob)
    bobs = _post(b, CSV).json()["tmp_path"]
    paths = []
    for i in range(5):
        paths.append(_post(a, CSV, f"f{i}.csv").json()["tmp_path"])
        t = time.time() - 100 + i                  # distinct, ordered ages
        os.utime(paths[-1], (t, t))
    mine = [p for p in _pending() if p.startswith(f"u{alice.id}-")]
    assert len(mine) <= 3
    assert not Path(paths[0]).exists()             # the oldest went first
    assert Path(paths[-1]).exists()                # the newest always works
    assert Path(bobs).exists()                     # others' files are not touched


def test_a_created_session_uses_up_its_upload(alice, login_as):
    c = _client(login_as, alice)
    up = _post(c, CSV).json()
    assert c.post("/api/sessions", json=_create_body(up)).status_code == 200
    assert not [p for p in _pending() if p.endswith("_in.csv")]


# ── context zip ──────────────────────────────────────────────────────────────

def _zip_bytes(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, d in members:
            zf.writestr(n, d)
    return buf.getvalue()


def _own_session(c) -> str:
    r = c.post("/api/sessions", json=_create_body(_post(c, CSV).json()))
    assert r.status_code == 200, r.text
    return r.json()["session_name"]


def _stored_zip(size: int) -> bytes:
    """A valid zip of about ``size`` bytes (stored, not compressed)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("d1.txt", os.urandom(size))
    return buf.getvalue()


def test_context_zip_over_the_owner_limit_is_413(alice, login_as, monkeypatch):
    c = _client(login_as, alice)
    name = _own_session(c)
    monkeypatch.setenv("HELIX_SELF_MAX_CONTEXT_MB", "1")
    small = c.post(f"/api/sessions/{name}/context",
                   files={"file": ("c.zip", _zip_bytes([("d1.txt", "hello lung")]))})
    assert small.status_code == 200 and small.json() == {"files": 1}
    r = c.post(f"/api/sessions/{name}/context",
               files={"file": ("c.zip", _stored_zip(MB + 10))})
    assert r.status_code == 413
    assert "1 MB" in r.json()["detail"]
    assert [p for p in _pending() if p.endswith("_ctx.zip")] == []
    # the earlier context is still there
    assert (session_dir(name) / "context" / "d1.txt").read_text() == "hello lung"


def test_context_zip_at_the_owner_limit_passes(alice, login_as, monkeypatch):
    c = _client(login_as, alice)
    name = _own_session(c)
    monkeypatch.setenv("HELIX_SELF_MAX_CONTEXT_MB", "1")
    overhead = len(_stored_zip(MB)) - MB           # the zip's own headers
    blob = _stored_zip(MB - overhead)
    assert len(blob) == MB                         # exactly the limit
    r = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", blob)})
    assert r.status_code == 200, r.text


def test_context_zip_owner_only(alice, bob, admin, login_as):
    name = _own_session(_client(login_as, alice))
    z = {"file": ("c.zip", _zip_bytes([("d1.txt", "x")]))}
    assert _client(login_as, bob).post(f"/api/sessions/{name}/context", files=z).status_code == 404
    assert _client(login_as, admin).post(f"/api/sessions/{name}/context", files=z).status_code == 200
    assert _client(login_as, alice).post(f"/api/sessions/{name}/context", files=z).status_code == 200


def _bomb(members: int, each_mb: int) -> bytes:
    """A highly compressible zip: ``members`` files of ``each_mb`` MB of zeros."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(members):
            with zf.open(f"d{i}.txt", "w", force_zip64=True) as f:
                for _ in range(each_mb):
                    f.write(b"\0" * MB)
    return buf.getvalue()


def _nothing_left(name: str) -> None:
    assert not (session_dir(name) / "context").exists()
    assert [p for p in _pending() if p.endswith("_ctx.zip")] == []
    assert not [p for p in session_dir(name).iterdir() if p.name.startswith(".ctx-")]


def test_zip_bomb_is_refused(alice, login_as):
    """Under the 500 MB admin limit but over ten times the owner's upload cap
    (100 MB with the default): refused before anything is written."""
    c = _client(login_as, alice)
    name = _own_session(c)
    blob = _bomb(3, 50)                            # 150 MB uncompressed
    assert len(blob) < 10 * MB                     # passes the 10 MB upload cap
    r = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", blob)})
    assert r.status_code == 400
    assert r.json()["detail"] == f"zip is too large when uncompressed (limit {100 * MB} bytes)"
    _nothing_left(name)


def test_zip_at_the_unpack_limit_passes_for_an_owner(alice, login_as):
    c = _client(login_as, alice)
    name = _own_session(c)
    r = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", _bomb(2, 50))})
    assert r.status_code == 200, r.text            # exactly 100 MB


def test_the_unpack_limit_follows_the_context_setting(alice, login_as, monkeypatch):
    c = _client(login_as, alice)
    name = _own_session(c)
    monkeypatch.setenv("HELIX_SELF_MAX_CONTEXT_MB", "1")
    r = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", _bomb(1, 11))})
    assert r.status_code == 400 and f"limit {10 * MB} bytes" in r.json()["detail"]
    _nothing_left(name)


def _many_members(n: int) -> bytes:
    return _zip_bytes([(f"d{i}.txt", "x") for i in range(n)])


def test_a_zip_with_too_many_members_is_refused(alice, login_as):
    c = _client(login_as, alice)
    name = _own_session(c)
    ok = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", _many_members(5000))})
    assert ok.status_code == 200 and ok.json() == {"files": 5000}
    r = c.post(f"/api/sessions/{name}/context", files={"file": ("c.zip", _many_members(5001))})
    assert r.status_code == 400
    assert r.json()["detail"] == "too many files in zip (limit 5000)"
    assert len(list((session_dir(name) / "context").iterdir())) == 5000   # the old context stays


def test_admin_keeps_the_zip_unpack_limits(admin, login_as):
    """The same bomb and the same member count pass for an admin."""
    c = _client(login_as, admin)
    up = _post(c, CSV).json()
    assert c.post("/api/sessions", json=_create_body(up, "adm-s")).status_code == 200
    r = c.post("/api/sessions/adm-s/context", files={"file": ("c.zip", _bomb(3, 50))})
    assert r.status_code == 200 and r.json() == {"files": 3}
    r = c.post("/api/sessions/adm-s/context", files={"file": ("c.zip", _many_members(5001))})
    assert r.status_code == 200 and r.json() == {"files": 5001}


# ── admins are unchanged ─────────────────────────────────────────────────────

def test_admin_upload_limits_are_unchanged(admin, login_as, monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("HELIX_SELF_MAX_ROWS", "2")
    monkeypatch.setenv("HELIX_SELF_MAX_CONTEXT_MB", "1")
    c = _client(login_as, admin)
    big = b"entity_text,document_id\n" + (b"x" * MB + b",d1\n") * 3     # 3 MB, 3 rows
    r = _post(c, big)
    assert r.status_code == 200 and r.json()["total_rows"] == 3
    r = _post(c, b"entity_text,document_id\n")      # header only passes for an admin, as today
    assert r.status_code == 200 and r.json()["total_rows"] == 0
    assert Path(r.json()["tmp_path"]).exists()
    # an admin creates from a pending file and uploads context past the owner cap
    up = _post(c, CSV).json()
    made = c.post("/api/sessions", json=_create_body(up, "adm-s"))
    assert made.status_code == 200, made.text
    z = c.post("/api/sessions/adm-s/context", files={"file": ("c.zip", _stored_zip(2 * MB))})
    assert z.status_code == 200, z.text
    assert session_config_path("adm-s").exists()


def test_admin_context_limit_is_still_50_mb(admin, login_as, monkeypatch):
    monkeypatch.setattr(main, "MAX_CONTEXT_UPLOAD", 2 * MB)
    c = _client(login_as, admin)
    up = _post(c, CSV).json()
    assert c.post("/api/sessions", json=_create_body(up, "adm-s")).status_code == 200
    r = c.post("/api/sessions/adm-s/context", files={"file": ("c.zip", _stored_zip(3 * MB))})
    assert r.status_code == 413
    assert r.json()["detail"] == "Context zip is larger than 50 MB."
