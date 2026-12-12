"""The session_owners table and its userdb functions."""
from __future__ import annotations

import sqlite3

import pytest

from eltool import userdb


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("eltool.session.SESSIONS_DIR", tmp_path)
    return tmp_path


def _user(email):
    return userdb.create_user(email, email.split("@")[0], "annotator")


def test_v3_database_is_upgraded(sessions_dir):
    path = sessions_dir / "helix.db"
    raw = sqlite3.connect(path)
    raw.executescript("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer', 'annotator')),
            firebase_uid TEXT UNIQUE, active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL, last_login_at TEXT);
        CREATE TABLE memberships (
            session_name TEXT NOT NULL, user_id INTEGER NOT NULL REFERENCES users(id),
            PRIMARY KEY (session_name, user_id));
        INSERT INTO users (email, name, role, created_at)
            VALUES ('old@x.org', 'Old', 'admin', '2026-01-01T00:00:00+00:00');
        INSERT INTO memberships VALUES ('s1', 1);
        PRAGMA user_version=3;
    """)
    raw.commit()
    raw.close()

    conn = userdb.connect()
    try:
        tables = {r["name"] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "session_owners" in tables
        assert conn.execute("SELECT email FROM users").fetchone()["email"] == "old@x.org"
        assert conn.execute("SELECT session_name FROM memberships").fetchone()[0] == "s1"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == userdb.SCHEMA_VERSION
    finally:
        conn.close()
    assert userdb.SCHEMA_VERSION == 4


def test_owner_roundtrip(sessions_dir):
    u = _user("a@x.org")
    assert userdb.owner_of("u1-demo") is None
    userdb.set_owner("u1-demo", u.id)
    assert userdb.owner_of("u1-demo") == u.id
    userdb.delete_owner("u1-demo")
    assert userdb.owner_of("u1-demo") is None
    userdb.delete_owner("u1-demo")  # deleting a missing owner is not an error


def test_count_owned_and_owned_sessions_are_per_user(sessions_dir):
    a, b = _user("a@x.org"), _user("b@x.org")
    userdb.set_owner("u1-two", a.id)
    userdb.set_owner("u1-one", a.id)
    userdb.set_owner("u2-x", b.id)
    assert userdb.count_owned(a.id) == 2
    assert userdb.count_owned(b.id) == 1
    assert userdb.owned_sessions(a.id) == ["u1-one", "u1-two"]
    assert userdb.owned_sessions(b.id) == ["u2-x"]
    assert userdb.count_owned(999) == 0
    assert userdb.owned_sessions(999) == []


def test_claim_session_slot_respects_the_limit(sessions_dir):
    u = _user("a@x.org")
    assert userdb.claim_session_slot("s-1", u.id, 2) is True
    assert userdb.claim_session_slot("s-2", u.id, 2) is True
    assert userdb.claim_session_slot("s-3", u.id, 2) is False
    assert userdb.count_owned(u.id) == 2
    assert userdb.owner_of("s-3") is None
    assert userdb.is_member("s-3", u.id) is False
    # the successful claims also made the owner a member
    assert userdb.is_member("s-1", u.id) and userdb.is_member("s-2", u.id)


def test_claim_session_slot_without_limit(sessions_dir):
    u = _user("a@x.org")
    for i in range(6):
        assert userdb.claim_session_slot(f"s-{i}", u.id, None) is True
    assert userdb.count_owned(u.id) == 6


def test_count_users_counts_every_row(sessions_dir):
    assert userdb.count_users() == 0
    a = _user("a@x.org")
    _user("b@x.org")
    userdb.set_active(a.id, False)
    assert userdb.count_users() == 2


def test_claim_session_slot_is_atomic_across_threads(sessions_dir):
    import threading
    u = _user("a@x.org")
    results = []

    def go(i):
        results.append(userdb.claim_session_slot(f"s-{i}", u.id, 1))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 1
    assert userdb.count_owned(u.id) == 1


def test_claim_session_slot_refuses_a_taken_name(sessions_dir):
    a, b = _user("a@x.org"), _user("b@x.org")
    assert userdb.claim_session_slot("same", a.id, 3) is True
    assert userdb.claim_session_slot("same", b.id, 3) is False
    assert userdb.owner_of("same") == a.id
    assert userdb.is_member("same", b.id) is False


def test_release_session_slot_undoes_a_claim(sessions_dir):
    u = userdb.create_user("rel@example.org", "Rel", "annotator")
    other = userdb.create_user("other@example.org", "Other", "annotator")
    assert userdb.claim_session_slot("s-1", u.id, 3) is True
    userdb.release_session_slot("s-1", other.id, keep_membership=False)   # not theirs
    assert userdb.owner_of("s-1") == u.id
    userdb.release_session_slot("s-1", u.id, keep_membership=False)
    assert userdb.owner_of("s-1") is None and not userdb.is_member("s-1", u.id)
    assert userdb.count_owned(u.id) == 0
    userdb.add_member("s-2", u.id)
    assert userdb.claim_session_slot("s-2", u.id, 3) is True
    userdb.release_session_slot("s-2", u.id, keep_membership=True)
    assert userdb.owner_of("s-2") is None and userdb.is_member("s-2", u.id)
