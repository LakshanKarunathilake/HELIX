"""The create/delete race: an owner's DELETE must never strand or bypass a slot.

``_create_self_service`` claims the slot (the owner row) and creates the session
folder together under the write lock, so a DELETE can never see "owner row but
no folder" for a create in flight. The slow host check runs after that, outside
the lock, with the folder already present. The final writes re-check that the
session still exists. Every interleaving here is forced with Events (no sleeps
decide an outcome).
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as main
from eltool import selfservice, userdb
from eltool.auth import COOKIE_NAME
from eltool.session import session_dir

from tests.test_selfservice_create import (  # noqa: F401  (fixtures + helpers)
    _body, _client, _upload, admin, env, owner,
)

DELETED = "This session was deleted while it was being created. Create it again."
WAIT = 10   # seconds: a safety net so a broken build fails instead of hanging


def _second_client(c: TestClient) -> TestClient:
    """Another connection with the same login (a new login would end the first)."""
    other = TestClient(main.app)
    other.cookies.set(COOKIE_NAME, c.cookies.get(COOKIE_NAME))
    return other


def _folders(env, owner) -> list[str]:
    return sorted(p.name for p in Path(env).glob(f"u{owner.id}-*") if p.is_dir())


def _assert_consistent(env, owner) -> None:
    """(a) folder iff owner row; (b) the quota count matches the folders."""
    folders = _folders(env, owner)
    owned = userdb.owned_sessions(owner.id)
    assert folders == owned, f"folders {folders} vs owner rows {owned}"
    assert userdb.count_owned(owner.id) == len(folders)


class _Create:
    """A create running in a thread, held inside check_self_service_config."""

    def __init__(self, monkeypatch, client, body, *, fail=False):
        self.reached = threading.Event()
        self.go = threading.Event()
        self.response = None
        real = selfservice.check_self_service_config
        first = []

        def held(cfg):
            if first:       # only the create under test is held; later ones run
                return real(cfg)
            first.append(cfg.session_name)
            self.reached.set()
            assert self.go.wait(WAIT), "the test never released the create"
            if fail:
                raise ValueError("a host did not resolve")
            return real(cfg)

        monkeypatch.setattr(selfservice, "check_self_service_config", held)
        self.thread = threading.Thread(target=self._run, args=(client, body))
        self.thread.start()
        assert self.reached.wait(WAIT), "the create never reached the host check"

    def _run(self, client, body):
        self.response = client.post("/api/sessions", json=body)

    def finish(self):
        self.go.set()
        self.thread.join(WAIT)
        assert not self.thread.is_alive()
        return self.response


def test_delete_in_the_host_check_window_leaves_no_orphan(owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    up = _upload(c)
    name = f"u{owner.id}-win"
    create = _Create(monkeypatch, _second_client(c), _body(up, "win"))
    # the folder is already there, so this is a normal delete
    assert session_dir(name).is_dir()
    assert userdb.owner_of(name) == owner.id
    r = c.delete(f"/api/sessions/{name}")
    assert r.status_code == 200, r.text
    resp = create.finish()
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"] == DELETED
    assert not session_dir(name).exists()
    assert userdb.owner_of(name) is None
    _assert_consistent(env, owner)
    assert Path(up["tmp_path"]).is_file()        # kept for a retry
    # and the retry works
    assert c.post("/api/sessions", json=_body(up, "win")).status_code == 200
    _assert_consistent(env, owner)


def test_without_a_delete_the_slow_create_succeeds(owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    create = _Create(monkeypatch, _second_client(c), _body(_upload(c), "calm"))
    resp = create.finish()
    assert resp.status_code == 200, resp.text
    _assert_consistent(env, owner)
    assert _folders(env, owner) == [f"u{owner.id}-calm"]


def test_repeated_delete_in_the_window_cannot_exceed_the_quota(
        owner, login_as, env, monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_SESSIONS", "1")
    c = _client(login_as, owner)
    other = _second_client(c)
    for i in range(3):
        name = f"u{owner.id}-try{i}"
        up = _upload(c)
        create = _Create(monkeypatch, other, _body(up, f"try{i}"))
        assert c.delete(f"/api/sessions/{name}").status_code == 200
        resp = create.finish()
        assert resp.status_code == 409 and resp.json()["detail"] == DELETED
        assert Path(up["tmp_path"]).is_file()
        _assert_consistent(env, owner)
        assert len(_folders(env, owner)) == 0
    # one real session still fits, and a second does not
    r = c.post("/api/sessions", json=_body(_upload(c), "real"))
    assert r.status_code == 200, r.text
    assert c.post("/api/sessions", json=_body(_upload(c), "extra")).status_code == 409
    _assert_consistent(env, owner)
    assert len(_folders(env, owner)) == 1


def test_a_genuinely_stranded_slot_is_still_cleared(owner, login_as, env):
    c = _client(login_as, owner)
    name = f"u{owner.id}-gone"
    # the process died after rmtree and before delete_owner: row, no folder, no create
    assert userdb.claim_session_slot(name, owner.id, 3)
    assert not session_dir(name).exists()
    assert userdb.count_owned(owner.id) == 1
    r = c.delete(f"/api/sessions/{name}")
    assert r.status_code == 200, r.text
    assert userdb.owner_of(name) is None and userdb.count_owned(owner.id) == 0
    _assert_consistent(env, owner)


def test_delete_between_claim_and_mkdir_waits_for_the_lock(owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    up = _upload(c)
    name = f"u{owner.id}-lock"
    target = session_dir(name)
    in_mkdir, release = threading.Event(), threading.Event()
    real_mkdir = Path.mkdir

    def slow_mkdir(self, *a, **k):
        if self == target:
            in_mkdir.set()
            assert release.wait(WAIT), "the test never released mkdir"
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", slow_mkdir)
    results = {}
    creator = threading.Thread(target=lambda: results.update(
        create=_second_client(c).post("/api/sessions", json=_body(up, "lock"))))
    creator.start()
    assert in_mkdir.wait(WAIT)
    deleter = threading.Thread(target=lambda: results.update(
        delete=c.delete(f"/api/sessions/{name}")))
    deleter.start()
    deleter.join(0.5)
    # The claim and the mkdir are one step under the lock: the DELETE is held
    # back, so it cannot clear an owner row whose folder is not there yet.
    assert deleter.is_alive()
    assert "delete" not in results
    assert userdb.owner_of(name) == owner.id
    release.set()
    creator.join(WAIT)
    deleter.join(WAIT)
    assert not creator.is_alive() and not deleter.is_alive()
    assert results["delete"].status_code == 200, results["delete"].text
    assert results["create"].status_code in (200, 409)
    if results["create"].status_code == 409:
        assert results["create"].json()["detail"] == DELETED
    _assert_consistent(env, owner)
    assert not session_dir(name).exists()


def test_a_failing_mkdir_after_the_claim_releases_the_slot(owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    up = _upload(c)
    name = f"u{owner.id}-nodir"
    target = session_dir(name)
    real_mkdir = Path.mkdir

    def failing(self, *a, **k):
        if self == target:
            raise OSError("no space")
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", failing)
    r = c.post("/api/sessions", json=_body(up, "nodir"))
    assert r.status_code == 400, r.text
    assert "no space" not in r.text
    assert userdb.owner_of(name) is None and not userdb.is_member(name, owner.id)
    _assert_consistent(env, owner)
    assert Path(up["tmp_path"]).is_file()
    monkeypatch.setattr(Path, "mkdir", real_mkdir)
    assert c.post("/api/sessions", json=_body(up, "nodir")).status_code == 200


def _snapshot(name):
    d = session_dir(name)
    return {"config": (d / "session.json").read_bytes(), "files": sorted(
        p.name for p in d.iterdir())}


def _recreate(c, name_typed, up_name="B"):
    r = c.post("/api/sessions", json=_body(_upload(c), name_typed))
    assert r.status_code == 200, r.text


def test_a_late_failure_does_not_undo_a_recreated_session(owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    name = f"u{owner.id}-re"
    a = _Create(monkeypatch, _second_client(c), _body(_upload(c), "re"), fail=True)
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    _recreate(c, "re")                      # B: same name, owned, complete
    before = _snapshot(name)
    resp = a.finish()
    assert resp.status_code == 400, resp.text
    assert "did not resolve" in resp.json()["detail"]
    assert userdb.owner_of(name) == owner.id
    assert userdb.is_member(name, owner.id)
    assert _snapshot(name) == before        # B's folder, config and files untouched
    _assert_consistent(env, owner)
    assert c.get(f"/api/sessions/{name}").status_code == 200


def test_a_late_failure_does_not_touch_an_admin_session_of_that_name(
        owner, admin, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    ca = _client(login_as, admin)
    name = f"u{owner.id}-adm"
    a = _Create(monkeypatch, _second_client(c), _body(_upload(c), "adm"), fail=True)
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    r = ca.post("/api/sessions", json=_body(_upload(ca), name))
    assert r.status_code == 200, r.text
    assert userdb.owner_of(name) is None    # an admin session has no owner row
    before = _snapshot(name)
    resp = a.finish()
    assert resp.status_code == 400, resp.text
    assert _snapshot(name) == before
    assert userdb.owner_of(name) is None
    assert userdb.count_owned(owner.id) == 0


def test_a_passing_check_does_not_write_into_a_recreated_session(
        owner, login_as, env, monkeypatch):
    c = _client(login_as, owner)
    name = f"u{owner.id}-tw"
    up = _upload(c)
    a = _Create(monkeypatch, _second_client(c), _body(up, "tw"))
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    _recreate(c, "tw")
    before = _snapshot(name)
    resp = a.finish()
    assert resp.status_code == 409 and resp.json()["detail"] == DELETED
    assert _snapshot(name) == before
    assert Path(up["tmp_path"]).is_file()   # A's upload is left for a retry
    assert userdb.owner_of(name) == owner.id
    _assert_consistent(env, owner)


@pytest.mark.parametrize("fail", [False, True])
def test_owner_row_with_the_folder_gone_is_released_by_the_create(
        owner, login_as, env, monkeypatch, fail):
    import shutil
    c = _client(login_as, owner)
    name = f"u{owner.id}-gone2"
    up = _upload(c)
    a = _Create(monkeypatch, _second_client(c), _body(up, "gone2"), fail=fail)
    shutil.rmtree(session_dir(name))        # the row stays: the folder was lost
    resp = a.finish()
    assert resp.status_code == (400 if fail else 409), resp.text
    assert userdb.owner_of(name) is None and userdb.count_owned(owner.id) == 0
    assert not userdb.is_member(name, owner.id)
    assert Path(up["tmp_path"]).is_file()
    _assert_consistent(env, owner)


def test_the_marker_is_gone_after_a_successful_create(owner, login_as, env):
    c = _client(login_as, owner)
    assert c.post("/api/sessions", json=_body(_upload(c), "ok")).status_code == 200
    d = session_dir(f"u{owner.id}-ok")
    assert (d / "session.json").is_file()
    assert not (d / main._CREATE_MARKER).exists()


def test_a_crashed_creates_leftover_is_cleared_by_the_owners_delete(owner, login_as, env):
    c = _client(login_as, owner)
    name = f"u{owner.id}-crash"
    # the process died after the first locked step: owner row, folder, marker, no config
    assert userdb.claim_session_slot(name, owner.id, 3)
    d = session_dir(name)
    d.mkdir()
    (d / main._CREATE_MARKER).write_text("deadbeef")
    # the name is taken, so a new create is refused rather than blocked for ever
    r = c.post("/api/sessions", json=_body(_upload(c), "crash"))
    assert r.status_code == 409, r.text
    assert c.delete(f"/api/sessions/{name}").status_code == 200
    assert not d.exists() and userdb.owner_of(name) is None
    _assert_consistent(env, owner)
    assert c.post("/api/sessions", json=_body(_upload(c), "crash")).status_code == 200
