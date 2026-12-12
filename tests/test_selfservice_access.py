"""Self-service names, ownership access and the session list."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app
from eltool import auth, selfservice, userdb
from eltool.config import SLUG_RE


class Req:
    """The part of a Request the access dependencies read."""
    def __init__(self, user):
        class _S:
            pass
        self.state = _S()
        self.state.user = user


@pytest.fixture
def client():
    return TestClient(app)


# ── names ───────────────────────────────────────────────────────────────────

def test_name_is_prefixed_and_slugged():
    assert selfservice.session_name_for(7, "My Notes!") == "u7-my-notes"


def test_name_is_capped_at_40_characters_of_slug():
    name = selfservice.session_name_for(7, "a" * 80)
    assert name == "u7-" + "a" * 40
    # a cut that ends on a separator is trimmed again
    assert selfservice.session_name_for(7, "a" * 39 + " bbb") == "u7-" + "a" * 39


@pytest.mark.parametrize("text", ["", "   ", "!!!", "---", "___", "日本語", "../", "/"])
def test_empty_or_symbol_only_name_is_refused(text):
    with pytest.raises(ValueError, match="Enter a session name"):
        selfservice.session_name_for(7, text)


@pytest.mark.parametrize("text", ["../x", "a/../b", "..\\x", "/etc/passwd", "x/", "..", "a/b"])
def test_dotdot_and_slashes_cannot_escape(text):
    try:
        name = selfservice.session_name_for(7, text)
    except ValueError:
        return
    assert "/" not in name and "\\" not in name and ".." not in name and "." not in name
    assert name.startswith("u7-") and len(name) > 3
    assert selfservice.session_name_for(7, "../x") == "u7-x"


def test_prefixed_name_matches_slug_re():
    for text in ("My Notes!", "a" * 80, "Zoë café", "x_y-z", "../x"):
        assert SLUG_RE.fullmatch(selfservice.session_name_for(123, text))


def test_display_name_strips_the_prefix():
    assert selfservice.display_name("u7-my-notes") == "my-notes"
    assert selfservice.display_name("u123-x") == "x"
    assert selfservice.display_name("plain") == "plain"
    assert selfservice.display_name("user-x") == "user-x"


# ── access ──────────────────────────────────────────────────────────────────

def _owned(make_user):
    owner = make_user("owner@x.org")
    userdb.set_owner("u1-demo", owner.id)
    return owner


def test_owner_and_admin_pass_owner_access(make_user):
    owner = _owned(make_user)
    admin = make_user("admin@x.org", "admin")
    assert auth.session_owner_access("u1-demo", Req(owner)).id == owner.id
    assert auth.session_owner_access("u1-demo", Req(admin)).id == admin.id
    # an admin also passes for a session that does not exist or has no owner
    assert auth.session_owner_access("nope", Req(admin)).id == admin.id


def test_other_user_gets_404_for_existing_and_missing_sessions_alike(make_user):
    _owned(make_user)
    other = make_user("other@x.org")
    for name in ("u1-demo", "u1-missing", "bad/name", "..", ""):
        with pytest.raises(HTTPException) as e:
            auth.session_owner_access(name, Req(other))
        assert (e.value.status_code, e.value.detail) == (404, "Session not found")
    with pytest.raises(HTTPException) as e:
        auth.session_owner_access("u1-demo", Req(None))
    assert e.value.status_code == 404


def test_owner_access_passes_with_auth_off(monkeypatch):
    monkeypatch.delenv("HELIX_AUTH", raising=False)
    assert auth.session_owner_access("anything", Req(None)) is None
    assert auth.creator_access(Req(None)) is None


def test_reviewer_cannot_create(make_user):
    rev = make_user("rev@x.org", "reviewer")
    with pytest.raises(HTTPException) as e:
        auth.creator_access(Req(rev))
    assert (e.value.status_code, e.value.detail) == (403, "Reviewers cannot create sessions")


def test_annotator_and_admin_may_create(make_user):
    ann, admin = make_user("a@x.org"), make_user("ad@x.org", "admin")
    assert auth.creator_access(Req(ann)).id == ann.id
    assert auth.creator_access(Req(admin)).id == admin.id


# ── session list and users list ─────────────────────────────────────────────

@pytest.fixture
def two_folders(auth_env):
    for n in ("u1-demo", "other"):
        (auth_env / n).mkdir()
        (auth_env / n / "session.json").write_text("{}")
    return auth_env


def test_sessions_list_marks_owned_and_quota(make_user, login_as, client, two_folders):
    ann = make_user("a@x.org")
    userdb.set_owner("u1-demo", ann.id)
    userdb.replace_memberships(ann.id, ["u1-demo"])
    body = login_as(client, ann).get("/api/sessions").json()
    assert body["sessions"] == ["u1-demo"]
    assert body["owned"] == ["u1-demo"]
    assert body["quota"] == {"used": 1, "max": 3}
    assert "owners" not in body


def test_admin_quota_is_null(make_user, login_as, client, two_folders):
    ann, admin = make_user("a@x.org"), make_user("ad@x.org", "admin")
    userdb.set_owner("u1-demo", ann.id)
    body = login_as(client, admin).get("/api/sessions").json()
    assert set(body["sessions"]) == {"u1-demo", "other"}
    assert body["owned"] == []
    assert body["quota"] is None
    assert body["owners"] == {"u1-demo": "a@x.org"}


def test_sessions_list_with_auth_off(monkeypatch, tmp_path, client):
    monkeypatch.delenv("HELIX_AUTH", raising=False)
    monkeypatch.setattr("eltool.session.SESSIONS_DIR", tmp_path)
    body = client.get("/api/sessions").json()
    assert body == {"sessions": []}  # unchanged when there are no accounts


def test_users_list_counts_owned_sessions(make_user, login_as, client):
    admin, ann = make_user("ad@x.org", "admin"), make_user("a@x.org")
    userdb.set_owner("u2-a", ann.id)
    userdb.set_owner("u2-b", ann.id)
    rows = {u["email"]: u for u in login_as(client, admin).get("/api/admin/users").json()}
    assert rows["a@x.org"]["owned_sessions"] == 2
    assert rows["ad@x.org"]["owned_sessions"] == 0
    assert "session_names" in rows["a@x.org"]
