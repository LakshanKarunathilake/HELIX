"""Open sign-up (HELIX_OPEN_SIGNUP) and the info endpoints that report it."""
import pytest

from eltool import invites, userdb
from eltool.auth import COOKIE_NAME
from tests.test_signin import REFUSAL, admin, claims, client, members, sign_in, two_sessions  # noqa: F401


@pytest.fixture
def open_signup(monkeypatch):
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")


def test_flag_off_still_refuses_new_accounts(admin, sign_in):
    r = sign_in(claims("stranger@x.org"))
    assert (r.status_code, r.json()) == (403, REFUSAL)
    assert userdb.get_user_by_email("stranger@x.org") is None
    assert COOKIE_NAME not in r.headers.get("set-cookie", "")


def test_flag_on_creates_an_annotator(admin, open_signup, sign_in, client):
    r = sign_in(claims("stranger@x.org", uid="uid-s"))
    assert r.status_code == 200
    u = userdb.get_user_by_email("stranger@x.org")
    assert r.json() == {"id": u.id, "email": "stranger@x.org", "name": "New Person",
                        "role": "annotator"}
    assert userdb.get_user_by_uid("uid-s").id == u.id
    assert COOKIE_NAME in r.headers["set-cookie"]
    assert client.get("/api/auth/me").json()["email"] == "stranger@x.org"


def test_new_account_joins_only_existing_signup_sessions(admin, two_sessions, open_signup,
                                                         sign_in, monkeypatch):
    monkeypatch.setenv("HELIX_SIGNUP_SESSIONS", "alpha,missing")
    assert sign_in(claims("stranger@x.org")).status_code == 200
    u = userdb.get_user_by_email("stranger@x.org")
    assert members(u.id) == ["alpha"]


def test_invite_wins_over_open_signup(admin, two_sessions, open_signup, sign_in, monkeypatch):
    monkeypatch.setenv("HELIX_SIGNUP_SESSIONS", "alpha")
    invites.create_invite("new@x.org", "reviewer", ["beta"], admin.id)
    r = sign_in(claims())
    assert r.status_code == 200
    assert r.json()["role"] == "reviewer"
    assert members(userdb.get_user_by_email("new@x.org").id) == ["beta"]


def test_account_cap_refuses_the_next_account(admin, open_signup, sign_in, monkeypatch):
    monkeypatch.setenv("HELIX_MAX_ACCOUNTS", "2")  # the admin plus one more
    assert sign_in(claims("a@x.org", uid="ua")).status_code == 200
    r = sign_in(claims("b@x.org", uid="ub"))
    assert (r.status_code, r.json()) == (403, REFUSAL)
    assert userdb.get_user_by_email("b@x.org") is None
    assert userdb.count_users() == 2


def test_unverified_email_and_other_provider_stay_refused(admin, open_signup, sign_in):
    for c in (claims("a@x.org", verified=False), claims("a@x.org", provider="password"),
              claims("a@x.org", uid="")):
        r = sign_in(c)
        assert (r.status_code, r.json()) == (403, REFUSAL)
    assert userdb.get_user_by_email("a@x.org") is None


def test_deactivated_user_stays_refused(admin, open_signup, sign_in):
    assert sign_in(claims("a@x.org", uid="ua")).status_code == 200
    userdb.set_active(userdb.get_user_by_email("a@x.org").id, False)
    r = sign_in(claims("a@x.org", uid="ua"))
    assert (r.status_code, r.json()) == (403, REFUSAL)


def test_second_sign_in_of_a_new_account_reuses_it(admin, open_signup, sign_in):
    first = sign_in(claims("a@x.org", uid="ua")).json()
    second = sign_in(claims("a@x.org", uid="ua"))
    assert second.status_code == 200
    assert second.json()["id"] == first["id"]
    assert userdb.count_users() == 2


def test_info_reports_open_signup_and_limits_without_secrets(auth_env, client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-do-not-leak")
    off = client.get("/api/info").json()
    assert off["open_signup"] is False
    assert off["limits"] == {"max_sessions": 3, "max_upload_mb": 5, "max_rows": 5000,
                             "max_context_mb": 10}
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    monkeypatch.setenv("HELIX_SELF_MAX_SESSIONS", "4")
    r = client.get("/api/info")
    assert r.json()["open_signup"] is True
    assert r.json()["limits"]["max_sessions"] == 4
    assert "secret-do-not-leak" not in r.text


def test_admin_signup_endpoint_is_admin_only(admin, make_user, login_as, client, two_sessions,
                                             monkeypatch):
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    monkeypatch.setenv("HELIX_MAX_ACCOUNTS", "50")
    monkeypatch.setenv("HELIX_SIGNUP_SESSIONS", "alpha")
    annotator = make_user("ann@x.org", "annotator")
    login_as(client, annotator)
    assert client.get("/api/admin/signup").status_code == 403
    login_as(client, admin)
    r = client.get("/api/admin/signup")
    assert r.status_code == 200
    assert r.json() == {"open_signup": True, "accounts": 2, "max_accounts": 50,
                        "signup_sessions": ["alpha"]}
