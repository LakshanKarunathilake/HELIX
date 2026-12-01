import os

import pytest
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def browser_origin(monkeypatch):
    """Test requests carry an Origin header, as a browser's do, so they pass the
    same-origin check. Send ``x-test-no-origin`` to leave it out."""
    monkeypatch.setenv("HELIX_PUBLIC_URL", "http://testserver")
    real = TestClient.request

    def request(self, method, url, *args, headers=None, **kwargs):
        headers = dict(headers or {})
        names = {k.lower() for k in headers}
        if "x-test-no-origin" not in names and "origin" not in names and "referer" not in names:
            headers["origin"] = os.environ.get("HELIX_PUBLIC_URL") or "http://localhost:5173"
        return real(self, method, url, *args, headers=headers, **kwargs)

    monkeypatch.setattr(TestClient, "request", request)


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    """Auth mode on, with the sessions directory (and helix.db) in tmp_path."""
    monkeypatch.setenv("HELIX_AUTH", "1")
    monkeypatch.setattr("eltool.session.SESSIONS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def make_user(auth_env):
    """Create an active user in the test helix.db."""
    from eltool import userdb

    def _make(email, role="annotator", name=None):
        return userdb.create_user(email, name or email.split("@")[0], role)
    return _make


@pytest.fixture
def login_as():
    """Give a TestClient the login cookie of ``user``."""
    from eltool import userdb
    from eltool.auth import COOKIE_NAME

    def _login(client, user):
        client.cookies.set(COOKIE_NAME, userdb.create_auth_session(user.id))
        return client
    return _login
