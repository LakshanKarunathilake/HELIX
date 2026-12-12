"""Self-service settings: read from the environment on every call."""
from __future__ import annotations

import pytest

from eltool import selfservice

_VARS = ("HELIX_OPEN_SIGNUP", "HELIX_MAX_ACCOUNTS", "HELIX_SELF_MAX_SESSIONS",
         "HELIX_SELF_MAX_UPLOAD_MB", "HELIX_SELF_MAX_ROWS", "HELIX_SELF_MAX_CONTEXT_MB",
         "HELIX_SELF_TESTS_PER_HOUR", "HELIX_SELF_CALLS_PER_HOUR",
         "HELIX_SELF_PARALLEL_CALLS", "HELIX_SELF_MAX_RESPONSE_KB", "HELIX_SIGNUP_SESSIONS")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults():
    s = selfservice.settings()
    assert s.open_signup is False
    assert s.max_accounts == 200
    assert s.max_sessions == 3
    assert s.max_upload_mb == 5
    assert s.max_rows == 5000
    assert s.max_context_mb == 10
    assert s.tests_per_hour == 20
    assert s.calls_per_hour == 20000
    assert s.parallel_calls == 8
    assert s.max_response_kb == 2048
    assert s.signup_sessions == ()


def test_env_is_read_on_each_call(monkeypatch):
    assert selfservice.settings().max_sessions == 3
    monkeypatch.setenv("HELIX_SELF_MAX_SESSIONS", "7")
    monkeypatch.setenv("HELIX_OPEN_SIGNUP", "1")
    s = selfservice.settings()
    assert s.max_sessions == 7
    assert s.open_signup is True
    monkeypatch.delenv("HELIX_SELF_MAX_SESSIONS")
    monkeypatch.delenv("HELIX_OPEN_SIGNUP")
    s = selfservice.settings()
    assert s.max_sessions == 3
    assert s.open_signup is False


def test_bad_numbers_fall_back(monkeypatch):
    monkeypatch.setenv("HELIX_SELF_MAX_SESSIONS", "lots")
    monkeypatch.setenv("HELIX_SELF_MAX_ROWS", "")
    monkeypatch.setenv("HELIX_MAX_ACCOUNTS", "   ")
    monkeypatch.setenv("HELIX_SELF_MAX_UPLOAD_MB", "2.5")
    s = selfservice.settings()
    assert s.max_sessions == 3
    assert s.max_rows == 5000
    assert s.max_accounts == 200
    assert s.max_upload_mb == 5


def test_signup_sessions_are_split_and_trimmed(monkeypatch):
    monkeypatch.setenv("HELIX_SIGNUP_SESSIONS", " demo, other ,")
    assert selfservice.settings().signup_sessions == ("demo", "other")
