"""Settings for open sign-up and self-service sessions.

Read from the environment on every call, so tests and operators can change a
value without re-importing anything. A blank or non-numeric value means the
default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SelfServiceSettings:
    open_signup: bool
    max_accounts: int
    max_sessions: int
    max_upload_mb: int
    max_rows: int
    max_context_mb: int
    tests_per_hour: int
    calls_per_hour: int
    parallel_calls: int
    max_response_kb: int
    signup_sessions: tuple[str, ...]


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip())
    except ValueError:
        return default


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def settings() -> SelfServiceSettings:
    return SelfServiceSettings(
        open_signup=_flag("HELIX_OPEN_SIGNUP"),
        max_accounts=_int("HELIX_MAX_ACCOUNTS", 200),
        max_sessions=_int("HELIX_SELF_MAX_SESSIONS", 3),
        max_upload_mb=_int("HELIX_SELF_MAX_UPLOAD_MB", 5),
        max_rows=_int("HELIX_SELF_MAX_ROWS", 5000),
        max_context_mb=_int("HELIX_SELF_MAX_CONTEXT_MB", 10),
        tests_per_hour=_int("HELIX_SELF_TESTS_PER_HOUR", 20),
        calls_per_hour=_int("HELIX_SELF_CALLS_PER_HOUR", 20000),
        parallel_calls=_int("HELIX_SELF_PARALLEL_CALLS", 8),
        max_response_kb=_int("HELIX_SELF_MAX_RESPONSE_KB", 2048),
        signup_sessions=tuple(
            p.strip() for p in os.environ.get("HELIX_SIGNUP_SESSIONS", "").split(",")
            if p.strip()),
    )
