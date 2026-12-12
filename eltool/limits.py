"""Per-person limits for self-service users (spec §5.6).

Counts are kept in memory for this process (HELIX runs one worker): a restart
forgets them, which errs on the side of the user. Admins are never limited;
the callers only check non-admins.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from eltool import selfservice

WINDOW_SECONDS = 3600
TOO_MANY_TESTS = "Too many connection tests. Try again later."

# The clock the windows use; tests replace it to move time.
_clock = time.monotonic
_lock = threading.Lock()
_tests: dict[int, deque[float]] = {}


class LimitExceeded(Exception):
    """A per-person limit was reached; the message is for the user."""


def check_test_rate(user_id: int) -> None:
    """Count one KB or graph connection test by ``user_id``.

    Sliding window: raises ``LimitExceeded`` (nothing counted) when the person
    has already made ``tests_per_hour`` tests in the past hour.
    """
    limit = selfservice.settings().tests_per_hour
    now = _clock()
    with _lock:
        stamps = _tests.setdefault(int(user_id), deque())
        while stamps and stamps[0] <= now - WINDOW_SECONDS:
            stamps.popleft()
        if len(stamps) >= limit:
            raise LimitExceeded(TOO_MANY_TESTS)
        stamps.append(now)


def reset_for_tests() -> None:
    """Forget every count."""
    with _lock:
        _tests.clear()
