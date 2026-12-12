"""Per-person limits for self-service users (spec §5.6).

Counts are kept in memory for this process (HELIX runs one worker): a restart
forgets them, which errs on the side of the user. Admins are never limited;
the callers only check non-admins.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator

from eltool import selfservice

WINDOW_SECONDS = 3600
TOO_MANY_TESTS = "Too many connection tests. Try again later."
TOO_MANY_CALLS = ("Too many requests to your search server, graph or LLM. "
                  "Try again in an hour.")
TOO_MANY_AT_ONCE = ("Too many requests to your search server, graph or LLM "
                    "at once. Try again in a moment.")
TOO_LARGE = "The reply from your server was too large."
# How long a call waits for one of its owner's parallel slots; tests shorten it.
SLOT_WAIT_SECONDS = 5.0

# The clock the windows use; tests replace it to move time.
_clock = time.monotonic
_lock = threading.Lock()
_tests: dict[int, deque[float]] = {}
_calls: dict[int, deque[float]] = {}
_slots: dict[int, threading.BoundedSemaphore] = {}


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


def count_call(owner_id: int) -> None:
    """Count one outbound KB, graph or LLM request of ``owner_id``'s session.

    Sliding window, per owner: raises ``LimitExceeded`` (nothing counted) when
    the owner has already made ``calls_per_hour`` calls in the past hour.
    """
    limit = selfservice.settings().calls_per_hour
    now = _clock()
    with _lock:
        stamps = _calls.setdefault(int(owner_id), deque())
        while stamps and stamps[0] <= now - WINDOW_SECONDS:
            stamps.popleft()
        if len(stamps) >= limit:
            raise LimitExceeded(TOO_MANY_CALLS)
        stamps.append(now)


@contextmanager
def call_slot(owner_id: int) -> Iterator[None]:
    """Hold one of ``owner_id``'s ``parallel_calls`` slots for the block.

    A caller finding them all taken waits up to ``SLOT_WAIT_SECONDS``, then
    gets ``LimitExceeded``. The slot is given back however the block ends.
    An owner's slot count is fixed when their first call is made (or after
    ``reset_for_tests``).
    """
    with _lock:
        sem = _slots.get(int(owner_id))
        if sem is None:
            sem = threading.BoundedSemaphore(max(1, selfservice.settings().parallel_calls))
            _slots[int(owner_id)] = sem
    if not sem.acquire(timeout=SLOT_WAIT_SECONDS):
        raise LimitExceeded(TOO_MANY_AT_ONCE)
    try:
        yield
    finally:
        sem.release()


@contextmanager
def outbound_call(policy) -> Iterator[None]:
    """Wrap one outbound request made under ``policy`` (an OutboundPolicy).

    Strict (self-service): take a slot, then count the call; a refused call is
    neither sent nor counted. Anything else (admin): no limit, as before.
    """
    if not getattr(policy, "strict", False) or policy.owner_id is None:
        yield
        return
    with call_slot(policy.owner_id):
        count_call(policy.owner_id)
        yield


def max_response_bytes() -> int:
    """The most a self-service KB or LLM reply may be, in bytes."""
    return max(1, selfservice.settings().max_response_kb) * 1024


def reset_for_tests() -> None:
    """Forget every count and slot."""
    with _lock:
        _tests.clear()
        _calls.clear()
        _slots.clear()
