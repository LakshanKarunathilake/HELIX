"""Per-person limits for self-service users (spec §5.6).

Counts are kept in memory for this process (HELIX runs one worker): a restart
forgets them, which errs on the side of the user. Admins are never limited;
the callers only check non-admins.

Three kinds of outbound call are limited:

* a self-service (strict) session's call: against its owner's hour and
  parallel slots, and against one cap shared by every self-service call
  (``HELIX_SELF_GLOBAL_PARALLEL_CALLS``), so slow servers of a few accounts
  cannot hold every worker thread;
* a non-admin's call on an admin-made session: against that caller's own hour
  and parallel slots (``limit_caller``), not the shared cap;
* anything else (admins, auth off): not limited, as before.
"""
from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import ContextManager, Iterator

from eltool import selfservice

WINDOW_SECONDS = 3600
TOO_MANY_TESTS = "Too many connection tests. Try again later."
TOO_MANY_CALLS = ("Too many requests to your search server, graph or LLM. "
                  "Try again in an hour.")
TOO_MANY_AT_ONCE = ("Too many requests to your search server, graph or LLM "
                    "at once. Try again in a moment.")
TOO_LARGE = "The reply from your server was too large."
TOO_SLOW = "Your server took too long to reply."
TOO_BUSY = ("HELIX is busy with other people's requests to their search servers, "
            "graphs and LLMs. Try again in a moment.")
# How long a call waits for one of its owner's parallel slots; tests shorten it.
SLOT_WAIT_SECONDS = 5.0
# How long a self-service call waits for a place under the shared cap.
GLOBAL_WAIT_SECONDS = 2.0

# The clock the windows use; tests replace it to move time.
_clock = time.monotonic
_lock = threading.Lock()
_tests: dict[int, deque[float]] = {}
_calls: dict[int, deque[float]] = {}
_slots: dict[int, threading.BoundedSemaphore] = {}
# The shared caps: (size, semaphore), remade when the setting changes (a call
# always gives its place back to the semaphore it took it from).
_global: list = [0, None]
_llm: list = [0, None]
# The non-admin caller of an admin-made session's request (``limit_caller``).
_caller: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "helix_limit_caller", default=None)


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


def _shared(cell: list, size: int) -> threading.BoundedSemaphore:
    size = max(1, int(size))
    with _lock:
        if cell[1] is None or cell[0] != size:
            cell[0], cell[1] = size, threading.BoundedSemaphore(size)
        return cell[1]


@contextmanager
def _hold(sem: threading.BoundedSemaphore, wait: float, message: str) -> Iterator[None]:
    if not sem.acquire(timeout=wait):
        raise LimitExceeded(message)
    try:
        yield
    finally:
        sem.release()


def global_slot() -> ContextManager[None]:
    """One place under the cap shared by every self-service outbound call
    (``global_parallel_calls``). Waits up to ``GLOBAL_WAIT_SECONDS``, then
    ``LimitExceeded(TOO_BUSY)``. Admin calls never take one."""
    sem = _shared(_global, selfservice.settings().global_parallel_calls)
    return _hold(sem, GLOBAL_WAIT_SECONDS, TOO_BUSY)


def self_llm_semaphore() -> threading.BoundedSemaphore:
    """The LLM slots of self-service sessions (``llm_parallel``), separate
    from the admin sessions' own, so neither can make the other wait."""
    return _shared(_llm, selfservice.settings().llm_parallel)


@contextmanager
def limit_caller(user_id: int | None) -> Iterator[None]:
    """For the block, outbound calls made under a non-strict policy (an
    admin-made session) count against ``user_id``'s hour and parallel slots.
    ``None`` (an admin, or auth off): no limit."""
    token = _caller.set(None if user_id is None else int(user_id))
    try:
        yield
    finally:
        _caller.reset(token)


@contextmanager
def outbound_call(policy) -> Iterator[None]:
    """Wrap one outbound request made under ``policy`` (an OutboundPolicy).

    Strict (self-service): take one of the owner's slots, then a place under
    the shared cap, then count the call; a refused call is neither sent nor
    counted. Not strict: the same per-person slot and count for the caller set
    by ``limit_caller`` (a non-admin on an admin-made session), without the
    shared cap; with no such caller (an admin, auth off) no limit, as before.
    """
    if getattr(policy, "strict", False):
        if policy.owner_id is None:
            yield
            return
        with call_slot(policy.owner_id), global_slot():
            count_call(policy.owner_id)
            yield
        return
    caller = _caller.get()
    if caller is None:
        yield
        return
    with call_slot(caller):
        count_call(caller)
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
        _global[:] = [0, None]
        _llm[:] = [0, None]
