"""The live model on near ties (spec 5.10).

When the rankers' first two choices for a mention are within ``near_tie_margin``,
the session's model is asked the prepared round-2 question for that mention, in
the background: the annotator never waits for it. Answers live in one file per
session (``ai_answers.csv``), shared by all annotators. A failed question is
stored as ``unavailable`` and asked again on a later document open, at most
``MAX_ATTEMPTS`` times in all. A question refused here before it is sent (no
free model slot, a call limit) uses no attempt and is not stored: a later
document open asks it again. The error text goes to the server log only.
"""
from __future__ import annotations

import csv
import logging
import os
import queue
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from eltool.llm_reranker import LLMRequestNotSent
from eltool.session import ai_answers_path

logger = logging.getLogger(__name__)

NIL = "NIL"
MAX_CONCURRENT = 2        # model requests at a time per session
MAX_ATTEMPTS = 3          # per row: requests sent, failures included
TIMEOUT_SECONDS = 60.0    # per request


@dataclass
class AiAnswer:
    row_idx: int
    status: str               # "ready" | "unavailable"
    ai_pick: str = ""         # a candidate id or NIL
    ai_hint: str = ""
    ai_confidence: str = ""
    ai_rationale: str = ""
    model: str = ""
    asked_at: str = ""
    ms: int = 0
    attempts: int = 0


COLUMNS = [f.name for f in fields(AiAnswer)]
_ANSWERED = ("ready", "unavailable")


def final_pick(suggested_id: str, ai_pick: str) -> str:
    """The best combination's pick: the model's, unless it said NIL (or nothing)."""
    return ai_pick if ai_pick and ai_pick != NIL else suggested_id


# ── the answers file ─────────────────────────────────────────────────────────

_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_LOCK = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    with _PATH_LOCKS_LOCK:
        return _PATH_LOCKS.setdefault(str(path), threading.Lock())


def _int(v: str | None) -> int:
    try:
        return int(str(v or "").strip() or 0)
    except ValueError:
        return 0


class AiAnswerStore:
    """``ai_answers.csv``: one line per asked row. Writes replace the file whole
    (temp file + ``os.replace``) under a per-path lock, so a reader sees the old
    file or the new one, never half of one."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = _path_lock(self.path)

    def all(self) -> dict[int, AiAnswer]:
        try:
            with open(self.path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except FileNotFoundError:
            return {}
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            logger.warning("AI answers file %s unreadable: %s", self.path, e)
            return {}
        out: dict[int, AiAnswer] = {}
        for r in rows:
            try:
                idx = int(str(r.get("row_idx") or "").strip())
            except ValueError:
                continue
            out[idx] = AiAnswer(
                row_idx=idx, status=str(r.get("status") or ""),
                ai_pick=str(r.get("ai_pick") or ""), ai_hint=str(r.get("ai_hint") or ""),
                ai_confidence=str(r.get("ai_confidence") or ""),
                ai_rationale=str(r.get("ai_rationale") or ""),
                model=str(r.get("model") or ""), asked_at=str(r.get("asked_at") or ""),
                ms=_int(r.get("ms")), attempts=_int(r.get("attempts")),
            )
        return out

    def get(self, row_idx: int) -> AiAnswer | None:
        return self.all().get(int(row_idx))

    def put(self, answer: AiAnswer) -> None:
        with self._lock:
            rows = self.all()
            rows[answer.row_idx] = answer
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".ai_answers.",
                                       suffix=".tmp")
            try:
                with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
                    w.writeheader()
                    for i in sorted(rows):
                        w.writerow(asdict(rows[i]))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise


# ── asking in the background ─────────────────────────────────────────────────

class _Workers:
    """At most ``n`` jobs at a time, the rest queued. Like a
    ``ThreadPoolExecutor(max_workers=n)``, except that its threads are daemons:
    the executor's threads are joined at interpreter exit, queued jobs included,
    so a slow or unreachable model would hold up a server restart by up to the
    timeout per queued row."""

    def __init__(self, n: int, name: str):
        self._n = n
        self._name = name
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def submit(self, job: Callable[[], None]) -> None:
        self._jobs.put(job)
        with self._lock:
            if len(self._threads) < self._n:
                t = threading.Thread(target=self._loop, daemon=True,
                                     name=f"{self._name}-{len(self._threads)}")
                self._threads.append(t)
                t.start()

    def _loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception:  # pragma: no cover - jobs catch their own errors
                logger.exception("Near-tie job failed")

    def shutdown(self, timeout: float | None = None) -> None:
        """Stop the threads once the queued jobs are done; wait up to ``timeout``."""
        with self._lock:
            threads, self._threads = self._threads, []
        for _ in threads:
            self._jobs.put(None)
        end = None if timeout is None else time.monotonic() + timeout
        for t in threads:
            t.join(None if end is None else max(0.0, end - time.monotonic()))


def _wants(a: AiAnswer | None) -> bool:
    """A row is asked when it has no answer, or an ``unavailable`` one with
    attempts left."""
    if a is None or a.status not in _ANSWERED:
        return True
    return a.status == "unavailable" and a.attempts < MAX_ATTEMPTS


def _text(v) -> str:
    return "" if v is None else str(v).strip()


class NearTieAsker:
    """One per session: its question queue (``MAX_CONCURRENT`` at a time) and
    the rows whose question is queued or being asked."""

    def __init__(self, label: str):
        self.label = label
        self.in_flight: set[int] = set()
        self._lock = threading.Lock()
        self._workers = _Workers(MAX_CONCURRENT, f"near-tie-{label}")

    def is_pending(self, row_idx: int) -> bool:
        with self._lock:
            return row_idx in self.in_flight

    def ask(self, rows: list, store: AiAnswerStore,
            client_factory: Callable[[], object]) -> list[int]:
        """Queue the question of each row (a ``Suggestion`` with an
        ``llm_request``) that is not in flight and still wants an answer.
        Returns the queued rows; never waits for the model."""
        submitted: list[int] = []
        with self._lock:
            answers = store.all()
            for s in rows:
                i = s.row_idx
                if s.llm_request is None or i in self.in_flight or not _wants(answers.get(i)):
                    continue
                prior = answers[i].attempts if i in answers else 0
                self.in_flight.add(i)
                submitted.append(i)
                self._workers.submit(
                    lambda s=s, prior=prior: self._run(s, store, client_factory, prior))
        return submitted

    def _run(self, s, store: AiAnswerStore, client_factory, prior: int) -> None:
        req = s.llm_request
        asked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        t0 = time.monotonic()
        model = ""
        try:
            try:
                client = client_factory()
                model = _text(getattr(client, "model", ""))
                args = client.ask_prepared(req["system"], req["user"], req["schema"],
                                           timeout=TIMEOUT_SECONDS)
                pick = _text(args.get("entity_id"))
                if pick not in [*req["ids"], NIL]:
                    raise ValueError(f"the answer {pick!r} is not one of the candidates")
                answer = AiAnswer(
                    row_idx=s.row_idx, status="ready", ai_pick=pick,
                    ai_hint=_text(args.get("hint")),
                    ai_confidence=_text(args.get("confidence")),
                    ai_rationale=_text(args.get("rationale")), model=model,
                    asked_at=asked_at, ms=int((time.monotonic() - t0) * 1000),
                    attempts=prior + 1)
            except LLMRequestNotSent as e:
                # refused here (no free slot, a limit): the model was not asked,
                # so no attempt is used and the row stays as it was
                logger.warning("Near-tie question for row %d of %s not sent: %s",
                               s.row_idx, self.label, e)
                answer = None
            except Exception as e:
                # the reason is for the server log only, never the file or a reply
                logger.warning("Near-tie question for row %d of %s failed: %s",
                               s.row_idx, self.label, e)
                answer = AiAnswer(
                    row_idx=s.row_idx, status="unavailable", model=model,
                    asked_at=asked_at, ms=int((time.monotonic() - t0) * 1000),
                    attempts=prior + 1)
            if answer is not None:
                store.put(answer)
        except Exception:
            logger.exception("Near-tie answer for row %d of %s was not stored",
                             s.row_idx, self.label)
        finally:
            # after any answer is stored, so an answered row never reads as unasked
            with self._lock:
                self.in_flight.discard(s.row_idx)

    def shutdown(self, timeout: float | None = None) -> None:
        self._workers.shutdown(timeout)


# One asker per session, keyed by its answers file (a session name in a test's
# own sessions folder never shares one with another test's).
_ASKERS: dict[str, NearTieAsker] = {}
_ASKERS_LOCK = threading.Lock()


def asker_for(name: str) -> NearTieAsker:
    key = str(ai_answers_path(name))
    with _ASKERS_LOCK:
        asker = _ASKERS.get(key)
        if asker is None:
            asker = _ASKERS[key] = NearTieAsker(name)
        return asker


def _status_and_answer(name: str, row_idx: int,
                       store: AiAnswerStore) -> tuple[str, AiAnswer | None]:
    with _ASKERS_LOCK:
        asker = _ASKERS.get(str(ai_answers_path(name)))
    # in flight first: a job stores its answer before it leaves the set
    if asker is not None and asker.is_pending(row_idx):
        return "pending", None
    answer = store.get(row_idx)
    if answer is None or answer.status not in _ANSWERED:
        return "none", None
    return answer.status, answer


def status_for(name: str, row_idx: int, store: AiAnswerStore) -> str:
    """``pending`` while the question is queued or asked, else the stored
    status (``ready`` / ``unavailable``), else ``none``."""
    return _status_and_answer(name, row_idx, store)[0]


def ai_info(name: str, row_idx: int, suggested_id: str, store: AiAnswerStore) -> dict:
    """What the screen gets for a near-tie row: the status, and when it is
    ``ready`` the model's pick, its reason and the final pick."""
    status, answer = _status_and_answer(name, row_idx, store)
    if status != "ready" or answer is None:
        return {"status": status, "pick": "", "rationale": "", "final_pick": ""}
    return {"status": status, "pick": answer.ai_pick, "rationale": answer.ai_rationale,
            "final_pick": final_pick(suggested_id, answer.ai_pick)}


def reset(timeout: float = 5.0) -> None:
    """Tests: let every asker finish its queued questions (up to ``timeout``)
    and forget them."""
    with _ASKERS_LOCK:
        askers = list(_ASKERS.values())
        _ASKERS.clear()
    end = time.monotonic() + timeout
    for a in askers:
        a.shutdown(max(0.0, end - time.monotonic()))
