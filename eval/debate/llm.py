"""Model calls with an append-only log that is also the cache. Standard library only.

A call's identity is (model, system, user, allowed ids, temperature, seed,
max tokens). A logged answer is never asked again; a logged failure is.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from datetime import datetime, timezone
from pathlib import Path

from . import prompts

MAX_TOKENS = 1024
TOOL = "record_answer"
TOOL_DESCRIPTION = "Record the answer."
# Sent with every request, so thinking is off whatever the server's default is.
EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


@dataclass
class Request:
    model: str
    system: str
    user: str
    ids: list[str]
    temperature: float = 0.0
    seed: int | None = None
    meta: dict = field(default_factory=dict)   # stage, round, mention, agent: logged, not keyed
    # for requests that are not one choice among ``ids`` (a whole document at once)
    tool_schema: dict | None = None
    validator: object = None                    # reply arguments -> stored answer
    max_tokens: int | None = None

    @property
    def parameters(self) -> dict:
        return self.tool_schema or prompts.schema(self.ids)

    @cached_property
    def key(self) -> str:
        body = [self.model, self.system, self.user, self.ids, self.temperature, self.seed,
                self.max_tokens or MAX_TOKENS, TOOL, TOOL_DESCRIPTION, self.parameters, EXTRA_BODY]
        return hashlib.sha256(json.dumps(body, ensure_ascii=False).encode("utf-8")).hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A redirect would take the API key to a host nobody configured.
    def redirect_request(self, *args, **kwargs):
        return None


class UnusableReply(RuntimeError):
    """The server replied, but not with a usable answer (e.g. cut off at the token limit)."""


def openai_transport(endpoint: dict, request: Request, timeout: float) -> tuple[dict, dict]:
    """One forced tool call on an OpenAI-compatible server -> (arguments, usage)."""
    body = {
        "model": request.model, "max_tokens": request.max_tokens or MAX_TOKENS, "temperature": request.temperature,
        "messages": [{"role": "system", "content": request.system},
                     {"role": "user", "content": request.user}],
        "tools": [{"type": "function", "function": {
            "name": TOOL, "description": TOOL_DESCRIPTION,
            "parameters": request.parameters}}],
        "tool_choice": {"type": "function", "function": {"name": TOOL}},
        **EXTRA_BODY,
    }
    if request.seed is not None:
        body["seed"] = request.seed
    headers = {"Content-Type": "application/json"}
    if endpoint.get("api_key"):
        headers["Authorization"] = "Bearer " + endpoint["api_key"]
    url = endpoint["base_url"].rstrip("/") + "/chat/completions"
    http = urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(http, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read()[:300]!r}") from error
    calls = reply["choices"][0]["message"].get("tool_calls") or []
    if not calls:
        raise UnusableReply("the model returned no tool call "
                           f"(finish_reason {reply['choices'][0].get('finish_reason')})")
    return json.loads(calls[0]["function"]["arguments"]), reply.get("usage") or {}


def served_models(endpoint: dict, timeout: float = 15.0) -> list[dict]:
    """What the server says it serves (the parts that identify a model)."""
    headers = {}
    if endpoint.get("api_key"):
        headers["Authorization"] = "Bearer " + endpoint["api_key"]
    http = urllib.request.Request(endpoint["base_url"].rstrip("/") + "/models", headers=headers)
    with urllib.request.build_opener(_NoRedirect).open(http, timeout=timeout) as response:
        data = json.load(response).get("data") or []
    return [{k: m.get(k) for k in ("id", "root", "max_model_len")} for m in data]


def iter_log(path: Path):
    """Every readable line, one at a time (a full run's log is gigabytes); a line torn by
    an interrupted run is skipped."""
    if Path(path).exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def read_log(path: Path) -> list[dict]:
    return list(iter_log(path))


class ServerDown(RuntimeError):
    """So many requests failed in a row that the server, not the requests, is at fault."""


class Caller:
    def __init__(self, log_path: Path, endpoints: dict[str, dict], *,
                 transport=openai_transport, concurrency: int = 8, timeout: float = 180.0,
                 only_models: set[str] | None = None, attempts: int = 2, progress=None,
                 give_up_after: int = 24):
        self.path = Path(log_path)
        self.endpoints = endpoints
        self.transport = transport
        self.concurrency = max(1, concurrency)
        self.timeout = timeout
        self.only_models = only_models
        self.attempts = attempts
        self.progress = progress
        self.give_up_after = give_up_after
        self._unanswered = 0           # requests in a row that got no reply from the server
        self._down: str | None = None
        self._lock = threading.Lock()
        self.answers: dict[str, dict] = {
            r["key"]: r["answer"] for r in iter_log(self.path) if r.get("answer")}
        self.failed = 0
        self.skipped = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb+") as f:      # end a torn line before appending
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")

    def ask_many(self, requests: list[Request]) -> dict[str, dict]:
        """{key: answer} for every request that has one; the others are simply absent."""
        if self._down:
            raise ServerDown(self._down)
        todo: dict[str, Request] = {}
        for r in requests:
            if r.key in self.answers:
                continue
            if self.only_models is not None and r.model not in self.only_models:
                self.skipped += 1
                continue
            todo.setdefault(r.key, r)
        if todo:
            with ThreadPoolExecutor(self.concurrency) as pool:
                for n, _ in enumerate(pool.map(self._one, todo.values()), 1):
                    if self.progress and not self._down:
                        self.progress(n, len(todo))
        if self._down:
            raise ServerDown(self._down)
        return {r.key: self.answers[r.key] for r in requests if r.key in self.answers}

    def _one(self, request: Request) -> None:
        for attempt in range(1, self.attempts + 1):
            if self._down:
                return
            record = {
                "key": request.key, "model": request.model, "meta": request.meta,
                "system": request.system, "user": request.user, "ids": request.ids,
                "temperature": request.temperature, "seed": request.seed,
                "response": None, "answer": None, "error": None,
                "prompt_tokens": None, "completion_tokens": None, "attempt": attempt,
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            start = time.monotonic()
            replied = False
            try:
                response, usage = self.transport(self.endpoints[request.model], request,
                                                 self.timeout)
                replied = True
                record["response"] = response
                record["prompt_tokens"] = usage.get("prompt_tokens")
                record["completion_tokens"] = usage.get("completion_tokens")
                record["answer"] = request.validator(response) if request.validator \
                    else prompts.validate(response, request.ids)
            except Exception as error:   # any failure is logged and retried, never answered
                replied = replied or isinstance(error, (UnusableReply, json.JSONDecodeError))
                record["error"] = f"{type(error).__name__}: {error}"
            record["latency_s"] = round(time.monotonic() - start, 3)
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                # an unusable answer is the request's problem; silence is the server's
                self._unanswered = 0 if replied else self._unanswered + 1
                if self._unanswered >= self.give_up_after:
                    self._down = (f"{self._unanswered} requests in a row failed; last: "
                                  f"{record['error']}")
                if record["answer"]:
                    self.answers[request.key] = record["answer"]
                    return
        with self._lock:
            self.failed += 1
