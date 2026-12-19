"""
LLM re-ranking (RAG disambiguation) for HELIX.

Hybrid retrieval (dense + lexical) supplies the candidate set; a Claude model
then acts as the disambiguator: given the mention, its document context, and the
top-N retrieved candidates, it selects the best match and returns a rationale +
confidence. The model can only choose from the ids we hand it (enforced via a
strict enum), so it can never invent a KB id that wasn't retrieved.

Design notes
------------
* Grounded: the ``select_entity`` tool's ``entity_id`` is an enum of the provided
  candidate ids — the response is always one of them.
* Cheap + reproducible: a fixed system prompt is prompt-cached, and every result
  is memoised on disk keyed by (model, mention, context, candidate set) so paper
  runs are deterministic and re-runs are free.
* Safe: any failure (no API key, network error, timeout, malformed response)
  raises ``LLMRerankError`` — callers fall back to the retrieval top-1 and never
  block the annotator.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import httpx  # an openai and anthropic dependency

from eltool import limits, pinning
from eltool.hosting import UnsafeURLError
from eltool.outbound import ADMIN, OutboundPolicy

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-4-5"   # throughput default; compare vs Sonnet/Opus in eval
DEFAULT_TOP_N = 10
MAX_CONTEXT_CHARS = 4000             # trim long documents before sending

# At most this many model requests run at once in one process. A further caller
# waits briefly, then gets the usual "re-rank unavailable" error, so a burst
# cannot tie up every API worker thread. A threading semaphore, not an asyncio
# one: rank() is blocking code that runs on worker threads and in scripts.
MAX_CONCURRENT_CALLS = max(1, int(os.environ.get("HELIX_LLM_MAX_CONCURRENCY") or "3"))
LLM_QUEUE_SECONDS = 5.0
_LLM_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_CALLS)

# A prepared (near-tie) question is sent as round 2 sent it.
PREPARED_TOOL = "record_answer"
PREPARED_TOOL_DESCRIPTION = "Record the answer."
PREPARED_MAX_TOKENS = 1024

_CACHE_DIR = Path(os.environ.get("HELIX_LLM_CACHE_DIR",
                                 Path.home() / ".cache" / "helix_llm_rerank"))

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert biomedical/entity-linking annotator. You are given an entity "
    "mention, the document it appears in, and a numbered list of candidate knowledge-base "
    "entries retrieved for that mention. Your job is to choose the single candidate that "
    "the mention refers to.\n\n"
    "Rules:\n"
    "- You MUST pick exactly one candidate from the provided list, by its id.\n"
    "- Use the surrounding document context to disambiguate — the same surface form can map "
    "to different concepts depending on context.\n"
    "- Prefer the candidate whose label/aliases and semantic type best fit the mention in context.\n"
    "- If no candidate is a good match, still pick the closest one but report low confidence.\n"
    "- Give a one-sentence rationale and a calibrated confidence in [0, 1].\n"
    "Always answer by calling the select_entity tool."
)


class LLMRerankError(RuntimeError):
    """Raised when re-ranking cannot be completed; callers fall back to retrieval top-1.

    ``public``: the text was written by this code (no SDK, library or remote
    server text in it), so it may be shown to a self-service owner as is."""

    def __init__(self, *args, public: bool = False):
        super().__init__(*args)
        self.public = public


class LLMRequestNotSent(LLMRerankError):
    """Refused here before anything was sent (no free model slot, or a call
    limit reached): the model was not asked, so a caller may ask again later.
    Same text as before; still an ``LLMRerankError`` for every other caller."""


# ── reply size cap (self-service sessions) ───────────────────────────────────

class ReplyRefused(Exception):
    """A self-service LLM reply was not read; the message is for the user."""


class ResponseTooLarge(ReplyRefused):
    def __init__(self, message: str = limits.TOO_LARGE):
        super().__init__(message)


def _base_transport() -> httpx.BaseTransport:
    """The real network transport under a self-service session's size cap: it
    connects only to checked public addresses. Tests replace it."""
    return pinning.PinnedHTTPTransport()


# The only request headers a self-service OpenAI-compatible call sends. The SDK
# also reads OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_CUSTOM_HEADERS from the
# server's environment; those must not reach a host the session's owner chose.
# host, content-length and transfer-encoding frame the request; accept-encoding
# is set by the size cap.
_ALLOWED_HEADERS = frozenset({
    "authorization", "content-type", "accept", "user-agent",
    "host", "content-length", "transfer-encoding", "accept-encoding",
})


# The same for a self-service Anthropic call: the SDK also sends a bearer
# token from ANTHROPIC_AUTH_TOKEN (and any custom headers) from the server's
# environment; only the session's own x-api-key may go.
_ALLOWED_ANTHROPIC_HEADERS = frozenset({
    "x-api-key", "anthropic-version", "content-type", "accept", "user-agent",
    "host", "content-length", "transfer-encoding", "accept-encoding",
})


def _drop_unlisted_headers(request: httpx.Request) -> None:
    for name in list(request.headers.keys()):
        low = name.lower()
        if low not in _ALLOWED_HEADERS and not low.startswith("x-stainless-"):
            del request.headers[name]


def _drop_unlisted_anthropic_headers(request: httpx.Request) -> None:
    for name in list(request.headers.keys()):
        low = name.lower()
        if low not in _ALLOWED_ANTHROPIC_HEADERS and not low.startswith("x-stainless-"):
            del request.headers[name]


class _CappedStream(httpx.SyncByteStream):
    """Yields a reply's body, unpacked if compressed, and stops past ``cap`` bytes."""

    def __init__(self, inner, cap: int, compressed: bool):
        self._inner = inner
        self._cap = cap
        self._compressed = compressed

    def __iter__(self) -> Iterator[bytes]:
        total = 0
        d = zlib.decompressobj(32 + zlib.MAX_WBITS) if self._compressed else None
        for chunk in self._inner:
            dl = pinning.current_deadline()
            if dl is not None and dl.passed():
                raise ReplyRefused(limits.TOO_SLOW)
            if d is None:
                total += len(chunk)
                if total > self._cap:
                    raise ResponseTooLarge()
                yield chunk
                continue
            data = chunk
            while data:
                # never unpack more than one byte past the cap at a time
                try:
                    out = d.decompress(data, self._cap - total + 1)
                except zlib.error as e:
                    raise ReplyRefused(
                        f"The reply from your server could not be read: {e}") from e
                total += len(out)
                if total > self._cap:
                    raise ResponseTooLarge()
                if out:
                    yield out
                data = d.unconsumed_tail
        if d is not None:
            tail = d.flush()
            total += len(tail)
            if total > self._cap:
                raise ResponseTooLarge()
            if tail:
                yield tail

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


class _CappedTransport(httpx.BaseTransport):
    """Wraps a transport so a reply is read only up to ``cap`` bytes.

    ``cap`` is a number or a callable giving one (read per request, so a
    changed setting applies to cached clients). The request asks for an
    uncompressed reply; a gzip or deflate one is unpacked here, within the
    cap, so a small compressed reply cannot unpack into a huge one. Any other
    encoding is refused.
    """

    def __init__(self, inner: httpx.BaseTransport, cap):
        self._inner = inner
        self._cap = cap

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        cap = self._cap() if callable(self._cap) else int(self._cap)
        request.headers["Accept-Encoding"] = "identity"
        resp = self._inner.handle_request(request)
        enc = resp.headers.get("content-encoding", "").strip().lower()
        if enc not in ("", "identity", "gzip", "x-gzip", "deflate"):
            resp.close()
            raise ReplyRefused(
                f"The reply from your server used an encoding HELIX does not read ({enc}).")
        compressed = enc not in ("", "identity")
        try:
            announced = int(resp.headers.get("content-length") or 0)
        except ValueError:
            announced = 0
        if not compressed and announced > cap:
            resp.close()
            raise ResponseTooLarge()
        headers = [(k, v) for k, v in resp.headers.multi_items()
                   if not (compressed and k.lower() in ("content-encoding", "content-length"))]
        return httpx.Response(
            resp.status_code, headers=headers,
            stream=_CappedStream(resp.stream, cap, compressed),
            extensions=resp.extensions, request=request,
        )

    def close(self) -> None:
        self._inner.close()


def _refusal(exc: BaseException) -> ReplyRefused | UnsafeURLError | None:
    """The ReplyRefused, or the refused address, behind ``exc`` (an SDK may
    wrap it), if any."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (ReplyRefused, UnsafeURLError)):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@dataclass
class RerankResult:
    entity_id: str
    rationale: str
    confidence: float
    ranking: list[str]          # candidate ids, best-first (best == entity_id)
    model: str
    provider: str = "anthropic"
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "rationale": self.rationale,
            "confidence": self.confidence,
            "ranking": self.ranking,
            "model": self.model,
            "provider": self.provider,
            "cached": self.cached,
        }


def _candidate_dict(c: Any) -> dict[str, Any]:
    """Accept either a Candidate dataclass or a plain dict."""
    if isinstance(c, dict):
        get = c.get
    else:
        get = lambda k, d=None: getattr(c, k, d)  # noqa: E731
    return {
        "id": str(get("id", "")),
        "label": str(get("label", "") or ""),
        "aliases": list(get("aliases", []) or [])[:8],
        "semantic_groups": str(get("semantic_groups", "") or ""),
        "semantic_types": str(get("semantic_types", "") or ""),
        "definition": (str(get("definition", "") or ""))[:400],
        "score": get("score", None),
    }


def _render_candidates(cands: list[dict[str, Any]]) -> str:
    lines = []
    for i, c in enumerate(cands, 1):
        parts = [f"[{i}] id={c['id']}  label={c['label']}"]
        if c["semantic_groups"] or c["semantic_types"]:
            parts.append(f"    type: {c['semantic_groups']} / {c['semantic_types']}")
        if c["aliases"]:
            parts.append("    aliases: " + ", ".join(c["aliases"]))
        if c["definition"]:
            parts.append(f"    def: {c['definition']}")
        lines.append("\n".join(parts))
    return "\n".join(lines)


class LLMReranker:
    """Claude-backed re-ranker over a retrieved candidate set."""

    CACHE_NAMESPACE: str = ""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        top_n: int = DEFAULT_TOP_N,
        api_key: str | None = None,
        system_prompt: str | None = None,
        provider: str = "anthropic",
        base_url: str | None = None,
        use_cache: bool = True,
        timeout: float = 30.0,
        temperature: float | None = None,
        cache_only: bool = False,
        max_retries: int = 0,     # a request being served must not retry; scripts may
        allow_server_key: bool = True,   # False for self-service sessions: own key only
        policy: OutboundPolicy = ADMIN,  # strict: calls count against the owner's limits
    ):
        self.allow_server_key = allow_server_key
        self.policy = policy
        self.provider = (provider or "anthropic").lower()
        self.model = model or DEFAULT_MODEL
        self.top_n = top_n or DEFAULT_TOP_N
        self.timeout = timeout
        self.use_cache = use_cache
        self.temperature = temperature
        self.cache_only = cache_only
        self.max_retries = max_retries
        self.base_url = (base_url or "").strip() or None
        self.system_prompt = (system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
        self._api_key = api_key or self._default_key()
        self._client = None  # lazily created

    def _default_key(self) -> str | None:
        if not self.allow_server_key:
            # A self-service session never uses the server's keys: not
            # ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, nor the
            # HELIX_LLM_ENV_KEY_BASE_URL rule, whatever its base URL.
            return None
        if self.provider == "openai":
            # The base URL is chosen by whoever configured the session, so the
            # server's key goes only to the one address the operator named.
            trusted = os.environ.get("HELIX_LLM_ENV_KEY_BASE_URL", "").strip()
            if not trusted or self.base_url != trusted:
                return None
            # one openai-compatible backend covers OpenAI, Gemini (compat endpoint),
            # Azure, Ollama, vLLM, ... — resolve the most likely key.
            return os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
        # The Anthropic client is never given a session's base URL.
        return os.environ.get("ANTHROPIC_API_KEY")

    def close(self) -> None:
        """Close the SDK client and its connection pool, if one was made."""
        client, self._client = self._client, None
        close = getattr(client, "close", None)
        if close is not None:
            close()

    # ── public API ───────────────────────────────────────────────────────────
    def rank(
        self,
        mention: str,
        context: str | None,
        candidates: Sequence[Any],
    ) -> RerankResult:
        cands = [_candidate_dict(c) for c in candidates][: self.top_n]
        if not cands:
            raise LLMRerankError("No candidates to re-rank.", public=True)
        if not self.allow_server_key:
            self._check_ready()     # before the cache: re-ranking needs the session's key

        ctx = (context or "").strip()
        if len(ctx) > MAX_CONTEXT_CHARS:
            ctx = ctx[:MAX_CONTEXT_CHARS] + " …[truncated]"

        ids = [c["id"] for c in cands]
        key = self._cache_key(mention, ctx, cands)

        def call() -> dict[str, Any]:
            data = self._request(self._user_text(mention, ctx, cands), self._json_schema(ids))
            return self._finalize(data, ids).to_dict()

        value, cached = self._cached_call(key, call)
        return RerankResult(**{**value, "cached": cached})

    def ask_prepared(self, system: str, user: str, schema: dict[str, Any],
                     timeout: float = 60.0) -> dict[str, Any]:
        """Ask a prepared question exactly as written (round 2's near-tie
        question): this system and user text, one forced ``record_answer`` tool
        with ``schema``, temperature 0, thinking off. Returns the tool-call
        arguments. Never cached.

        One call is one HTTP request (no SDK retries) of at most ``timeout``
        seconds, for this request only: an instance shared through the server's
        cache keeps its own timeout. Same slots, limits and refusal handling as
        ``rank``."""
        if self.provider != "openai":
            raise LLMRerankError("Near-tie questions need the OpenAI-compatible provider.",
                                 public=True)
        return self._guarded(lambda: self._send_prepared(system, user, schema, timeout),
                             timeout)

    # ── internals ────────────────────────────────────────────────────────────
    def _check_ready(self) -> None:
        if self.provider == "openai" and not self.base_url:
            raise LLMRerankError(
                "Set a Base URL for the OpenAI-compatible provider (a blank one is "
                "not sent anywhere).", public=True
            )
        if not self._api_key and not self.allow_server_key:
            raise LLMRerankError("Add your API key to turn on re-ranking", public=True)
        if not self._api_key:
            raise LLMRerankError(
                f"No API key for provider '{self.provider}' — enter a per-session key. "
                f"The server's own key is used only with ANTHROPIC_API_KEY, or for the "
                f"one Base URL in HELIX_LLM_ENV_KEY_BASE_URL.", public=True
            )

    def _client_lazy(self):
        if self._client is not None:
            return self._client
        self._check_ready()
        if self.provider == "openai":
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover
                raise LLMRerankError("openai SDK is not installed (pip install openai).") from e
            kwargs: dict[str, Any] = {
                "api_key": self._api_key, "timeout": self.timeout, "max_retries": self.max_retries,
                "base_url": self.base_url,           # e.g. Gemini's OpenAI-compat endpoint
                # Never follow a redirect: it would take the key (and the
                # request) to a host the outbound URL guard never checked.
                "http_client": self._http_client(),
            }
            self._client = OpenAI(**kwargs)
        else:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMRerankError("anthropic SDK is not installed.") from e
            kwargs = dict(api_key=self._api_key, timeout=self.timeout,
                          max_retries=self.max_retries)
            if self.policy.strict:
                kwargs["http_client"] = self._http_client()
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _http_client(self):
        """No redirects. For a self-service session also: connections only to
        checked public addresses (``pinning``), replies capped in size, the
        server's environment ignored, and only the allowed request headers
        (so no credential from the server's environment is sent)."""
        if not self.policy.strict:
            return httpx.Client(follow_redirects=False, timeout=self.timeout)
        hooks = {"request": [_drop_unlisted_headers if self.provider == "openai"
                             else _drop_unlisted_anthropic_headers]}
        try:
            transport = _base_transport()
        except UnsafeURLError as e:     # pinning unavailable: no call is made
            raise LLMRerankError(str(e), public=True) from e
        return pinning.pinned_httpx_client(
            self.base_url, self.timeout,
            transport=_CappedTransport(transport, limits.max_response_bytes),
            event_hooks=hooks,
        )

    # shared schema + prompt + result assembly across providers -----------------
    def _json_schema(self, ids: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "enum": ids,
                              "description": "The id of the single best-matching candidate."},
                "confidence": {"type": "number", "description": "Calibrated confidence in [0, 1]."},
                "rationale": {"type": "string", "description": "One-sentence justification."},
                "ranking": {"type": "array", "items": {"type": "string", "enum": ids},
                            "description": "All candidate ids ordered best-first."},
            },
            "required": ["entity_id", "confidence", "rationale"],
            "additionalProperties": False,
        }

    def _user_text(self, mention: str, ctx: str, cands: list[dict[str, Any]]) -> str:
        return (
            f"Entity mention: {mention!r}\n\n"
            f"Document context:\n{ctx or '(no context provided)'}\n\n"
            f"Candidates:\n{_render_candidates(cands)}\n\n"
            "Select the candidate the mention refers to."
        )

    def _finalize(self, data: dict[str, Any], ids: list[str]) -> RerankResult:
        entity_id = str(data.get("entity_id", "")).strip()
        if entity_id not in ids:
            raise LLMRerankError(f"Model chose id {entity_id!r} outside the candidate set.")
        ranking = [str(x) for x in (data.get("ranking") or []) if str(x) in ids]
        if entity_id not in ranking:
            ranking = [entity_id] + [i for i in ranking if i != entity_id]
        ranking += [i for i in ids if i not in ranking]
        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        return RerankResult(
            entity_id=entity_id,
            rationale=str(data.get("rationale", "")).strip(),
            confidence=confidence,
            ranking=ranking,
            model=self.model,
            provider=self.provider,
        )

    def _request(self, user_text: str, schema: dict[str, Any],
                 tool_name: str = "select_entity") -> dict[str, Any]:
        """Single provider-dispatching request path; returns the tool-call arguments.

        Only a cache miss gets here. For a self-service session the request
        takes one of the owner's slots and counts against their hour; a limit
        or an oversized reply becomes an ``LLMRerankError`` with the user's
        message, so callers degrade as for any other re-rank failure."""
        return self._guarded(lambda: self._send_request(user_text, schema, tool_name),
                             self.timeout)

    def _guarded(self, send: Callable[[], dict[str, Any]], seconds: float) -> dict[str, Any]:
        """Run ``send`` (one model request) under the slots, the limits, the
        strict deadline of ``seconds`` and the refusal handling every request
        shares. A refusal before ``send`` runs is an ``LLMRequestNotSent``."""
        sending = False
        try:
            with limits.outbound_call(self.policy):
                # self-service sessions have their own slots, so they can never
                # make an admin session's model look busy (nor the reverse)
                slots = limits.self_llm_semaphore() if self.policy.strict else _LLM_SLOTS
                if not slots.acquire(timeout=LLM_QUEUE_SECONDS):
                    raise LLMRequestNotSent(
                        "The model is busy with other requests — try again shortly.",
                        public=True)
                sending = True
                try:
                    if not self.policy.strict:
                        return send()
                    # the whole request (connect, reply) within its timeout
                    with pinning.deadline(seconds) as dl:
                        try:
                            return send()
                        except Exception as e:
                            if dl.passed():
                                raise LLMRerankError(limits.TOO_SLOW, public=True) from e
                            raise
                finally:
                    slots.release()
        except limits.LimitExceeded as e:
            raise (LLMRerankError if sending else LLMRequestNotSent)(str(e), public=True) from e
        except LLMRerankError as e:
            refused = _refusal(e)
            if refused is not None:
                raise LLMRerankError(str(refused), public=True) from e
            raise

    def _send_request(self, user_text, schema, tool_name) -> dict[str, Any]:
        if self.provider == "openai":
            return self._request_openai(user_text, schema, tool_name)
        return self._request_anthropic(user_text, schema, tool_name)

    def _request_anthropic(self, user_text, schema, tool_name) -> dict[str, Any]:
        client = self._client_lazy()
        tool = {"name": tool_name,
                "description": "Record the chosen knowledge-base entity for the mention.",
                "input_schema": schema}
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=1024,
            system=[{"type": "text", "text": self.system_prompt,
                     "cache_control": {"type": "ephemeral"}}],
            tools=[tool], tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user_text}],
        )
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            resp = client.messages.create(**kwargs)
        except Exception as e:
            raise LLMRerankError(f"LLM request failed: {e}") from e
        block = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"), None)
        if block is None:
            raise LLMRerankError("Model did not return a tool_use block.", public=True)
        return dict(block.input or {})

    def _request_openai(self, user_text, schema, tool_name) -> dict[str, Any]:
        """OpenAI-compatible backend — also serves Gemini (compat endpoint), Azure, local."""
        client = self._client_lazy()
        tool = {"type": "function",
                "function": {"name": tool_name,
                             "description": "Record the chosen knowledge-base entity for the mention.",
                             "parameters": schema}}
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=1024,
            messages=[{"role": "system", "content": self.system_prompt},
                      {"role": "user", "content": user_text}],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": tool_name}},
        )
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            raise LLMRerankError(f"LLM request failed: {e}") from e
        calls = getattr(resp.choices[0].message, "tool_calls", None) or []
        if not calls:
            raise LLMRerankError("Model did not return a function call.", public=True)
        try:
            return json.loads(calls[0].function.arguments or "{}")
        except (TypeError, ValueError) as e:
            raise LLMRerankError(f"Bad function-call arguments: {e}") from e

    def _send_prepared(self, system: str, user: str, schema: dict[str, Any],
                       timeout: float) -> dict[str, Any]:
        """The request body is exactly round 2's (the gate in front of the lab
        model refuses any other key): model, messages, max_tokens, temperature,
        tools, tool_choice, and chat_template_kwargs (sent through extra_body)."""
        client = self._client_lazy().with_options(max_retries=0, timeout=timeout)
        tool = {"type": "function",
                "function": {"name": PREPARED_TOOL, "description": PREPARED_TOOL_DESCRIPTION,
                             "parameters": schema}}
        try:
            resp = client.chat.completions.create(
                model=self.model, max_tokens=PREPARED_MAX_TOKENS, temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                tools=[tool],
                tool_choice={"type": "function", "function": {"name": PREPARED_TOOL}},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as e:
            raise LLMRerankError(f"LLM request failed: {e}") from e
        choices = getattr(resp, "choices", None) or []
        calls = (getattr(choices[0].message, "tool_calls", None) or []) if choices else []
        if not calls:
            raise LLMRerankError("Model did not return a function call.", public=True)
        try:
            args = json.loads(calls[0].function.arguments or "{}")
        except (TypeError, ValueError) as e:
            raise LLMRerankError(f"Bad function-call arguments: {e}") from e
        if not isinstance(args, dict):
            raise LLMRerankError("The function-call arguments are not an object.", public=True)
        return args

    def _cached_call(self, key: str, call: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        if self.use_cache:
            hit = self._cache_read(key)
            if hit is not None:
                return hit, True
        if self.cache_only:
            raise LLMRerankError("cache miss (cache_only)", public=True)
        value = call()
        if self.use_cache:
            self._cache_write(key, value)
        return value, False

    # ── on-disk cache ────────────────────────────────────────────────────────
    def _cache_key(self, mention: str, ctx: str, cands: list[dict[str, Any]],
                   extra: dict[str, Any] | None = None) -> str:
        body = {
                "provider": self.provider,
                "base_url": self.base_url or "",
                "model": self.model,
                "prompt": self.system_prompt,
                "mention": mention,
                "context": ctx,
                "candidates": [{"id": c["id"], "label": c["label"]} for c in cands],
        }
        if self.CACHE_NAMESPACE:
            body["ns"] = self.CACHE_NAMESPACE
        if self.policy.strict or not self.allow_server_key:
            # A self-service answer never shares an entry with one produced
            # with the server's key (admin keys are unchanged by this field).
            body["strict"] = True
        if self.policy.strict:
            # nor with another owner's: each owner pays for their own answers
            body["owner"] = self.policy.owner_id
        if extra is not None:
            body["extra"] = extra
        payload = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return _CACHE_DIR / f"{key}.json"

    def _cache_read(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_write(self, key: str, value: dict[str, Any]) -> None:
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._cache_path(key).write_text(
                json.dumps(value, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as e:  # pragma: no cover
            logger.warning("Failed to write LLM cache: %s", e)
