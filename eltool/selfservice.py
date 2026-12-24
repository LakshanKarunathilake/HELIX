"""Settings for open sign-up and self-service sessions.

Read from the environment on every call, so tests and operators can change a
value without re-importing anything. A blank or non-numeric value means the
default.
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from eltool.hosting import UnsafeURLError, check_neo4j_uri, check_outbound_url

if TYPE_CHECKING:
    from eltool.config import SessionConfig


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
    global_parallel_calls: int
    llm_parallel: int
    signup_sessions: tuple[str, ...]


def _int(name: str, default: int, lo: int, hi: int) -> int:
    """The whole number in ``name``, or ``default`` if blank or not a number,
    then clamped to ``lo..hi`` (a negative or absurd value takes the nearest
    bound: the strictest for a negative, never "no limit")."""
    try:
        value = int(os.environ.get(name, "").strip())
    except ValueError:
        value = default
    return max(lo, min(hi, value))


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# Bounds of the numeric settings. 0 is allowed only where it reads as "none
# at all": no new accounts, no self-service sessions, no connection tests, no
# outbound calls. Sizes, rows and parallel slots are at least 1 (0 or less would
# turn a cap off or make it meaningless); the upper bounds only stop absurd values.
_BOUNDS = {
    "HELIX_MAX_ACCOUNTS": (0, 1_000_000),
    "HELIX_SELF_MAX_SESSIONS": (0, 1_000),
    "HELIX_SELF_MAX_UPLOAD_MB": (1, 1_024),
    "HELIX_SELF_MAX_ROWS": (1, 10_000_000),
    "HELIX_SELF_MAX_CONTEXT_MB": (1, 1_024),
    "HELIX_SELF_TESTS_PER_HOUR": (0, 1_000_000),
    "HELIX_SELF_CALLS_PER_HOUR": (0, 100_000_000),
    "HELIX_SELF_PARALLEL_CALLS": (1, 1_000),
    "HELIX_SELF_MAX_RESPONSE_KB": (1, 1_048_576),
    "HELIX_SELF_GLOBAL_PARALLEL_CALLS": (1, 10_000),
    "HELIX_SELF_LLM_PARALLEL": (1, 1_000),
}


def _setting(name: str, default: int) -> int:
    return _int(name, default, *_BOUNDS[name])


def settings() -> SelfServiceSettings:
    return SelfServiceSettings(
        open_signup=_flag("HELIX_OPEN_SIGNUP"),
        max_accounts=_setting("HELIX_MAX_ACCOUNTS", 200),
        max_sessions=_setting("HELIX_SELF_MAX_SESSIONS", 3),
        max_upload_mb=_setting("HELIX_SELF_MAX_UPLOAD_MB", 5),
        max_rows=_setting("HELIX_SELF_MAX_ROWS", 5000),
        max_context_mb=_setting("HELIX_SELF_MAX_CONTEXT_MB", 10),
        tests_per_hour=_setting("HELIX_SELF_TESTS_PER_HOUR", 20),
        calls_per_hour=_setting("HELIX_SELF_CALLS_PER_HOUR", 20000),
        parallel_calls=_setting("HELIX_SELF_PARALLEL_CALLS", 8),
        max_response_kb=_setting("HELIX_SELF_MAX_RESPONSE_KB", 2048),
        # all self-service owners together: outbound calls at the same moment
        global_parallel_calls=_setting("HELIX_SELF_GLOBAL_PARALLEL_CALLS", 12),
        # all self-service owners together: LLM requests at the same moment
        # (separate from the admin sessions' HELIX_LLM_MAX_CONCURRENCY slots)
        llm_parallel=_setting("HELIX_SELF_LLM_PARALLEL", 2),
        signup_sessions=tuple(
            p.strip() for p in os.environ.get("HELIX_SIGNUP_SESSIONS", "").split(",")
            if p.strip()),
    )


# ── session names ───────────────────────────────────────────────────────────

MAX_SLUG = 40
_NOT_SLUG = re.compile(r"[^a-z0-9_-]")
_PREFIX = re.compile(r"^u\d+-")


def session_name_for(owner_id: int, display: str) -> str:
    """The stored name ``u<owner id>-<slug>`` for what the owner typed.

    The slug is lower-case, every character outside ``[a-z0-9_-]`` (dots, slashes,
    spaces, non-ASCII) becomes ``-``, the ends are trimmed of ``-``/``_`` and it is
    cut to ``MAX_SLUG`` characters. The result therefore never holds ``/`` or ``..``
    and never ends up empty: that raises ``ValueError``.
    """
    slug = _NOT_SLUG.sub("-", (display or "").lower()).strip("-_")[:MAX_SLUG].strip("-_")
    if not slug:
        raise ValueError("Enter a session name")
    return f"u{int(owner_id)}-{slug}"


def display_name(name: str) -> str:
    """``name`` without its leading ``u<digits>-`` (the owner's view of the name)."""
    return _PREFIX.sub("", name, count=1)


# ── the field allow-list (§5.5) ─────────────────────────────────────────────
# What a non-admin may set on a session. Everything else in a request body is
# ignored. This is a list of what is allowed, never a list of what is refused,
# so a field added to the config later stays admin-only until it is listed here.

ALLOWED_FIELDS = (
    # data
    "delimiter", "label_column", "info_columns", "doc_id_col", "span_col",
    "entity_type_col",
    # gold preview: the owner's own file, shown only to them (and admins)
    "debug_show_gold", "gold_col",
    # behaviour
    "auto_select_secs", "score_tie_threshold", "enable_auto_select",
    # graph
    "enable_graph", "graph", "graph_pin_threshold", "graph_switch_margin",
    # LLM
    "enable_llm_rerank", "llm_provider", "llm_base_url", "llm_model",
    "llm_top_n", "llm_prompt", "llm_api_key",
)

KB_FIELDS = (
    "name", "endpoint_url", "method", "top_k", "request_template",
    "response_path", "id_field", "label_field", "score_field", "headers",
    "enable_dense", "enable_lexical", "search_in_type", "expand_abbreviations",
)

# The Neo4j connection and its schema mapping (the whole of ``GraphConnection``).
GRAPH_FIELDS = (
    "uri", "user", "password", "database", "node_label", "id_prop",
    "rel_type", "rel_prop", "name_prop", "rel_include", "rel_exclude",
)

# Set by the server whatever the request says (``annotator`` is added per call).
FORCED_VALUES = {
    "study_condition": "",
    "review_mode": False,
    "collect_feedback": False,
    "llm_cache_only": False,
    "context_folder": None,
}


def _pick(source: dict, fields: tuple[str, ...]) -> dict:
    return {k: copy.deepcopy(source[k]) for k in fields if k in source}


def clamp_for_self_service(body: dict, *, owner_name: str) -> dict:
    """The safe subset of ``body`` a non-admin may set, plus the forced values.

    Pure: ``body`` is not changed and the result shares nothing with it. Each KB
    and the graph connection are filtered the same way as the top level. Raises
    ``ValueError`` when no search server is given.
    """
    body = body if isinstance(body, dict) else {}
    kbs = body.get("kbs")
    kbs = [_pick(k, KB_FIELDS) for k in kbs if isinstance(k, dict)] \
        if isinstance(kbs, list) else []
    if not kbs:
        raise ValueError("Add your own search server")

    out = _pick(body, ALLOWED_FIELDS)
    if "graph" in out:
        graph = body["graph"]
        out["graph"] = _pick(graph, GRAPH_FIELDS) if isinstance(graph, dict) else None
    out["kbs"] = kbs
    out.update(FORCED_VALUES)
    out["annotator"] = owner_name
    return out


# ── save-time checks (§5.6) ─────────────────────────────────────────────────

ADD_KEY = "Add your API key to turn on re-ranking"
ADD_BASE_URL = "Add the Base URL of your OpenAI-compatible server"
ADD_GOLD_COL = "gold_col: Choose the column that holds the gold answers"


def check_self_service_config(cfg: "SessionConfig") -> None:
    """Refuse a self-service session's config the strict outbound rules would block.

    Run on the config as it will be stored (after any secrets are merged), so the
    owner sees why at save time instead of an empty candidate list later: every
    KB and LLM address must be public https and the graph an encrypted scheme to a
    public address (``HELIX_URL_ALLOWLIST`` and hosted mode do not matter), LLM
    re-ranking needs the session's own key, and with re-ranking on the
    OpenAI-compatible provider needs a Base URL. Raises ``ValueError`` with a message for the owner.
    """
    checks = [(f"kbs[{i}].endpoint_url", check_outbound_url, kb.endpoint_url)
              for i, kb in enumerate(cfg.kbs)]
    if cfg.graph is not None:
        checks.append(("graph.uri", check_neo4j_uri, cfg.graph.uri))
    if cfg.llm_base_url:
        checks.append(("llm_base_url", check_outbound_url, cfg.llm_base_url))
    for field, check, url in checks:
        try:
            check(url, strict=True)
        except UnsafeURLError as e:
            raise ValueError(f"{field}: {e}") from None
    if cfg.enable_llm_rerank and not cfg.llm_api_key:
        raise ValueError(ADD_KEY)
    if cfg.enable_llm_rerank and cfg.llm_provider == "openai" and not cfg.llm_base_url:
        raise ValueError(ADD_BASE_URL)
    # No fallback to the server's study gold file for a self-service session: with
    # one, anyone could read the study's answers by naming rows after its mention ids.
    if cfg.debug_show_gold and not cfg.gold_col:
        raise ValueError(ADD_GOLD_COL)
