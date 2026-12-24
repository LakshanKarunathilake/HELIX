"""
ELTool FastAPI backend.

Run from the ELTool root:
    uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import csv
import functools
import glob
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import threading
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
import requests

logger = logging.getLogger(__name__)

from fastapi import FastAPI, HTTPException, UploadFile, File, Body, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eltool.config import SLUG_RE, GraphConnection, KBConfig, SessionConfig
from eltool import feedback as fb
from eltool.provenance import classify_method
from eltool.suggestions import session_suggestions, suggestion_payload, unsure_cut
from eltool.review import review_payload
from eltool.hosting import auth_enabled, check_neo4j_uri, check_outbound_url, cors_origins, hosted_mode
from eltool import checks, decisions, invites, limits, near_tie, same_word, selfservice, userdb
from eltool.auth import (annotator_access, auth_gate, creator_access, csrf_gate, current_user,
                         require_admin, session_access, session_owner_access)
from api import auth_routes, review_routes
from eltool.context_upload import ContextUploadError, extract_context_zip
from eltool.graph_client import GraphDriverError, GraphError, Neo4jGraphClient, load_neo4j_settings
from eltool.graph_pool import GraphClientPool, resolve_graph_client
from eltool.hosting import UnsafeURLError
from eltool.secrets import fill_graph_secret, fill_kb_secret, mask_session, merge_secrets
from eltool import kb_client
from eltool.abbrev import expand_mention, find_abbreviations
from eltool.kb_client import KBClient, entity_url, fetch_entity
from eltool.llm_reranker import LLMRerankError, LLMReranker
from eltool.outbound import ADMIN, OutboundPolicy, policy_for
from eltool.metrics import metrics
from eltool.session import (
    ai_answers_path, checks_path, input_copy_path, list_sessions, output_csv_path, output_snapshot_path,
    reflection_path, session_config_path, session_dir,
)
from eltool.store import (
    ANNOTATOR_COL, AUTO_MATCH_COL, CONFIDENCE_COL, FILLED_FROM_COL, HINT_COL, LAST_METHOD_COL,
    LLM_COL, MAX_CELL_CHARS, ROUTE_COL, copy_csv, detect_delimiter, find_resume_index,
    format_candidates, human_decided, init_output, load_input, load_output, next_revision,
    save_output, spreadsheet_safe_cell, stamp_script, write_feedback, write_row,
)

# Request size limits. A saved value is limited to MAX_CELL_CHARS (eltool.store).
MAX_LABEL_CHARS = 256
MAX_CONTEXT_CHARS = 20_000
MAX_GRAPH_IDS = 200            # candidate ids whose neighbourhoods are fetched
MAX_DOCUMENT_CUIS = 2000       # accepted ids of one document (only links among them)
MAX_FILE_NAME_BYTES = 150
Cell = Annotated[str, Field(max_length=MAX_CELL_CHARS)]

# Output CSVs are written by full-file read-modify-write, so concurrent saves
# (e.g. Auto-match firing many at once) must be serialised or they clobber each
# other's rows. One process-wide lock guards every write.
_WRITE_LOCK = threading.Lock()

# A hosted server publishes no API documentation.
_NO_DOCS = ({"docs_url": None, "redoc_url": None, "openapi_url": None}
            if hosted_mode() else {})
app = FastAPI(title="ELTool API", version="2.2.0", **_NO_DOCS)
# Registered before CORS so CORS is the outer layer: a 401 or 403 from a gate still
# carries CORS headers, and preflight requests never reach the gates. The last one
# registered runs first, so a caller without a login gets 401 before the origin check.
app.middleware("http")(csrf_gate)
app.middleware("http")(auth_gate)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)

_TMP = Path("/tmp/eltool_uploads")
_TMP.mkdir(exist_ok=True)

MAX_CONTEXT_UPLOAD = 50 * 1024 * 1024
# A non-admin's context zip may unpack to this many times its upload cap, and
# hold this many files (admins: extract_context_zip's defaults).
CONTEXT_UNPACK_FACTOR = 10
SELF_CONTEXT_MAX_MEMBERS = 5000


app.include_router(auth_routes.router)
app.include_router(review_routes.router)


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError):
    """422 without the rejected values: they may be huge, or secrets."""
    detail = [{"type": e.get("type"), "msg": e.get("msg"),
               "loc": [x if isinstance(x, int) else str(x)[:100] for x in e.get("loc", ())]}
              for e in exc.errors()[:20]]
    return JSONResponse({"detail": detail}, status_code=422)


def _firebase_web_config() -> dict | None:
    """The public web-SDK config the login page needs (identifiers, not secrets)."""
    if not auth_enabled():
        return None
    cfg = {
        "apiKey": os.environ.get("HELIX_FIREBASE_API_KEY", ""),
        "authDomain": os.environ.get("HELIX_FIREBASE_AUTH_DOMAIN", ""),
        "projectId": os.environ.get("HELIX_FIREBASE_PROJECT_ID", ""),
    }
    return cfg if all(cfg.values()) else None


@app.get("/api/info")
def get_info():
    cfg = selfservice.settings()
    return {"hosted": hosted_mode(), "auth": auth_enabled(), "firebase": _firebase_web_config(),
            "notice": os.environ.get("HELIX_NOTICE", "").strip() or None,
            "open_signup": cfg.open_signup,
            "limits": {"max_sessions": cfg.max_sessions, "max_upload_mb": cfg.max_upload_mb,
                       "max_rows": cfg.max_rows, "max_context_mb": cfg.max_context_mb}}


def _require_session_name(name: str) -> str:
    """A session name from the URL path must be a slug, so it can never name
    '..', '.' or anything outside the sessions folder."""
    if not isinstance(name, str) or not SLUG_RE.fullmatch(name):
        raise HTTPException(404, "Session not found")
    return name


def _safe_filename(name: str) -> str:
    """The client's file name without any folders, cut (from the front, keeping the
    extension) to a length in bytes that any filesystem accepts."""
    base = Path(name).name
    return base.encode("utf-8", "ignore")[-MAX_FILE_NAME_BYTES:].decode("utf-8", "ignore")


def _out(name: str, user: userdb.User | None) -> Path:
    """The caller's annotation layer: their own file in auth mode, else annotated.csv."""
    return output_csv_path(name, user.id if user else None)


def _who(cfg: SessionConfig, user: userdb.User | None) -> str:
    """The name stamped in the annotator column: the signed-in user, else the session's."""
    return user.name if user else cfg.annotator


def _decision_log(user: userdb.User | None):
    """The decision-log transaction for a layer write (a no-op with auth off).

    Used inside the ``_WRITE_LOCK`` section, with ``tx.add`` before the CSV
    write: a failed insert stops the save, a failed save rolls back the log.
    """
    return decisions.transaction() if user is not None else nullcontext()


def _layer_values(out_df: pd.DataFrame, idx: int, kbs) -> dict[str, str]:
    """The caller's current value for each of ``kbs`` on row ``idx`` ("" if none)."""
    return {kb: str(out_df.at[idx, kb] or "")
            if kb in out_df.columns and idx in out_df.index else "" for kb in kbs}


def _check_annotations(annotations: dict[str, str], kb_names: list[str]) -> None:
    """Auth mode: a save names only the session's KB columns, so it cannot write
    another column of the layer (the annotator name, frozen provenance, ...)."""
    if not annotations:
        raise HTTPException(400, "No annotations given.")
    unknown = [k for k in annotations if k not in kb_names]
    if unknown:
        raise HTTPException(400, f"Unknown KB: {', '.join(unknown)} "
                            f"(this session's KBs: {', '.join(kb_names)}).")


def _row_states(out_df: pd.DataFrame, idx: int, kb_names: list[str],
                update: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(after, before) for a decision-log entry: the row's value in EVERY session
    KB after the write, and before it. A decision always holds the complete row
    state, so a KB the write did not touch keeps its earlier value instead of
    reading as missing. Call before the write, under the same lock."""
    before = _layer_values(out_df, idx, kb_names)
    return {**before, **update}, before


def _int_or_none(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None


def _check_context_folder(folder: str | None, name: str) -> None:
    """Hosted mode: only the session's own uploaded context folder is allowed."""
    if not folder or not hosted_mode():
        return
    try:
        ok = Path(folder).resolve() == (session_dir(name) / "context").resolve()
    except (OSError, ValueError, RuntimeError):
        ok = False
    if not ok:
        raise HTTPException(
            400, "In hosted mode, upload context texts instead of naming a server folder.")


def _check_confined(cfg: SessionConfig, name: str) -> None:
    """Hosted mode backstop: a session only reads files inside its own folder."""
    if not hosted_mode():
        return
    try:
        ok = Path(cfg.input_path).resolve().is_relative_to(session_dir(name).resolve())
    except (OSError, ValueError, RuntimeError):
        ok = False
    if not ok:
        raise HTTPException(400, "This session's input file is outside its session folder.")
    _check_context_folder(cfg.context_folder, name)


def _caller_limited(route):
    """Route decorator: while the route runs, a non-admin caller's outbound
    calls on an admin-made session count against their own hourly and
    parallel limits (keyed on their user id). Admins and auth off stay
    unlimited; a self-service session's calls count against its owner, as
    before, whoever calls."""
    @functools.wraps(route)
    def wrapper(*args, **kwargs):
        user = kwargs.get("user")
        uid = user.id if user is not None and user.role != "admin" else None
        with limits.limit_caller(uid):
            return route(*args, **kwargs)
    return wrapper


def _strict_kw(policy: OutboundPolicy) -> dict:
    """``{"policy": policy}`` for a self-service session, else nothing: admin
    sessions call the KB, graph and LLM helpers exactly as before."""
    return {"policy": policy} if policy.strict else {}


def _check_hosted_urls(cfg: SessionConfig, policy: OutboundPolicy = ADMIN) -> None:
    """Hosted mode, or a self-service session: refuse KB, Neo4j and LLM addresses
    the outbound guard blocks, at save time, so the creator sees why instead of
    an empty candidate list."""
    if not hosted_mode() and not policy.strict:
        return
    checks = [(f"kbs[{i}].endpoint_url", check_outbound_url, kb.endpoint_url)
              for i, kb in enumerate(cfg.kbs)]
    if cfg.graph is not None:
        checks.append(("graph.uri", check_neo4j_uri, cfg.graph.uri))
    if cfg.llm_base_url:
        checks.append(("llm_base_url", check_outbound_url, cfg.llm_base_url))
    for field, check, url in checks:
        try:
            check(url, strict=policy.strict)
        except UnsafeURLError as e:
            raise HTTPException(400, f"{field}: {e}")


# ── sessions ────────────────────────────────────────────────────────────────

@app.get("/api/sessions")
def get_sessions(request: Request):
    names = list_sessions()
    user = current_user(request)
    if auth_enabled() and user is None:
        raise HTTPException(401, "Not signed in")
    if user is not None and user.role != "admin":
        mine = set(userdb.sessions_for(user.id))
        names = [n for n in names if n in mine]
    body: dict[str, Any] = {"sessions": names}
    if user is not None:  # auth off has no accounts: the reply stays as it was
        body["owned"] = [n for n in userdb.owned_sessions(user.id) if n in names]
        if user.role == "admin":
            emails: dict[int, str] = {}
            owners: dict[str, str] = {}
            for n in names:
                oid = userdb.owner_of(n)
                if oid is None:
                    continue
                if oid not in emails:
                    owner = userdb.get_user(oid)
                    emails[oid] = owner.email if owner else ""
                if emails[oid]:
                    owners[n] = emails[oid]
            body["quota"] = None
            body["owners"] = owners
        else:
            body["quota"] = {"used": userdb.count_owned(user.id),
                             "max": selfservice.settings().max_sessions}
    return body


def _may_create(request: Request) -> userdb.User | None:
    """Dependency for creating a session: ``creator_access`` (admins and
    annotators) when HELIX_OPEN_SIGNUP is on; otherwise admins only, with the
    same 403 as before the setting existed."""
    if selfservice.settings().open_signup:
        return creator_access(request)
    return require_admin(request)


def _may_test(request: Request) -> userdb.User | None:
    """Dependency for the connection tests: as ``_may_create``, except that an
    annotator who already owns a self-service session may test with
    HELIX_OPEN_SIGNUP off (the owner routes key on the owner row, not the flag)."""
    if selfservice.settings().open_signup:
        return creator_access(request)
    user = current_user(request)
    if (user is not None and user.role == "annotator"
            and userdb.count_owned(user.id) > 0):
        return user
    return require_admin(request)


def _test_policy(user: userdb.User | None, session_name: str | None) -> OutboundPolicy:
    """The outbound policy of a connection test. An admin (or auth off): ADMIN,
    as before. Anyone else: strict, a named session must be their own (404
    otherwise, whether or not it exists), and the test counts against their
    hourly limit (429). An admin testing for a named self-service session
    (one with an owner row) gets that session's strict policy, as its calls do."""
    if user is None or user.role == "admin":
        if session_name and SLUG_RE.fullmatch(session_name):
            return policy_for(session_name)
        return ADMIN
    if session_name and userdb.owner_of(session_name) != user.id:
        raise HTTPException(404, "Session not found")
    try:
        limits.check_test_rate(user.id)
    except limits.LimitExceeded as e:
        raise HTTPException(429, str(e))
    return OutboundPolicy(strict=True, owner_id=user.id)


# A pending upload (written by parse-file, used by create) is named
# ``u<uploader id>-<32 hex>_<file name>``. The server writes the prefix and the
# random part; the client's file name (cut to a bare name by _safe_filename)
# only ever follows them, so it cannot make a file look like someone else's.
_PENDING_RE = re.compile(r"u(\d+)-[0-9a-f]{32}_")
PENDING_MAX_PER_USER = 3
PENDING_MAX_AGE_SECONDS = 3600
_UPLOAD_CHUNK = 1024 * 1024


def _pending_owner(path: Path) -> int | None:
    m = _PENDING_RE.match(path.name)
    return int(m.group(1)) if m else None


def _pending_files() -> list[Path]:
    try:
        return [p for p in _TMP.iterdir() if _pending_owner(p) is not None and p.is_file()]
    except OSError:
        return []


def _drop(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove the pending upload %s", path.name)


def _sweep_pending(user: userdb.User, trim: bool = False) -> None:
    """Remove non-admins' pending uploads older than an hour and, with ``trim``,
    all but ``user``'s newest PENDING_MAX_PER_USER. Admins' files are left alone,
    as before."""
    now = datetime.now(timezone.utc).timestamp()
    roles: dict[int, str | None] = {}
    mine: list[tuple[float, Path]] = []
    for p in _pending_files():
        owner = _pending_owner(p)
        if owner not in roles:
            u = userdb.get_user(owner)
            roles[owner] = u.role if u else None
        if roles[owner] == "admin":
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if now - mtime > PENDING_MAX_AGE_SECONDS:
            _drop(p)
        elif owner == user.id:
            mine.append((mtime, p))
    if trim:
        newest_first = sorted(mine, key=lambda t: (t[0], t[1].name), reverse=True)
        for _, p in newest_first[PENDING_MAX_PER_USER:]:
            _drop(p)


async def _save_capped(file: UploadFile, dest: Path, limit: int) -> bool:
    """Copy ``file`` to ``dest`` in chunks, never reading past ``limit`` plus one
    byte. False when it is bigger than ``limit``."""
    size = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(min(_UPLOAD_CHUNK, limit + 1 - size))
            if not chunk:
                return True
            size += len(chunk)
            if size > limit:
                return False
            out.write(chunk)


def _read_capped_table(path: Path, max_rows: int) -> tuple[pd.DataFrame, str]:
    """Load a non-admin's upload: 400 if unreadable or without a data row, 413
    if it has more than ``max_rows`` rows."""
    try:
        df, delimiter = load_input(path, detect_delimiter(path))
    except Exception:
        raise HTTPException(400, "That file could not be read as a CSV or TSV.") from None
    if len(df.columns) == 0 or len(df) == 0:
        raise HTTPException(400, "That file has no data rows.")
    if len(df) > max_rows:
        raise HTTPException(413, f"That file has more than {max_rows} rows. "
                                 "Split it or remove rows you don't need.")
    return df, delimiter


@app.post("/api/sessions/parse-file")
async def parse_file(file: UploadFile = File(...), user=Depends(_may_create)):
    """Upload a CSV/TSV, return columns + preview. File stored in /tmp.

    A non-admin's upload is capped (size, rows), bound to them and tidied up
    (see ``_sweep_pending``); an admin's is as it always was."""
    filename = _safe_filename(file.filename or "") or "upload.csv"
    stem = f"u{user.id}-" if user is not None else ""
    tmp_path = _TMP / f"{stem}{uuid.uuid4().hex}_{filename}"
    if user is None or user.role == "admin":
        content = await file.read()
        tmp_path.write_bytes(content)
        delimiter = detect_delimiter(tmp_path)
        df, delimiter = load_input(tmp_path, delimiter)
    else:
        cfg = selfservice.settings()
        done = False
        try:
            await run_in_threadpool(_sweep_pending, user)
            if not await _save_capped(file, tmp_path, cfg.max_upload_mb * 1024 * 1024):
                raise HTTPException(413, f"That file is over {cfg.max_upload_mb} MB. "
                                         "Split it or remove columns you don't need.")
            df, delimiter = await run_in_threadpool(_read_capped_table, tmp_path, cfg.max_rows)
            await run_in_threadpool(_sweep_pending, user, True)
            done = True
        finally:
            if not done:
                _drop(tmp_path)
    return {
        "filename": filename,
        "delimiter": delimiter,
        "columns": list(df.columns),
        "preview": df.head(5).fillna("").to_dict(orient="records"),
        "total_rows": len(df),
        "tmp_path": str(tmp_path),
    }


class CreateSessionRequest(BaseModel):
    session_name: str
    annotator: str
    tmp_path: str
    original_filename: str
    delimiter: str
    label_column: str
    info_columns: list[str] = []
    kbs: list[dict[str, Any]] = []
    context_folder: str | None = None
    doc_id_col: str | None = None
    span_col: str | None = None
    auto_select_secs: int = 5
    score_tie_threshold: float = 0.02
    entity_type_col: str | None = None
    enable_llm_rerank: bool = False
    llm_provider: str = "anthropic"
    llm_base_url: str | None = None
    llm_model: str = "claude-haiku-4-5"
    llm_top_n: int = 10
    llm_prompt: str | None = None
    llm_api_key: str | None = None
    llm_cache_only: bool = False
    enable_graph: bool = False
    graph: dict[str, Any] | None = None
    graph_pin_threshold: float = 0.90
    graph_switch_margin: float = 0.02
    enable_auto_select: bool = True
    study_condition: str = ""
    collect_feedback: bool = False
    debug_show_gold: bool = False
    gold_col: str | None = None
    review_mode: bool = False
    review_spotcheck_rate: float = 0.1


def _check_gold_col(cfg: SessionConfig, path: Path | str) -> None:
    """The gold column must be a column of the input file, and not the label."""
    if not cfg.gold_col:
        return
    if cfg.gold_col == cfg.label_column:
        raise HTTPException(400, "gold_col: The gold column must differ from the label column.")
    try:
        columns = list(pd.read_csv(path, sep=cfg.delimiter, nrows=0, dtype=str).columns)
    except Exception:
        raise HTTPException(400, "That file could not be read as a CSV or TSV.") from None
    if cfg.gold_col not in columns:
        raise HTTPException(400, "gold_col: That column is not in the file.")


def _upload_source(req: CreateSessionRequest,
                   uploader: userdb.User | None = None) -> tuple[Path, str]:
    """(the uploaded file, the safe original file name), or 400. With
    ``uploader`` the file must be one that user's parse-file wrote."""
    # tmp_path must be a file parse-file wrote: a direct child of the upload dir.
    try:
        src = Path(req.tmp_path).resolve()
        is_upload = src.parent == _TMP.resolve() and src.is_file()
        if is_upload and uploader is not None:
            is_upload = _pending_owner(src) == uploader.id
    except (OSError, ValueError, RuntimeError):
        is_upload = False
    if not is_upload:
        raise HTTPException(400, "Uploaded file not found — please re-upload.")
    filename = _safe_filename(req.original_filename)
    if filename in ("", ".", ".."):
        raise HTTPException(400, "Invalid original file name.")
    return src, filename


@app.post("/api/sessions")
def create_session(req: CreateSessionRequest, admin=Depends(_may_create)):
    if admin is not None and admin.role != "admin":
        return _create_self_service(req, admin)
    # Everything is validated before the first side effect (mkdir / move).
    if not SLUG_RE.fullmatch(req.session_name):
        raise HTTPException(400, "session_name must contain only letters, digits, '-' or '_'.")
    src, filename = _upload_source(req)
    sess_path = session_dir(req.session_name)
    if hosted_mode() and sess_path.exists():
        raise HTTPException(409, f"A session named '{req.session_name}' already exists.")

    try:
        kbs = [KBConfig(**k) for k in req.kbs]
    except ValidationError as e:
        raise HTTPException(400, _safe_validation_error(e))
    except Exception as e:
        raise HTTPException(400, f"Invalid KB config ({type(e).__name__})")

    _check_context_folder(req.context_folder, req.session_name)
    if req.context_folder and not Path(req.context_folder).is_dir():
        raise HTTPException(400, f"Context folder not found: {req.context_folder}")

    dest = input_copy_path(req.session_name, filename)
    try:
        cfg = SessionConfig(
            session_name=req.session_name,
            # Auth mode: the signed-in admin, never a name the client typed.
            annotator=admin.name if admin else req.annotator,
            input_path=str(dest),
            delimiter=req.delimiter,
            label_column=req.label_column,
            info_columns=req.info_columns,
            kbs=kbs,
            context_folder=req.context_folder,
            doc_id_col=req.doc_id_col,
            span_col=req.span_col,
            auto_select_secs=req.auto_select_secs,
            score_tie_threshold=req.score_tie_threshold,
            entity_type_col=req.entity_type_col,
            enable_llm_rerank=req.enable_llm_rerank,
            llm_provider=req.llm_provider,
            llm_base_url=req.llm_base_url,
            llm_model=req.llm_model,
            llm_top_n=req.llm_top_n,
            llm_prompt=req.llm_prompt,
            llm_api_key=req.llm_api_key,
            llm_cache_only=req.llm_cache_only,
            enable_graph=req.enable_graph,
            graph=req.graph,
            graph_pin_threshold=req.graph_pin_threshold,
            graph_switch_margin=req.graph_switch_margin,
            enable_auto_select=req.enable_auto_select,
            study_condition=req.study_condition,
            collect_feedback=req.collect_feedback,
            debug_show_gold=req.debug_show_gold,
            gold_col=req.gold_col or None,
            review_mode=req.review_mode,
            review_spotcheck_rate=req.review_spotcheck_rate,
        )
    except ValidationError as e:
        raise HTTPException(400, _safe_validation_error(e))
    _check_hosted_urls(cfg)
    _check_gold_col(cfg, src)

    sess_path.mkdir(parents=True, exist_ok=True)
    # shutil.move, not rename: the upload dir and the sessions volume can be
    # different filesystems (Docker), where rename fails with EXDEV.
    shutil.move(str(src), str(dest))
    cfg.save(session_config_path(req.session_name))
    df, _ = load_input(dest, req.delimiter)
    with _WRITE_LOCK:
        init_output(_out(req.session_name, admin), df, [k.name for k in kbs], cfg.annotator)
    return {"session_name": req.session_name}


def _undo_self_service_create(name: str, owner_id: int, src: Path, dest: Path,
                              sess_path: Path, *, moved: bool, made_dir: bool,
                              was_member: bool) -> None:
    """Undo a failed self-service create: the owner row and membership (one
    transaction, first, so the slot is never stranded), the moved upload (back
    where parse-file left it, so it can be used again) and the folder. Each step
    is independent: a failure is logged (the step and the error type only, never
    the body) and the rest still run. Never raises, so the request reports the
    original error."""
    try:
        userdb.release_session_slot(name, owner_id, keep_membership=was_member)
    except Exception as e:
        logger.error("Could not release the slot of failed session %s (%s); "
                     "its owner row may remain", name, type(e).__name__)
    if moved:
        try:
            shutil.move(str(dest), str(src))
        except Exception as e:
            logger.warning("Could not return the upload of failed session %s (%s)",
                           name, type(e).__name__)
    if made_dir:
        try:
            shutil.rmtree(sess_path)
        except Exception as e:
            logger.warning("Could not remove the folder of failed session %s (%s)",
                           name, type(e).__name__)
        if sess_path.exists():
            logger.warning("The folder of failed session %s was left behind", name)


_CREATE_MARKER = ".creating"   # in a session folder while its create is in flight


def _marker_is(sess_path: Path, token: str) -> bool:
    try:
        return (sess_path / _CREATE_MARKER).read_text() == token
    except OSError:
        return False


def _undo_own_create(token: str, name: str, owner_id: int, src: Path, dest: Path,
                     sess_path: Path, *, moved: bool, was_member: bool) -> None:
    """Undo a failed create, but only state that is provably this create's own:
    a folder still carrying our marker (with its owner row), or, when the folder
    is gone, the owner row if it is still ours. A folder with another marker, or
    none, belongs to a later session of the same name (the owner deleted this
    one and made it again): touch nothing. Under the write lock so a DELETE and
    a new create cannot swap the state in between; the undo itself never takes it."""
    with _WRITE_LOCK:
        if sess_path.is_dir():
            if not _marker_is(sess_path, token):
                return
            _undo_self_service_create(name, owner_id, src, dest, sess_path,
                                      moved=moved, made_dir=True, was_member=was_member)
        elif userdb.owner_of(name) == owner_id:
            _undo_self_service_create(name, owner_id, src, dest, sess_path,
                                      moved=False, made_dir=False, was_member=was_member)


def _create_self_service(req: CreateSessionRequest, user: userdb.User) -> dict:
    """A non-admin's own session (HELIX_OPEN_SIGNUP on; ``_may_create`` checked it).

    The typed name becomes ``u<id>-<slug>``, the body is clamped to the field
    allow-list and the outbound rules are strict. The owner's slot is claimed
    atomically before anything is written, so two simultaneous requests cannot
    both take the last one; any failure after the claim undoes it.
    """
    limit = selfservice.settings().max_sessions
    try:
        name = selfservice.session_name_for(user.id, req.session_name)
        body = selfservice.clamp_for_self_service(req.model_dump(), owner_name=user.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    src, filename = _upload_source(req, user)
    shown = selfservice.display_name(name)
    taken = HTTPException(409, f"You already have a session named '{shown}'.")
    if userdb.owner_of(name) is not None or session_dir(name).exists():
        raise taken
    if userdb.get_user(user.id) is None:
        raise HTTPException(403, "Your account was not found")
    was_member = userdb.is_member(name, user.id)
    sess_path = session_dir(name)
    dest = input_copy_path(name, filename)
    made_dir = moved = failed = False
    token = secrets.token_hex(16)   # marks the folder as THIS create's own
    # The slot (the owner row) and the folder come into being together, under the
    # write lock: a DELETE takes the same lock, so it never meets an owner row
    # whose folder is not there yet (it would treat that as a stranded slot, free
    # it, and leave this create to finish an ownerless session). Both steps are
    # quick; the slow host check below runs outside the lock.
    with _WRITE_LOCK:
        claimed = userdb.claim_session_slot(name, user.id, limit)
        if claimed:
            try:
                sess_path.mkdir(parents=True)
                made_dir = True
                (sess_path / _CREATE_MARKER).write_text(token)
            except Exception as e:
                logger.warning("Creating the folder of session %s failed (%s)",
                               name, type(e).__name__)
                failed = True
                _undo_self_service_create(name, user.id, src, dest, sess_path,
                                          moved=False, made_dir=made_dir,
                                          was_member=was_member)
    if not claimed:
        if userdb.owner_of(name) is not None:
            raise taken
        raise HTTPException(409, f"You already have {userdb.count_owned(user.id)} of {limit} "
                            "sessions. Delete one to create another.")
    if failed:
        raise HTTPException(400, "Could not create the session")

    try:
        try:
            kbs = [KBConfig(**k) for k in body.pop("kbs")]
            # the session's own uploaded context, never a folder from the body
            body["context_folder"] = str(sess_path / "context")
            cfg = SessionConfig(**body, kbs=kbs, session_name=name, input_path=str(dest))
        except ValidationError as e:
            raise HTTPException(400, _safe_validation_error(e))
        try:
            selfservice.check_self_service_config(cfg)
        except ValueError as e:
            raise HTTPException(400, str(e))
        _check_gold_col(cfg, src)
        # the same file that is moved below, parsed before the global lock is held
        df, _ = load_input(src, cfg.delimiter)
        # One write section. The owner may have deleted the session (and made it
        # again) while the host check ran: write only into the folder that still
        # carries this create's own marker.
        with _WRITE_LOCK:
            if (userdb.owner_of(name) != user.id or not sess_path.is_dir()
                    or not _marker_is(sess_path, token)):
                raise HTTPException(409, "This session was deleted while it was being "
                                    "created. Create it again.")
            shutil.move(str(src), str(dest))
            moved = True
            cfg.save(session_config_path(name))
            init_output(_out(name, user), df, [k.name for k in kbs], cfg.annotator)
            (sess_path / _CREATE_MARKER).unlink(missing_ok=True)
    except BaseException as e:
        _undo_own_create(token, name, user.id, src, dest, sess_path,
                         moved=moved, was_member=was_member)
        if isinstance(e, HTTPException) or not isinstance(e, Exception):
            raise
        # Never echo str(e): it may hold the body (secrets).
        logger.warning("Creating session %s failed (%s)", name, type(e).__name__)
        raise HTTPException(400, f"Could not create the session ({type(e).__name__})") from None
    return {"session_name": name}


@app.get("/api/sessions/{name}")
def get_session(name: str, user=Depends(session_access)):
    cfg = _load_cfg(name)
    # Secrets (LLM key, KB headers, Neo4j password) are write-only: masked here.
    return mask_session(cfg)


def _self_service_update(name: str, body: dict, existing: SessionConfig,
                         user: userdb.User) -> SessionConfig:
    """The owner's edit of their self-service session: the body is clamped to the
    field allow-list and laid over the stored config (which keeps everything the
    owner may not set), secrets are merged, then the strict checks run."""
    try:
        clamped = selfservice.clamp_for_self_service(body, owner_name=user.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    merged = existing.model_dump()
    # A key left out of the body counts as blank, so merge_secrets reuses the
    # stored one only while it still goes to the same LLM.
    merged["llm_api_key"] = None
    merged.update(clamped)
    merged["context_folder"] = str(session_dir(name) / "context")
    merged = merge_secrets(merged, existing)
    merged["session_name"] = name
    merged["input_path"] = existing.input_path
    try:
        cfg = SessionConfig(**merged)
    except ValidationError as e:
        raise HTTPException(400, _safe_validation_error(e))
    except Exception as e:
        raise HTTPException(400, f"Could not save session ({type(e).__name__})")
    try:
        selfservice.check_self_service_config(cfg)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _check_hosted_urls(cfg, OutboundPolicy(strict=True, owner_id=user.id))
    _check_gold_col(cfg, cfg.input_path)
    return cfg


@app.put("/api/sessions/{name}")
def update_session(name: str, body: dict = Body(...), admin=Depends(session_owner_access)):
    existing = _load_cfg(name)
    if admin is not None and admin.role != "admin":
        # session_owner_access: an annotator who owns this self-service session
        cfg = _self_service_update(name, body, existing, admin)
    else:
        # Blank secrets keep the stored value while the address is unchanged.
        body = merge_secrets(body, existing)
        # The input file and the name are fixed at creation; a PUT cannot repoint
        # the session at another file (or another session's folder).
        body["session_name"] = name
        body["input_path"] = existing.input_path
        _check_context_folder(body.get("context_folder"), name)
        try:
            cfg = SessionConfig(**body)
        except ValidationError as e:
            raise HTTPException(400, _safe_validation_error(e))
        except Exception as e:
            raise HTTPException(400, f"Could not save session ({type(e).__name__})")
        # a self-service session keeps its strict rules when an admin saves it
        _check_hosted_urls(cfg, policy_for(name))
        _check_gold_col(cfg, cfg.input_path)
    try:
        cfg.save(session_config_path(name))
        df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
        with _WRITE_LOCK:
            init_output(_out(name, admin), df, [k.name for k in cfg.kbs], cfg.annotator)
    except ValidationError as e:
        raise HTTPException(400, _safe_validation_error(e))
    except Exception as e:
        # Never echo str(e) here: it may embed the merged body (secrets).
        raise HTTPException(400, f"Could not save session ({type(e).__name__})")
    return {"ok": True}


@app.post("/api/sessions/{name}/context")
async def upload_context(name: str, file: UploadFile = File(...),
                         user=Depends(session_owner_access)):
    """Upload a .zip of <doc_id>.txt files as this session's context folder.
    An admin may send up to 50 MB; a self-service owner up to their limit."""
    cfg = _load_cfg(name)
    limit, shown = MAX_CONTEXT_UPLOAD, "50"
    unpack: dict[str, int] = {}          # admins: extract_context_zip's own limits
    if user is not None and user.role != "admin":
        mb = selfservice.settings().max_context_mb
        limit, shown = mb * 1024 * 1024, str(mb)
        # Bound what a small zip can unpack to: ten times the upload cap.
        unpack = {"max_total_bytes": CONTEXT_UNPACK_FACTOR * limit,
                  "max_members": SELF_CONTEXT_MAX_MEMBERS}
    tmp = _TMP / f"{uuid.uuid4().hex}_ctx.zip"
    try:
        size = 0
        with open(tmp, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"Context zip is larger than {shown} MB.")
                out.write(chunk)
        dest = session_dir(name) / "context"

        def _finish() -> int:
            n = extract_context_zip(tmp, dest, **unpack)
            cfg.context_folder = str(dest)
            cfg.save(session_config_path(name))
            return n

        try:
            # Blocking extract/writes run off the event loop.
            count = await run_in_threadpool(_finish)
        except ContextUploadError as e:
            raise HTTPException(400, str(e))
        return {"files": count}
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/llm/default-prompt")
def llm_default_prompt():
    from eltool.llm_reranker import DEFAULT_SYSTEM_PROMPT
    return {"prompt": DEFAULT_SYSTEM_PROMPT}


@app.delete("/api/sessions/{name}")
def delete_session(name: str, user=Depends(session_owner_access)):
    path = session_dir(_require_session_name(name))
    with _WRITE_LOCK:   # no save can log a decision between the check and the delete
        if not path.exists():
            if auth_enabled() and userdb.owner_of(name) is not None:
                # a stranded slot: the folder is gone but the owner row is not
                return _clear_stranded(name, user)
            raise HTTPException(404, "Session not found")
        if user is not None and user.role != "admin":
            # session_owner_access: the owner of this self-service session. Their
            # own logged work goes with it; anyone else's needs an admin.
            ask_admin = HTTPException(409, "Ask an admin to delete this session")
            if not decisions.only_user_logged(name, user.id):
                raise ask_admin
            # The history first, re-checked in its own transaction: if the folder
            # then fails to go, the owner can simply delete again.
            try:
                decisions.delete_history(name, only_user=user.id)
            except ValueError:
                raise ask_admin from None
            shutil.rmtree(path)
        else:
            if auth_enabled() and decisions.has_decisions(name):
                raise HTTPException(409,
                                    "This session has logged decisions and cannot be deleted")
            if auth_enabled() and decisions.has_adjudications(name):
                raise HTTPException(409, "This session has adjudications and cannot be deleted")
            shutil.rmtree(path)
        if auth_enabled():
            userdb.delete_memberships_for_session(name)
            userdb.delete_owner(name)   # no-op for an admin-made session
            invites.forget_session(name)
    return {"ok": True}


def _clear_stranded(name: str, user: userdb.User | None) -> dict:
    """Free the slot of a self-service session whose folder is gone (the owner
    row would otherwise count against its owner's quota for ever). The owner
    may do it under the same rule as a delete (their own logged work goes, and
    anyone else's needs an admin); an admin may always, and the log is kept."""
    if user is not None and user.role != "admin":
        ask_admin = HTTPException(409, "Ask an admin to delete this session")
        if not decisions.only_user_logged(name, user.id):
            raise ask_admin
        try:
            decisions.delete_history(name, only_user=user.id)
        except ValueError:
            raise ask_admin from None
    userdb.delete_memberships_for_session(name)
    userdb.delete_owner(name)
    invites.forget_session(name)
    return {"ok": True}


# ── progress ─────────────────────────────────────────────────────────────────

@app.get("/api/sessions/{name}/progress")
def get_progress(name: str, user=Depends(session_access)):
    cfg = _load_cfg(name)
    kb_names = [k.name for k in cfg.kbs]
    out_path = _out(name, user)
    # Read-only + vectorised: never write the output here (it would fight with
    # concurrent annotation writes and is O(n) per poll).
    if out_path.exists():
        out_df = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        # A layer written before a KB was added has no column for it yet:
        # count it as blank (in memory only; the file is not rewritten here).
        for kb in kb_names:
            if kb not in out_df.columns:
                out_df[kb] = ""
    else:
        df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
        out_df = load_output(out_path, df, kb_names)
    total = len(out_df)
    if kb_names and total:
        filled = pd.Series(True, index=out_df.index)
        for kb in kb_names:
            filled &= out_df[kb].astype(str).str.strip() != ""
        done = int(filled.sum())
        resume = total if bool(filled.all()) else int((~filled).to_numpy().argmax())
    else:
        done, resume = 0, 0
    result: dict[str, Any] = {"total": total, "done": done, "resume_idx": resume}
    if cfg.review_mode:
        routes = (out_df[ROUTE_COL].astype(str) if ROUTE_COL in out_df.columns
                  else pd.Series("", index=out_df.index))
        queue = [int(i) for i in out_df.index[routes.isin(["review", "spotcheck"])]]
        first_open = next((i for i in queue
                           if not all(str(out_df.at[i, kb]).strip() for kb in kb_names)),
                          len(out_df))
        result["queue"] = queue
        result["resume_idx"] = first_open
    return result


# ── rows ──────────────────────────────────────────────────────────────────────

def build_gold_report(gold: str | None, lookup) -> list[dict]:
    """Per gold component: is it in the index, and what is it?

    This is the distinction that matters when diagnosing a miss — a gold that is
    absent from the index is a coverage failure no reranking can fix, whereas an
    indexed gold that was not ranked first is a ranking failure that can be.
    `found` is None (not False) when the lookup itself failed, so a broken KB is
    never reported as a missing concept.
    """
    out: list[dict] = []
    for cid in [c.strip() for c in str(gold or "").split("|") if c.strip()]:
        try:
            ent = lookup(cid)
        except Exception as exc:  # noqa: BLE001
            out.append({"id": cid, "found": None, "error": str(exc)})
            continue
        if not ent:
            out.append({"id": cid, "found": False})
            continue
        aliases = ent.get("all_aliases") or ent.get("aliases") or []
        out.append({
            "id": cid,
            "found": True,
            "label": ent.get("primary_alias") or (aliases[0] if aliases else cid),
            "semantic_groups": ent.get("semantic_groups") or "",
            "semantic_types": ent.get("semantic_types") or "",
            "definition": ent.get("definition") or "",
            "n_aliases": len(aliases),
        })
    return out


MAX_GOLD_IDS = 10   # gold concepts looked up per row

_GOLD_FILE = Path(__file__).resolve().parent.parent / "eval" / "out" / "study_gold.csv"


def _lookup_gold(uid: str) -> str | None:
    """Gold for one mention, read from the separate gold file (debug mode only)."""
    if not uid or not _GOLD_FILE.exists():
        return None
    try:
        g = pd.read_csv(_GOLD_FILE, dtype=str, keep_default_na=False)
        hit = g.loc[g["mention_uid"] == uid, "gold_cui"]
        return str(hit.iloc[0]) if len(hit) else None
    except Exception as exc:
        logger.warning("gold lookup failed for %s: %s", uid, exc)
        return None


def _read_context(folder: Path, doc_id: str) -> str | None:
    """Read the context text for doc_id, never leaving ``folder``."""
    root = folder.resolve()
    # Try <doc_id>.txt, then <doc_id> exactly, then any extension
    try:
        globbed = list(folder.glob(f"{glob.escape(doc_id)}.*"))
    except (NotImplementedError, ValueError, OSError):
        globbed = []  # e.g. absolute doc_id: not a valid relative pattern
    for candidate in [folder / f"{doc_id}.txt", folder / doc_id, *globbed]:
        try:
            resolved = candidate.resolve()
            if resolved.is_relative_to(root) and resolved.is_file():
                return resolved.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
    return None


@app.get("/api/sessions/{name}/rows/{idx}")
@_caller_limited
def get_row(name: str, idx: int, user=Depends(session_access)):
    cfg = _load_cfg(name)
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if idx < 0 or idx >= len(df):
        raise HTTPException(404, "Row index out of range")
    out_df = load_output(_out(name, user), df, [k.name for k in cfg.kbs],
                         same_word=_same_word_on(cfg), suggestion=_suggestion_cols_on(cfg))
    row = df.iloc[idx].fillna("").to_dict()

    context_text: str | None = None
    entity_span: str | None = None
    if cfg.context_folder and cfg.doc_id_col:
        try:
            doc_id = str(row.get(cfg.doc_id_col, "")).strip()
            if doc_id:
                context_text = _read_context(Path(cfg.context_folder), doc_id)
        except Exception as exc:
            logger.warning("Context lookup failed for row %d: %s", idx, exc)
    if cfg.span_col:
        entity_span = str(row.get(cfg.span_col, "") or "")

    # DEBUG ONLY — the gold answer. Never included unless the session explicitly
    # asks. It comes from the session's gold column when it has one; otherwise an
    # admin session falls back to the separate study gold file. A self-service
    # session never reads that file (it is the study's answers, and its mention ids
    # are guessable). Rows saved while it is on are stamped as contaminated.
    debug_gold: str | None = None
    debug_gold_info: list[dict] = []
    if cfg.debug_show_gold:
        if cfg.gold_col:
            debug_gold = str(row.get(cfg.gold_col, "") or "").strip()
        elif not auth_enabled() or userdb.owner_of(name) is None:
            debug_gold = _lookup_gold(str(row.get("mention_uid", "")).strip())
        if debug_gold and cfg.kbs:
            gold_kb = cfg.kbs[0]

            gold_policy = policy_for(name)

            def _kb_entity(cid: str):
                try:
                    return fetch_entity(gold_kb, cid, **_strict_kw(gold_policy))
                except Exception as e:
                    # a self-service owner gets no library or server text (see _test_error)
                    raise RuntimeError(_call_error(
                        e, user, gold_policy, "The search server could not look this up.",
                        str(e))) from None

            # a bounded number of lookups, whatever the file holds in the cell
            shown_ids = "|".join(debug_gold.split("|")[:MAX_GOLD_IDS])
            debug_gold_info = build_gold_report(shown_ids, _kb_entity)

    # Document-level progress: how many mentions in THIS document are annotated.
    doc_progress: dict[str, Any] | None = None
    if cfg.doc_id_col:
        doc_id = str(row.get(cfg.doc_id_col, "")).strip()
        if doc_id:
            kb_names = [k.name for k in cfg.kbs]
            same_doc = df.index[df[cfg.doc_id_col].astype(str).str.strip() == doc_id].tolist()
            done = sum(
                1 for i in same_doc
                if kb_names and all(str(out_df.at[i, kb] or "").strip() for kb in kb_names)
            )
            # 1-based position of this mention within its document
            position = same_doc.index(idx) + 1 if idx in same_doc else None
            doc_progress = {
                "doc_id": doc_id,
                "total": len(same_doc),   # pre-known number of entities in the document
                "done": done,
                "position": position,
                "row_indices": same_doc,
            }

    # Per-decision feedback already recorded for this row (None = not yet, or
    # the session does not collect feedback). The UI prompts only when None.
    feedback: dict[str, str] | None = None
    if cfg.collect_feedback and HINT_COL in out_df.columns:
        hint = str(out_df.at[idx, HINT_COL] or "")
        if hint:
            feedback = {"hint": hint, "confidence": str(out_df.at[idx, CONFIDENCE_COL] or "")}

    sugs = session_suggestions(name, cfg, df)
    suggestion = suggestion_payload(
        sugs.get(idx), unsure_cut(sugs, cfg.check_unsure_quantile), cfg)
    if suggestion is not None and suggestion["near_tie"]:
        suggestion["ai"] = near_tie.ai_info(
            name, idx, suggestion["id"], near_tie.AiAnswerStore(ai_answers_path(name)))

    return {
        "idx": idx,
        "total": len(df),
        "label": row.get(cfg.label_column, ""),
        "label_column": cfg.label_column,
        # the gold column is never shown as an info column, whatever the config lists
        "info": {c: row.get(c, "") for c in cfg.info_columns if c != cfg.gold_col},
        "annotations": {kb.name: str(out_df.at[idx, kb.name] or "") for kb in cfg.kbs},
        "context_text": context_text,
        "entity_span": entity_span,
        "doc_progress": doc_progress,
        "debug_gold": debug_gold,   # None unless the session enables debug_show_gold
        "debug_gold_info": debug_gold_info,
        "feedback": feedback,
        "review": review_payload(out_df, idx) if cfg.review_mode else None,
        # Mode C auto rows: shown read-only, never saved by the human.
        "ai_accepted": _ai_accepted(cfg, out_df, idx),
        "suggestion": suggestion,
    }


class ShownCandidate(BaseModel):
    id: Cell
    score: float | None = None


ShownCandidates = Annotated[list[ShownCandidate], Field(max_length=200)]


def _shown(candidates: list[ShownCandidate] | None) -> list[tuple[str, float | None]] | None:
    return None if candidates is None else [(c.id, c.score) for c in candidates]


class BatchUpdate(BaseModel):
    idx: int
    annotations: dict[str, Cell]
    llm_used: Cell | None = None
    # Study sessions: the search results Auto-match chose from (``retrieved`` of /graph/optimize).
    candidates: ShownCandidates | None = None


class BatchAnnotateRequest(BaseModel):
    updates: list[BatchUpdate]


# NOTE: this literal route MUST be declared before "/rows/{idx}" — otherwise
# FastAPI matches "/rows/batch" against the parameterised route (idx="batch")
# and 422s on the int-parse.
@app.post("/api/sessions/{name}/rows/batch")
def save_rows_batch(name: str, req: BatchAnnotateRequest, user=Depends(annotator_access)):
    """Apply many row updates in ONE atomic write (used by Auto-match)."""
    cfg = _load_cfg(name)
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    out_path = _out(name, user)
    who = _who(cfg, user)
    n = len(df)
    kb_names = [k.name for k in cfg.kbs]
    if user is not None:               # auth mode: the whole batch is checked first
        for u in req.updates:
            _check_annotations(u.annotations, kb_names)
    with _WRITE_LOCK, metrics.timer("write.batch", name, rows=len(req.updates)), \
            _decision_log(user) as tx:
        out_df = _init_layer(cfg, out_path, df, who)
        for u in req.updates:
            if u.idx < 0 or u.idx >= n or _ai_accepted(cfg, out_df, u.idx):
                continue
            if tx:
                after, before = _row_states(out_df, u.idx, kb_names, u.annotations)
                tx.add(name, u.idx, user.id, "auto_match", "batch", after, before,
                       llm_used=u.llm_used)
            out_df.at[u.idx, ANNOTATOR_COL] = who
            if u.llm_used is not None:
                out_df.at[u.idx, LLM_COL] = u.llm_used
            for kb, val in u.annotations.items():
                out_df.at[u.idx, kb] = val
            _stamp_script(cfg, out_df, u.idx, "auto_match", _shown(u.candidates))
        save_output(out_path, out_df)   # single write
    return {"ok": True, "written": len(req.updates)}


class AnnotateRequest(BaseModel):
    annotations: dict[str, Cell]
    llm_used: Cell | None = None     # e.g. "openai/gpt-4o" when the LLM pick was accepted
    # Pilot-study signals. The UI reports what it observed; the method label is
    # derived server-side (eltool.provenance) and the condition comes from the
    # session config, so neither can be mislabelled by the client.
    elapsed_ms: int | None = None       # time on the row, ms
    selected_rank: int | None = None    # 1-based rank of the committed candidate
    top1_id: Cell | None = None         # what retrieval ranked first
    user_interacted: bool = False       # annotator touched the UI before commit
    manual_entry: bool = False          # id typed by hand rather than picked
    trigger: Literal["next", "prev", "countdown", "document_view", "document_check"] | None = None
    candidates: ShownCandidates | None = None   # the list on screen; None = not reported
    search_ms: int | None = None        # wait until that list arrived
    search_failed: bool | None = None
    away_ms: int | None = None          # page hidden or not in focus during the row
    document_view_ms: int | None = None
    panels: list[str] | None = None     # UI panels opened on the row (feedback sessions)
    # What the LLM banner showed (C4). None = nothing shown (cache miss / error).
    llm_id: Cell | None = None
    llm_confidence: float | None = None
    # Set by the Auto-annotate modal's bulk save: the values came from a script,
    # so the decision log records actor "auto_annotate" and the row does not count
    # as a human decision. The flag can only lower trust (a human save that claims
    # to be a script is merely left out of agreement), so the client may set it.
    auto: bool = False
    # Annotation flow v2. fill_same_word: copy this pick to the other mentions of
    # the same word in the document (the server decides which rows may be written).
    # split: a person's save of a filled row even when the value is unchanged.
    # preselected_id / ai_status_shown: what the screen showed (Task 4). The new
    # view always sends preselected_id (a string, "" when nothing was pre-selected);
    # the old view never does, and shows neither the suggestion nor the AI answer.
    fill_same_word: bool = False
    split: bool = False
    preselected_id: Cell | None = None
    ai_status_shown: str | None = None


def _same_word_on(cfg) -> bool:
    """Same-word filling is available: setting not off and a document column exists."""
    return cfg.same_word_fill != "off" and bool(cfg.doc_id_col)


def _records_llm(cfg) -> bool:
    """Study sessions that show the LLM's pick record what was shown (C4)."""
    return bool(cfg.study_condition and cfg.enable_llm_rerank)


def _records_study(cfg) -> bool:
    """Annotation study sessions record who decided and what was shown (STUDY_COLS). Review
    sessions (mode C) have their own routes and columns, also when they name a condition."""
    return bool(cfg.study_condition and not cfg.review_mode)


def _records_provenance(cfg) -> bool:
    """Study sessions and review-mode (mode C) sessions log per-row provenance;
    review sessions need human time and method to measure the queue."""
    return bool(cfg.study_condition or cfg.review_mode)


def _suggestion_cols_on(cfg) -> bool:
    """The four suggestion columns exist: a prepared file and a recording session."""
    return bool(cfg.suggestions_file) and _records_provenance(cfg)


def _init_layer(cfg, out_path: Path, df: pd.DataFrame, who: str) -> pd.DataFrame:
    """``init_output`` with the optional columns this session records. Hold the write lock."""
    return init_output(out_path, df, [k.name for k in cfg.kbs], who,
                       provenance=_records_provenance(cfg), feedback=cfg.collect_feedback,
                       llm=_records_llm(cfg), same_word=_same_word_on(cfg),
                       suggestion=_suggestion_cols_on(cfg), study=_records_study(cfg))


def _stamp_script(cfg, out_df: pd.DataFrame, idx: int, method: str, candidates=None) -> None:
    """Study sessions: a program, not the annotator, just set row ``idx`` of ``out_df``."""
    if _records_study(cfg):
        stamp_script(out_df, idx, method=method, condition=cfg.study_condition,
                     value="|".join(v for k in sorted(k.name for k in cfg.kbs)
                                    if (v := str(out_df.at[idx, k] or ""))),
                     candidates=candidates, debug_gold=cfg.debug_show_gold)


def _ai_accepted(cfg, out_df: pd.DataFrame, idx: int) -> bool:
    """Mode C: the AI accepted this row on its own; it is not the human's to edit."""
    if not cfg.review_mode or ROUTE_COL not in out_df.columns or "_method" not in out_df.columns:
        return False
    return (str(out_df.at[idx, ROUTE_COL] or "") == "auto"
            and str(out_df.at[idx, "_method"] or "") == "llm_auto")


AI_ACCEPTED_MSG = "This row was accepted by the AI and is not in the review queue"


_AI_WRITTEN_COLS = ("_llm_id", "_llm_confidence", "_llm_level", "_llm_label",
                    "_top1_id", "_rationale", "_route")


# The AI answer's state when the mention opened, or ready_late: not ready then,
# but shown on screen before the save.
_AI_STATUSES = ("none", "pending", "ready", "unavailable", "ready_late")
_AI_SHOWN = ("ready", "ready_late")     # saved states in which the answer was shown


def _provenance_for(cfg, req: AnnotateRequest, out_df: pd.DataFrame, idx: int, sug=None,
                    ai_final: str | None = None, ai_pick: str = "") -> dict[str, str] | None:
    """Build the provenance row for a human save in a study or review session (None for
    ordinary ones). ``out_df`` is the layer before this save."""
    if not _records_provenance(cfg):
        return None
    selected = "|".join(req.annotations[k] for k in sorted(req.annotations))
    cell = lambda v: "" if v is None else str(int(v) if isinstance(v, bool) else v)  # noqa: E731
    # the screen's pre-selected pick is the reference only if the server knows it
    known = {x for x in ((sug.suggested_id if sug else ""), ai_final or "",
                         req.top1_id or "") if x}
    pre = str(req.preselected_id or "")
    reference = pre if pre and pre in known else (req.top1_id or "")
    method = classify_method(
        selected=selected,
        top1_id=req.top1_id or "",
        user_interacted=req.user_interacted,
        manual_entry=req.manual_entry,
        reference_id=reference,
        trigger=req.trigger or "",
        auto_match_id=str(out_df.at[idx, AUTO_MATCH_COL] or "") if AUTO_MATCH_COL in out_df else "",
        decided=human_decided(out_df, idx),
    )
    return {
        "_method": method,
        "_last_method": method,
        **({
            "_suggested_id": sug.suggested_id if sug else "",
            "_suggestion_source": sug.source if sug else "",
            "_ai_status": (req.ai_status_shown
                           if req.ai_status_shown in _AI_STATUSES else ""),
            "_ai_pick": ai_pick or "",
        } if _suggestion_cols_on(cfg) else {}),
        "_elapsed_ms": cell(req.elapsed_ms),
        "_selected_rank": cell(req.selected_rank),
        "_top1_id": req.top1_id or "",
        "_condition": cfg.study_condition or "REVIEW",
        "_debug_gold_shown": "1" if cfg.debug_show_gold else "0",
        "_trigger": req.trigger or "",
        "_first_id": selected,
        "_first_saved_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "_candidates": format_candidates(_shown(req.candidates)),
        "_search_ms": cell(req.search_ms),
        "_search_failed": cell(req.search_failed),
        "_away_ms": cell(req.away_ms),
        "_docview_ms": cell(req.document_view_ms),
        **({
            "_llm_id": req.llm_id or "",
            "_llm_confidence": cell(req.llm_confidence),
        } if _records_llm(cfg) else {}),
    }


@app.post("/api/sessions/{name}/rows/{idx}")
def save_row(name: str, idx: int, req: AnnotateRequest, user=Depends(annotator_access)):
    cfg = _load_cfg(name)
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if not 0 <= idx < len(df):
        raise HTTPException(404, "Row index out of range")
    if user is not None:
        _check_annotations(req.annotations, [k.name for k in cfg.kbs])
    out_path = _out(name, user)
    who = _who(cfg, user)
    sug = session_suggestions(name, cfg, df).get(idx) if _suggestion_cols_on(cfg) else None
    if sug is not None and (req.preselected_id is None
                            or suggestion_payload(sug, None, cfg) is None):
        # not shown to the person (C1, auto-select off, or the old view, which never
        # sends preselected_id), so not recorded and not a reference; no _ai_pick either
        sug = None
    answer = (near_tie.AiAnswerStore(ai_answers_path(name)).get(idx)
              if sug is not None else None)
    if answer is not None and answer.status != "ready":
        answer = None     # only a stored pick is recorded, and only it is a reference
    ai_final = near_tie.final_pick(sug.suggested_id, answer.ai_pick) if answer else None
    ai_pick = answer.ai_pick if answer else ""
    script = req.auto and _records_study(cfg)   # a program's pick, stamped as one below
    panels = fb.format_panels(req.panels) if cfg.collect_feedback and not script else None
    with _WRITE_LOCK, _decision_log(user) as tx:   # atomic read-modify-write
        out_df = _init_layer(cfg, out_path, df, who)
        if _ai_accepted(cfg, out_df, idx):
            raise HTTPException(409, AI_ACCEPTED_MSG)
        filled_col = FILLED_FROM_COL in out_df.columns
        was_filled = filled_col and bool(str(out_df.at[idx, FILLED_FROM_COL] or "").strip())
        if was_filled and not req.split and all(
                str(out_df.at[idx, kb] or "").strip() == str(val or "").strip()
                for kb, val in req.annotations.items() if kb in out_df.columns):
            return {"ok": True, "filled": [], "unchanged": True}   # a fill stands: no write, no log
        provenance = None if script else _provenance_for(
            cfg, req, out_df, idx, sug=sug, ai_final=ai_final, ai_pick=ai_pick)
        if cfg.review_mode and provenance:
            # Mode C: the pre-annotation pass wrote these; the human's first save
            # must not replace them with the client's (usually empty) values.
            for col in _AI_WRITTEN_COLS:
                if col in provenance and col in out_df.columns \
                        and str(out_df.at[idx, col] or "").strip():
                    del provenance[col]
        if tx:
            prov = provenance or {}
            after, before = _row_states(out_df, idx, [k.name for k in cfg.kbs],
                                        req.annotations)
            actor, action = ("auto_annotate", "auto") if req.auto else ("human", "save")
            tx.add(name, idx, user.id, actor, action, after, before, llm_used=req.llm_used,
                   method=prov.get("_method", ""),
                   elapsed_ms=_int_or_none(prov.get("_elapsed_ms")),
                   selected_rank=_int_or_none(prov.get("_selected_rank")),
                   revision=next_revision(out_df, idx, provenance))
        if was_filled:
            # A person decided this row now. Cleared before write_row, so the value
            # and the cleared flag land in one write (no crash window).
            out_df.at[idx, FILLED_FROM_COL] = ""
        if script:
            for kb, val in req.annotations.items():
                out_df.at[idx, kb] = val
            _stamp_script(cfg, out_df, idx, "auto_annotate", _shown(req.candidates))
        write_row(out_path, out_df, idx, who, req.annotations,
                  llm_used=req.llm_used, provenance=provenance, panels=panels)
        filled: list[int] = []
        if req.fill_same_word and _same_word_on(cfg) and len(cfg.kbs) == 1:
            kb = cfg.kbs[0].name
            head_map = same_word.heads(df, cfg.doc_id_col, cfg.label_column)
            if head_map.get(idx) == idx and str(out_df.at[idx, kb] or "").strip():
                value = str(out_df.at[idx, kb])
                filled = same_word.fill_targets(
                    out_df, same_word.repeats(head_map, idx), kb)
                for r in filled:
                    if tx:
                        before = _layer_values(out_df, r, [kb])
                        tx.add(name, r, user.id, "auto_annotate", "batch",
                               {kb: value}, before, method="same_word")
                    out_df.at[r, kb] = value
                    out_df.at[r, FILLED_FROM_COL] = str(idx)
                    out_df.at[r, ANNOTATOR_COL] = who
                    if "_condition" in out_df.columns and cfg.study_condition:
                        out_df.at[r, "_condition"] = cfg.study_condition
                    if LAST_METHOD_COL in out_df.columns:     # study sessions
                        out_df.at[r, LAST_METHOD_COL] = "same_word"
                    if "_debug_gold_shown" in out_df.columns:  # the copy saw what the head saw
                        out_df.at[r, "_debug_gold_shown"] = "1" if cfg.debug_show_gold else "0"
        if filled:
            save_output(out_path, out_df)           # one write for all fills
    return {"ok": True, "filled": filled}


# ── per-decision feedback (Annotation Guide Sec. 8) ─────────────────────────────

@app.get("/api/feedback/options")
def feedback_options(ai: bool = False):
    return fb.options(include_ai=ai)


def _ai_answer_ready(name: str, idx: int, out_path: Path) -> bool:
    """True when the AI's answer for this row was ready: stored by the session,
    or recorded as shown (ready or ready_late) in this person's saved layer."""
    stored = near_tie.AiAnswerStore(ai_answers_path(name)).all().get(idx)
    if stored is not None and stored.status == "ready":
        return True
    if out_path.exists():
        try:
            layer = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        except Exception:
            return False
        if "_ai_status" in layer.columns and 0 <= idx < len(layer):
            return layer.at[idx, "_ai_status"] in _AI_SHOWN
    return False


class FeedbackRequest(BaseModel):
    hint: str
    confidence: str


@app.post("/api/sessions/{name}/rows/{idx}/feedback")
def save_feedback(name: str, idx: int, req: FeedbackRequest, user=Depends(annotator_access)):
    """Hint + confidence for a row that has already been saved. Recorded after
    the save so it never counts toward the measured decision time."""
    cfg = _load_cfg(name)
    if not cfg.collect_feedback:
        raise HTTPException(400, "This session does not collect feedback.")
    ai_ok = (req.hint == fb.AI_SUGGESTION[0] and cfg.near_tie_llm
             and _ai_answer_ready(name, idx, _out(name, user)))
    if req.hint not in fb.hint_codes(include_ai=cfg.enable_llm_rerank) and not ai_ok:
        raise HTTPException(422, f"Unknown hint: {req.hint}")
    if req.confidence not in fb.CONFIDENCE_CODES:
        raise HTTPException(422, f"Unknown confidence: {req.confidence}")
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if idx < 0 or idx >= len(df):
        raise HTTPException(404, "Row index out of range")
    out_path = _out(name, user)
    kb_names = [k.name for k in cfg.kbs]
    with _WRITE_LOCK, _decision_log(user) as tx:
        out_df = init_output(out_path, df, kb_names, _who(cfg, user),
                             provenance=_records_provenance(cfg), feedback=True,
                             llm=_records_llm(cfg))
        if not all(str(out_df.at[idx, kb] or "").strip() for kb in kb_names):
            raise HTTPException(409, "Save the annotation before recording feedback.")
        if tx:
            tx.add(name, idx, user.id, "human", "feedback", {}, {})
        write_feedback(out_path, out_df, idx, req.hint, req.confidence)
    return {"ok": True}


class ReflectionRequest(BaseModel):
    ranking: list[str]      # every hint code, most useful first
    comment: Cell = ""


@app.get("/api/sessions/{name}/reflection")
def get_reflection(name: str, user=Depends(session_access)):
    _load_cfg(name)
    path = reflection_path(name, user.id if user else None)
    return json.loads(path.read_text()) if path.exists() else None


@app.put("/api/sessions/{name}/reflection")
def save_reflection(name: str, req: ReflectionRequest, user=Depends(annotator_access)):
    """End-of-session reflection: hint types ranked by usefulness, plus a
    short comment on what helped or misled."""
    cfg = _load_cfg(name)
    if not cfg.collect_feedback:
        raise HTTPException(400, "This session does not collect feedback.")
    # enable_llm_rerank: the ten codes, as before. near_tie_llm alone: the new view
    # ranks ten and the old view (unchanged, keyed on enable_llm_rerank) nine, so
    # either is accepted. Neither: nine.
    try:
        if cfg.near_tie_llm and not cfg.enable_llm_rerank:
            try:
                fb.validate_reflection_ranking(req.ranking, include_ai=True)
            except ValueError:
                fb.validate_reflection_ranking(req.ranking, include_ai=False)
        else:
            fb.validate_reflection_ranking(req.ranking, include_ai=cfg.enable_llm_rerank)
    except ValueError as e:
        raise HTTPException(422, str(e))
    record = {
        "session_name": name,
        "annotator": _who(cfg, user),
        "study_condition": cfg.study_condition,
        "ranking": req.ranking,
        "comment": req.comment.strip(),
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    reflection_path(name, user.id if user else None).write_text(json.dumps(record, indent=2))
    return record


# ── candidates ────────────────────────────────────────────────────────────────

def _serialize_candidates(cands):
    return [
        {"id": c.id, "label": c.label, "score": c.score,
         "matched_alias": c.matched_alias, "aliases": c.aliases,
         "semantic_groups": c.semantic_groups, "semantic_types": c.semantic_types,
         "definition": c.definition}
        for c in cands
    ]


def _derived_url(base: str, suffix: str) -> str:
    """Append /dense or /lexical to the configured endpoint URL."""
    return base.rstrip("/") + suffix


@functools.lru_cache(maxsize=256)
def _abbreviations(text: str) -> dict[str, str]:
    return find_abbreviations(text)


def _search_args(cfg: SessionConfig, kb_cfg: KBConfig, label: str, row) -> tuple[str, dict[str, str]]:
    """What to search for a mention: ``(query text, extra KBClient.query arguments)``.

    ``row`` is the mention's input row. Its document gives the long form of an
    abbreviation and its type column the type, when the KB's settings ask for them.
    """
    query, extra = label, {}
    if kb_cfg.search_in_type and cfg.entity_type_col:
        entity_type = str(row.get(cfg.entity_type_col, "") or "").strip()
        if entity_type:
            extra["entity_type"] = entity_type
    if kb_cfg.expand_abbreviations and cfg.context_folder and cfg.doc_id_col:
        doc_id = str(row.get(cfg.doc_id_col, "") or "").strip()
        text = _read_context(Path(cfg.context_folder), doc_id) if doc_id else None
        long_form = expand_mention(label, _abbreviations(text)) if text else None
        if long_form and len(long_form) <= MAX_LABEL_CHARS:
            query = long_form
    return query, extra


_entity_url = entity_url


def _pick_best(dense: list, lexical: list, entity_type: str, threshold: float):
    """Mirror the frontend pickBest logic: dedup by id, sort by score,
    then within tie-threshold prefer a candidate whose semantic_groups
    contains the entity_type string."""
    all_cands = [*dense, *lexical]
    if not all_cands:
        return None
    by_id: dict = {}
    for c in all_cands:
        prev = by_id.get(c.id)
        if not prev or (c.score or 0) > (prev.score or 0):
            by_id[c.id] = c
    pool = sorted(by_id.values(), key=lambda c: c.score or 0, reverse=True)
    top_score = pool[0].score or 0
    tied = [c for c in pool if top_score - (c.score or 0) <= threshold]
    if entity_type:
        groups = [g.strip() for g in (pool[0].semantic_groups or "").replace(",", "|").split("|")]
        match = next(
            (c for c in tied if entity_type in
             [g.strip() for g in (c.semantic_groups or "").replace(",", "|").split("|")]),
            None,
        )
        if match:
            return match
    return pool[0]


@app.get("/api/sessions/{name}/kb/{kb_name}/entity/{entity_id:path}")
@_caller_limited
def lookup_entity(name: str, kb_name: str, entity_id: str, user=Depends(session_access)):
    """Resolve a manually typed id against the KB index.

    Returns {found: false} rather than an HTTP error when the index simply does
    not contain the id — that is a normal, informative answer for the annotator
    (on MedMentions ~40% of gold concepts are not indexed at all), not a fault.
    """
    cfg = _load_cfg(name)
    kb = next((k for k in cfg.kbs if k.name == kb_name), None)
    if kb is None:
        raise HTTPException(404, f"No KB named '{kb_name}' in this session")

    eid = (entity_id or "").strip()
    if not eid:
        raise HTTPException(400, "Empty entity id")

    policy = policy_for(name)
    try:
        ent = fetch_entity(kb, eid, **_strict_kw(policy))
    except limits.LimitExceeded as exc:
        raise HTTPException(429, str(exc))
    except UnsafeURLError as exc:
        raise HTTPException(400, str(exc))
    except requests.RequestException as exc:
        raise HTTPException(502, _call_error(exc, user, policy, GENERIC_KB_CALL_ERROR,
                                             f"KB unreachable: {exc}"))
    except ValueError as exc:
        raise HTTPException(502, _call_error(exc, user, policy, GENERIC_KB_CALL_ERROR,
                                             f"KB error: {exc}"))

    if ent is None:
        return {"found": False, "id": eid,
                "message": f"'{eid}' is not in the {kb_name} index."}

    aliases = ent.get("all_aliases") or ent.get("aliases") or []
    return {
        "found": True,
        "id": ent.get("entity_id", eid),
        "label": (ent.get("primary_alias") or (aliases[0] if aliases else eid)),
        "aliases": aliases,
        "semantic_groups": ent.get("semantic_groups") or "",
        "semantic_types": ent.get("semantic_types") or "",
        "definition": ent.get("definition") or "",
    }


# ── auto-annotate ─────────────────────────────────────────────────────────────

def _require_unchanged(name: str, cfg: SessionConfig) -> None:
    """Called under the write lock after work done outside it: the session must
    still exist (404) with the same settings (409), or nothing is written."""
    if _load_cfg(name) != cfg:
        raise HTTPException(409, "This session's settings changed while this was running; "
                                 "nothing more was written. Run it again.")


@app.post("/api/sessions/{name}/auto-annotate")
@_caller_limited
def auto_annotate_session(name: str, skip_annotated: bool = True,
                          user=Depends(annotator_access)):
    """Automatically pick and save the best candidate for every unannotated row."""
    cfg = _load_cfg(name)
    pkw = _strict_kw(policy_for(name))
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    kb_names = [k.name for k in cfg.kbs]
    out_path = _out(name, user)
    who = _who(cfg, user)
    with _WRITE_LOCK:
        out_df = init_output(out_path, df, kb_names, who)

    threshold = float(cfg.score_tie_threshold or 0.02)
    entity_type_col = cfg.entity_type_col

    annotated_count = 0
    skipped_count = 0

    for idx in range(len(df)):
        row = df.iloc[idx].fillna("").to_dict()
        all_done = all(str(out_df.at[idx, kb] or "").strip() for kb in kb_names)
        if skip_annotated and all_done:
            skipped_count += 1
            continue

        label = str(row.get(cfg.label_column, "")).strip()
        if not label:
            continue

        entity_type = str(row.get(entity_type_col, "")).strip() if entity_type_col else ""

        new_annotations: dict[str, str] = {}
        shown = None                  # the first KB's dense list, as the annotator would see it
        for kb_cfg in cfg.kbs:
            existing = str(out_df.at[idx, kb_cfg.name] or "").strip()
            if skip_annotated and existing:
                new_annotations[kb_cfg.name] = existing
                continue

            dense_cands, lexical_cands = [], []
            query, extra = _search_args(cfg, kb_cfg, label, row)
            if kb_cfg.enable_dense:
                try:
                    d_cfg = KBConfig(**{**kb_cfg.model_dump(),
                                        "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/dense")})
                    dense_cands = KBClient(d_cfg, **pkw).query(query, **extra)
                except limits.LimitExceeded as e:
                    raise HTTPException(429, str(e))      # no per-row error channel
                except Exception as e:
                    logger.warning("Dense search failed KB '%s' row %d: %s", kb_cfg.name, idx, e)
            if kb_cfg.enable_lexical:
                try:
                    l_cfg = KBConfig(**{**kb_cfg.model_dump(),
                                        "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/lexical")})
                    lexical_cands = KBClient(l_cfg, **pkw).query(query)
                except limits.LimitExceeded as e:
                    raise HTTPException(429, str(e))
                except Exception as e:
                    logger.warning("Lexical search failed KB '%s' row %d: %s", kb_cfg.name, idx, e)

            if kb_cfg is cfg.kbs[0]:
                shown = [(c.id, c.score) for c in dense_cands]
            best = _pick_best(dense_cands, lexical_cands, entity_type, threshold)
            if best:
                new_annotations[kb_cfg.name] = best.id

        if new_annotations:
            # KB calls above run unlocked; the write re-reads the layer under the
            # lock so a save made meanwhile is neither clobbered nor overwritten:
            # only KBs still blank are written, and a row filled meanwhile is skipped
            # (no write, no log entry, so a human decision stays human).
            with _WRITE_LOCK, _decision_log(user) as tx:
                _require_unchanged(name, cfg)
                out_df = _init_layer(cfg, out_path, df, who)
                now_done = all(str(out_df.at[idx, kb] or "").strip() for kb in kb_names)
                if skip_annotated:
                    new_annotations = {kb: val for kb, val in new_annotations.items()
                                       if not str(out_df.at[idx, kb] or "").strip()}
                if skip_annotated and now_done:
                    skipped_count += 1
                    continue
                if not new_annotations:
                    continue
                if tx:
                    after, before = _row_states(out_df, idx, kb_names, new_annotations)
                    tx.add(name, idx, user.id, "auto_annotate", "auto", after, before)
                for kb, val in new_annotations.items():
                    out_df.at[idx, kb] = val
                _stamp_script(cfg, out_df, idx, "auto_annotate", shown)
                write_row(out_path, out_df, idx, who, new_annotations)
            annotated_count += 1

    return {"annotated": annotated_count, "skipped": skipped_count, "total": len(df)}


# Reranker instances are reused across requests (keeps the Anthropic client +
# prompt cache warm). Keyed by every constructor argument; least recently used
# first (a dict keeps insertion order: a hit is moved to the end), at most
# RERANKER_CACHE_SIZE of them (an evicted one's client is closed).
RERANKER_CACHE_SIZE = 64
_RERANKERS: dict[tuple, LLMReranker] = {}
_RERANKERS_LOCK = threading.Lock()


def _get_reranker(model: str, top_n: int, prompt: str | None, api_key: str | None,
                  provider: str = "anthropic", base_url: str | None = None,
                  cache_only: bool = False, policy: OutboundPolicy = ADMIN) -> LLMReranker:
    if base_url and (hosted_mode() or policy.strict):
        # Same outbound guard as KB URLs; a blocked URL degrades like any
        # other re-rank failure instead of a 500.
        try:
            check_outbound_url(base_url, strict=policy.strict)  # kept as typed: the key rule compares it
        except UnsafeURLError as e:
            raise LLMRerankError(f"llm_base_url: {e}", public=True) from e
    allow_server_key = not policy.strict     # self-service: the session's own key only
    # the policy is in the key: a self-service reranker counts its calls against
    # its own owner, and is never an admin one
    key = (provider, base_url or "", model, top_n, prompt or "", api_key or "", cache_only,
           allow_server_key, policy)
    evicted: list[LLMReranker] = []
    with _RERANKERS_LOCK:
        reranker = _RERANKERS.pop(key, None)
        if reranker is not None:
            _RERANKERS[key] = reranker          # now the most recently used
        else:
            reranker = LLMReranker(
                model=model, top_n=top_n, system_prompt=prompt, api_key=api_key or None,
                provider=provider, base_url=base_url or None, cache_only=cache_only,
                allow_server_key=allow_server_key, policy=policy,
            )
            _RERANKERS[key] = reranker
            while len(_RERANKERS) > RERANKER_CACHE_SIZE:
                evicted.append(_RERANKERS.pop(next(iter(_RERANKERS))))
    for old in evicted:
        try:
            old.close()
        except Exception:  # pragma: no cover
            pass
    return reranker


def _fuse_candidates(dense, lexical):
    """Merge dense + lexical, dedup by id (keep highest score), sorted by score desc."""
    by_id: dict[str, Any] = {}
    for c in [*dense, *lexical]:
        prev = by_id.get(c.id)
        if prev is None or (c.score or 0) > (prev.score or 0):
            by_id[c.id] = c
    return sorted(by_id.values(), key=lambda c: c.score or 0, reverse=True)


class CandidateRequest(BaseModel):
    label: str = Field(max_length=MAX_LABEL_CHARS)
    kb_name: str
    enable_dense: bool = True
    enable_lexical: bool = True
    context: str | None = Field(default=None, max_length=MAX_CONTEXT_CHARS)
    # The mention's row, so its type and document can be used in the search.
    row_idx: int | None = None


@app.post("/api/sessions/{name}/candidates")
@_caller_limited
def get_candidates(name: str, req: CandidateRequest, user=Depends(session_access)):
  _require_session_name(name)
  with metrics.timer("candidates", name, kb=req.kb_name, mlen=len(req.label or "")):
    cfg = _load_cfg(name)
    policy = policy_for(name)
    pkw = _strict_kw(policy)
    kb_cfg = next((k for k in cfg.kbs if k.name == req.kb_name), None)
    if not kb_cfg:
        raise HTTPException(404, f"KB '{req.kb_name}' not found")
    query, extra = req.label, {}
    if req.row_idx is not None and (kb_cfg.search_in_type or kb_cfg.expand_abbreviations):
        df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
        if not 0 <= req.row_idx < len(df):
            raise HTTPException(404, "Row index out of range")
        query, extra = _search_args(cfg, kb_cfg, req.label, df.iloc[req.row_idx])
    dense_cands, lexical_cands = [], []
    # Swallowed retrieval failures, so callers (AI runners) can tell "KB down"
    # from "nothing retrieved". None = disabled or succeeded.
    retrieval_errors: dict[str, str | None] = {"dense": None, "lexical": None}
    # Set when the outbound URL guard blocks this KB, so the annotator sees why
    # there are no candidates (the message names the host, never headers).
    # A blocked KB is a retrieval failure too, so it is also in retrieval_errors.
    kb_error: str | None = None

    if req.enable_dense:
        try:
            dense_cfg = KBConfig(**{**kb_cfg.model_dump(), "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/dense")})
            with metrics.timer("retrieval.dense", name, kb=req.kb_name):
                dense_cands = KBClient(dense_cfg, **pkw).query(query, **extra)
        except UnsafeURLError as e:
            logger.warning("Dense search blocked for KB '%s': %s", req.kb_name, e)
            kb_error = f"KB '{req.kb_name}' blocked: {e}"
            retrieval_errors["dense"] = kb_error
        except Exception as e:
            logger.warning("Dense search failed for KB '%s': %s", req.kb_name, e)
            retrieval_errors["dense"] = _call_error(e, user, policy, GENERIC_KB_CALL_ERROR,
                                                    str(e) or type(e).__name__)

    if req.enable_lexical:
        try:
            lex_cfg = KBConfig(**{**kb_cfg.model_dump(), "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/lexical")})
            with metrics.timer("retrieval.lexical", name, kb=req.kb_name):
                lexical_cands = KBClient(lex_cfg, **pkw).query(query)
        except UnsafeURLError as e:
            logger.warning("Lexical search blocked for KB '%s': %s", req.kb_name, e)
            kb_error = f"KB '{req.kb_name}' blocked: {e}"
            retrieval_errors["lexical"] = kb_error
        except Exception as e:
            msg = str(e)
            retrieval_errors["lexical"] = _call_error(e, user, policy, GENERIC_KB_CALL_ERROR,
                                                      msg or type(e).__name__)
            if "503" in msg or "lexical index not initialised" in msg.lower():
                logger.warning(
                    "Lexical search is disabled on the KB server for KB '%s' — "
                    "set lexical.enabled: true in kb/config.yaml to enable it. "
                    "Returning empty lexical results.",
                    req.kb_name,
                )
            else:
                logger.warning("Lexical search failed for KB '%s': %s", req.kb_name, e)

    # ── LLM re-ranking (RAG disambiguation over the fused candidate set) ──────
    llm: dict[str, Any] | None = None
    if cfg.enable_llm_rerank:
        fused = _fuse_candidates(dense_cands, lexical_cands)
        if fused:
            try:
                reranker = _get_reranker(
                    cfg.llm_model, cfg.llm_top_n, cfg.llm_prompt, cfg.llm_api_key,
                    provider=cfg.llm_provider, base_url=cfg.llm_base_url,
                    cache_only=cfg.llm_cache_only, **pkw,
                )
                with metrics.timer("rerank.llm", name, provider=cfg.llm_provider, model=cfg.llm_model):
                    result = reranker.rank(req.label, req.context, fused)
                llm = result.to_dict()
            except LLMRerankError as e:
                # Graceful degradation — annotator still sees retrieval results.
                logger.warning("LLM re-rank failed for KB '%s': %s", req.kb_name, e)
                llm = {"error": _call_error(e, user, policy, GENERIC_LLM_CALL_ERROR, str(e))}

    return {
        "dense_candidates":   _serialize_candidates(dense_cands),
        "lexical_candidates": _serialize_candidates(lexical_cands),
        "llm": llm,
        # the long form that was searched instead of the mention, if any
        "searched_as": query if query != req.label else None,
        "retrieval_errors": retrieval_errors,
        "error": kb_error,
    }


# ── graph neighborhood (Neo4j) ────────────────────────────────────────────────

# Graph clients are pooled per connection (session.graph, or the server
# neo4j.yaml for legacy local sessions); see eltool/graph_pool.py.
_GRAPH_POOL = GraphClientPool()


class GraphTestRequest(BaseModel):
    graph: dict[str, Any]
    session_name: str | None = None   # reuse that session's stored password if unchanged


# What a non-admin sees when a connection test fails in a way the code did not design.
GENERIC_KB_TEST_ERROR = ("Couldn't connect to your search server. "
                         "Check the address and the authorization header.")
GENERIC_GRAPH_TEST_ERROR = "Couldn't connect to your graph. Check the address, user and password."

# What a non-admin sees when a self-service session's KB, graph or LLM call fails
# while annotating, in a way the code did not design.
GENERIC_KB_CALL_ERROR = ("Your search server did not answer as expected. Check that it is "
                         "running, its address and the authorization header.")
GENERIC_GRAPH_CALL_ERROR = ("Your graph did not answer as expected. Check that it is running, "
                            "its address, user and password.")
GENERIC_LLM_CALL_ERROR = "Re-ranking with your LLM failed. Check its address, model and API key."

# KB client messages the code builds itself (no library or remote-server text in them).
_DESIGNED_KB_PREFIXES = (limits.TOO_LARGE, limits.TOO_SLOW, kb_client.CANNOT_READ,
                         "KB redirected to",
                         "Expected a list at response_path", "request_template did not render")


def _test_error(e: Exception, user: userdb.User | None, generic: str,
                what: str = "Connection test") -> str:
    """The ``error`` text of a failed connection test (or, through
    ``_call_error``, of a self-service session's failed call).

    An admin (or auth off) gets ``str(e)`` as always. Anyone else gets it only
    for the messages this code designed (address refusals, limits, "could not
    verify", the KB client's own checks, the re-ranker's own messages); any
    other exception (a library's or the remote server's text) becomes
    ``generic``, and only its type is logged."""
    if user is None or user.role == "admin":
        return str(e)
    text = str(e)
    designed = (
        isinstance(e, (UnsafeURLError, limits.LimitExceeded))
        or (isinstance(e, GraphError) and not isinstance(e, GraphDriverError))
        or (isinstance(e, LLMRerankError) and getattr(e, "public", False))
        or (isinstance(e, ValueError) and text.startswith(_DESIGNED_KB_PREFIXES))
    )
    if designed:
        return text
    logger.warning("%s failed for user %s (%s)", what, user.id, type(e).__name__)
    return generic


def _call_error(e: Exception, user: userdb.User | None, policy: OutboundPolicy,
                generic: str, shown: str) -> str:
    """The error text of a failed KB, graph or LLM call while annotating.

    A self-service session and a non-admin caller: ``_test_error`` (designed
    messages only, else ``generic``). Otherwise ``shown``, the text given today."""
    if policy.strict and user is not None and user.role != "admin":
        return _test_error(e, user, generic, what="A self-service call")
    return shown


@app.post("/api/graph/test")
def graph_test(req: GraphTestRequest, user=Depends(_may_test)):
    """Check a Neo4j connection before saving it. Never raises; returns ok/error
    (a 404, 403 or 429 only from ``_test_policy``, before anything is tried)."""
    policy = _test_policy(user, req.session_name)
    try:
        graph = fill_graph_secret(req.graph, _existing_or_none(req.session_name))
        conn = GraphConnection(**graph)
    except ValidationError as e:
        return {"ok": False, "error": _safe_validation_error(e)}
    client = None
    try:
        client = Neo4jGraphClient.from_connection(conn, **_strict_kw(policy))
        return {"ok": True, "nodes": client.ping()}
    except Exception as e:
        return {"ok": False, "error": _test_error(e, user, GENERIC_GRAPH_TEST_ERROR)}
    finally:
        if client is not None:
            client.close()


class GraphCandidateRequest(BaseModel):
    ids: list[Cell] = Field(default_factory=list, max_length=MAX_GRAPH_IDS)
    neighbor_limit: int = Field(default=25, ge=1, le=100)


@app.post("/api/sessions/{name}/graph/candidates")
@_caller_limited
def graph_candidates(name: str, req: GraphCandidateRequest, user=Depends(session_access)):
    """Individual level — how one mention's candidates connect to each other + neighbors."""
    cfg = _load_cfg(name)
    if not cfg.enable_graph:
        return {"nodes": [], "edges": [], "enabled": False}
    try:
        policy = policy_for(name)
        gc = resolve_graph_client(cfg, _GRAPH_POOL, **_strict_kw(policy))
        result = gc.candidate_graph(req.ids, req.neighbor_limit)
        return {**result.to_dict(), "enabled": True}
    except (GraphError, limits.LimitExceeded) as e:
        logger.warning("Graph candidate query failed: %s", e)
        return {"nodes": [], "edges": [], "enabled": True,
                "error": _call_error(e, user, policy, GENERIC_GRAPH_CALL_ERROR, str(e))}


class GraphDocumentRequest(BaseModel):
    cuis: list[Cell] = Field(default_factory=list, max_length=MAX_DOCUMENT_CUIS)


@app.post("/api/sessions/{name}/graph/document")
@_caller_limited
def graph_document(name: str, req: GraphDocumentRequest, user=Depends(session_access)):
    """Document level — subgraph among the accepted CUIs, with isolated-pick flags."""
    cfg = _load_cfg(name)
    if not cfg.enable_graph:
        return {"nodes": [], "edges": [], "enabled": False}
    try:
        policy = policy_for(name)
        gc = resolve_graph_client(cfg, _GRAPH_POOL, **_strict_kw(policy))
        result = gc.document_graph(req.cuis)
        return {**result.to_dict(), "enabled": True}
    except (GraphError, limits.LimitExceeded) as e:
        logger.warning("Graph document query failed: %s", e)
        return {"nodes": [], "edges": [], "enabled": True,
                "error": _call_error(e, user, policy, GENERIC_GRAPH_CALL_ERROR, str(e))}


class GraphOptimizeRequest(BaseModel):
    idx: int                     # any row of the document to optimise
    kb_name: str


def _retrieve_fused(kb_cfg: KBConfig, label: str, policy: OutboundPolicy = ADMIN,
                    entity_type: str = ""):
    """Dense + lexical candidates for a label, fused (mirrors get_candidates).

    A self-service call limit is raised (``LimitExceeded``), not swallowed:
    the callers have no per-mention error channel and answer 429."""
    pkw = _strict_kw(policy)
    dense, lexical = [], []
    if kb_cfg.enable_dense:
        try:
            dcfg = KBConfig(**{**kb_cfg.model_dump(), "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/dense")})
            dense = KBClient(dcfg, **pkw).query(label, **({"entity_type": entity_type} if entity_type else {}))
        except limits.LimitExceeded:
            raise
        except Exception as e:
            logger.warning("optimize: dense failed for %r: %s", label, e)
    if kb_cfg.enable_lexical:
        try:
            lcfg = KBConfig(**{**kb_cfg.model_dump(), "endpoint_url": _derived_url(kb_cfg.endpoint_url, "/lexical")})
            lexical = KBClient(lcfg, **pkw).query(label)
        except limits.LimitExceeded:
            raise
        except Exception as e:
            if "503" not in str(e):
                logger.warning("optimize: lexical failed for %r: %s", label, e)
    return _fuse_candidates(dense, lexical)


def _saved_pins(out_df, idxs, kb: str) -> tuple[dict[int, str], set[int]]:
    """Split a document's saved annotations into graph pins and skips.

    A saved id is the annotator's decision: it anchors the graph but is never
    moved (``fixed``). A multi-id annotation ("D010051|D001943") anchors through
    each of its ids. A saved NIL is left alone and does not anchor. Returns
    ``(fixed, saved)`` where ``saved`` holds every row Auto-match must not touch.
    """
    fixed: dict[int, str] = {}
    saved: set[int] = set()
    for i in idxs:
        existing = str(out_df.at[i, kb] or "").strip()
        if not existing:
            continue
        saved.add(int(i))
        if existing != "NIL":
            fixed[int(i)] = existing
    return fixed, saved


def _limit_as_429(fn):
    """Run a route body; a self-service call limit hit anywhere in it is 429."""
    try:
        return fn()
    except limits.LimitExceeded as e:
        raise HTTPException(429, str(e))


@app.post("/api/sessions/{name}/graph/optimize")
@_caller_limited
def graph_optimize(name: str, req: GraphOptimizeRequest, user=Depends(annotator_access)):
    """Auto-match: break retrieval ties across the document with the graph.

    Saved annotations are kept: they anchor the graph but are never returned,
    so the client cannot write a graph pick over an annotator's correction.
    A self-service call limit is 429 (no per-mention error channel).
    """
    return _limit_as_429(lambda: _graph_optimize(name, req, user))


def _graph_optimize(name: str, req: GraphOptimizeRequest, user):
    cfg = _load_cfg(name)
    if not cfg.enable_graph:
        return {"selections": {}, "enabled": False}
    if not cfg.doc_id_col:
        raise HTTPException(400, "This session has no doc_id_col configured.")
    kb_cfg = next((k for k in cfg.kbs if k.name == req.kb_name), None)
    if not kb_cfg:
        raise HTTPException(404, f"KB '{req.kb_name}' not found")

    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if req.idx < 0 or req.idx >= len(df):
        raise HTTPException(404, "Row index out of range")
    doc_id = str(df.iloc[req.idx].get(cfg.doc_id_col, "")).strip()
    same = df.index[df[cfg.doc_id_col].astype(str).str.strip() == doc_id].tolist()
    out_df = load_output(_out(name, user), df, [k.name for k in cfg.kbs])
    fixed, saved = _saved_pins(out_df, same, kb_cfg.name)
    policy = policy_for(name)
    pkw = _strict_kw(policy)

    # retrieve candidate IDs per unsaved mention (top-N, capped to the LLM/graph budget)
    top_n = max(5, cfg.llm_top_n)
    mention_candidates: list[tuple[int, list[str]]] = []
    labels: dict[int, str] = {}
    for i in same:
        label = str(df.iloc[i].get(cfg.label_column, "")).strip()
        if not label:
            continue
        labels[int(i)] = label          # saved rows too: same-text mentions must not anchor each other
        if int(i) in saved:
            continue
        query, extra = _search_args(cfg, kb_cfg, label, df.iloc[i])
        fused = _retrieve_fused(kb_cfg, query, **pkw, **extra)
        mention_candidates.append((int(i), [(c.id, c.score) for c in fused[:top_n]]))

    # Study sessions get the lists back, to store beside what Auto-match picks from them.
    shown = {"retrieved": {str(i): [{"id": c, "score": s} for c, s in cands]
                           for i, cands in mention_candidates}} if _records_study(cfg) else {}
    try:
        result = resolve_graph_client(cfg, _GRAPH_POOL, **pkw).optimize_selection(
            mention_candidates, fixed=fixed, pin_threshold=cfg.graph_pin_threshold,
            switch_margin=cfg.graph_switch_margin, labels=labels)
        result["kept_saved"] = len(saved)      # saved annotations Auto-match left untouched
        metrics.record_graph(
            name, doc=doc_id, mentions=len(mention_candidates),
            nodes=result.get("nodes_queried", 0), edges=result.get("edges_found", 0),
            query_ms=result.get("query_ms", 0.0), iterations=result.get("iterations", 0),
            changed=result.get("changed", 0),
            edges_before=result.get("edges_before", 0), edges_after=result.get("edges_after", 0),
        )
        return {**result, **shown, "enabled": True, "doc_id": doc_id, "kb_name": req.kb_name}
    except GraphError as e:
        logger.warning("Graph optimise failed: %s", e)
        return {"selections": {}, "enabled": True,
                "error": _call_error(e, user, policy, GENERIC_GRAPH_CALL_ERROR, str(e))}


@app.post("/api/sessions/{name}/graph/optimize-all")
@_caller_limited
def graph_optimize_all(name: str, skip_annotated: bool = True,
                       user=Depends(annotator_access)):
    """
    Bulk graph match — run the connection-maximising optimiser over EVERY document
    in the session and write all results in one atomic pass. Already-annotated
    mentions are pinned (kept) when skip_annotated is true. A self-service call
    limit is 429, and then nothing is written.
    """
    return _limit_as_429(lambda: _graph_optimize_all(name, skip_annotated, user))


def _graph_optimize_all(name: str, skip_annotated: bool, user):
    cfg = _load_cfg(name)
    if not cfg.enable_graph:
        return {"enabled": False, "error": "Graph is not enabled for this session."}
    if not cfg.doc_id_col:
        raise HTTPException(400, "This session has no doc_id_col configured.")
    if not cfg.kbs:
        raise HTTPException(400, "Session has no KB configured.")
    kb_cfg = cfg.kbs[0]                       # graph optimises one KB's identifiers
    kb = kb_cfg.name

    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    out_path = _out(name, user)
    who = _who(cfg, user)
    top_n = max(5, cfg.llm_top_n)

    updates: list[dict[str, Any]] = []
    docs_done = 0
    edges_before_total = edges_after_total = 0

    policy = policy_for(name)
    pkw = _strict_kw(policy)
    try:
        gc = resolve_graph_client(cfg, _GRAPH_POOL, **pkw)
    except GraphError as e:
        return {"enabled": True,
                "error": _call_error(e, user, policy, GENERIC_GRAPH_CALL_ERROR, str(e))}

    # Retrieval and graph queries are slow, so they run without the write lock,
    # against a snapshot of the layer. Saves made meanwhile are checked for below.
    kb_names = [k.name for k in cfg.kbs]
    snapshot = load_output(out_path, df, kb_names)

    for doc_id, group in df.groupby(df[cfg.doc_id_col].astype(str).str.strip()):
        if not str(doc_id).strip():
            continue
        idxs = list(group.index)
        fixed: dict[int, str] = {}
        mention_candidates: list[tuple[int, list[str]]] = []
        labels: dict[int, str] = {int(i): str(df.at[i, cfg.label_column] or "").strip() for i in idxs}
        for i in idxs:
            existing = str(snapshot.at[i, kb] or "").strip()
            # pin existing annotations: they anchor but never move. A multi-id
            # annotation ("D010051|D001943") anchors through each of its ids.
            if skip_annotated and existing and existing != "NIL":
                fixed[int(i)] = existing
                continue
            if skip_annotated and existing:   # NIL → leave as-is, don't optimise
                continue
            label = str(df.at[i, cfg.label_column] or "").strip()
            if not label:
                continue
            query, extra = _search_args(cfg, kb_cfg, label, df.loc[i])
            fused = _retrieve_fused(kb_cfg, query, **pkw, **extra)
            mention_candidates.append((int(i), [(c.id, c.score) for c in fused[:top_n]]))

        if not mention_candidates:
            continue
        try:
            res = gc.optimize_selection(mention_candidates, fixed=fixed, pin_threshold=cfg.graph_pin_threshold,
                                        switch_margin=cfg.graph_switch_margin, labels=labels)
        except GraphError as e:
            return {"enabled": True, "documents": docs_done,
                    "error": _call_error(e, user, policy, GENERIC_GRAPH_CALL_ERROR, str(e))}
        metrics.record_graph(
            name, doc=str(doc_id), mentions=len(mention_candidates),
            nodes=res.get("nodes_queried", 0), edges=res.get("edges_found", 0),
            query_ms=res.get("query_ms", 0.0), iterations=res.get("iterations", 0),
            changed=res.get("changed", 0),
            edges_before=res.get("edges_before", 0), edges_after=res.get("edges_after", 0),
        )
        shown = dict(mention_candidates)
        for sidx, cui in res["selections"].items():
            updates.append({"idx": int(sidx), "cui": cui, "candidates": shown[int(sidx)]})
        edges_before_total += res["edges_before"]
        edges_after_total += res["edges_after"]
        docs_done += 1

    # single atomic write of everything
    with _WRITE_LOCK, _decision_log(user) as tx:
        _require_unchanged(name, cfg)
        out_df = _init_layer(cfg, out_path, df, who)
        # a row someone saved while this ran is theirs: leave it alone
        updates = [u for u in updates
                   if str(out_df.at[u["idx"], kb] or "") == str(snapshot.at[u["idx"], kb] or "")]
        for u in updates:
            if tx:
                after, before = _row_states(out_df, u["idx"], kb_names, {kb: u["cui"]})
                tx.add(name, u["idx"], user.id, "auto_match", "auto", after, before)
            out_df.at[u["idx"], ANNOTATOR_COL] = who
            out_df.at[u["idx"], LLM_COL] = ""        # graph-driven, not LLM
            out_df.at[u["idx"], kb] = u["cui"]
            _stamp_script(cfg, out_df, u["idx"], "auto_match", u["candidates"])
        save_output(out_path, out_df)

    return {
        "enabled": True,
        "documents": docs_done,
        "mentions_written": len(updates),
        "edges_before": edges_before_total,
        "edges_after": edges_after_total,
    }


@app.get("/api/sessions/{name}/documents")
def list_documents(name: str, user=Depends(session_access)):
    """Document index for the session (for chunked, resumable bulk operations)."""
    cfg = _load_cfg(name)
    if not cfg.doc_id_col:
        return {"documents": []}
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    docs = []
    for doc_id, group in df.groupby(df[cfg.doc_id_col].astype(str).str.strip(), sort=False):
        if not str(doc_id).strip():
            continue
        docs.append({"doc_id": str(doc_id),
                     "first_idx": int(group.index[0]),
                     "mentions": int(len(group))})
    return {"documents": docs}


@app.get("/api/sessions/{name}/documents/mentions")
def document_mentions(name: str, idx: int = -1, doc_id: str = "",
                      user=Depends(session_access)):
    """All mentions of a document with their current selections (for Level-2 review)."""
    cfg = _load_cfg(name)
    if not cfg.doc_id_col:
        raise HTTPException(400, "This session has no doc_id_col configured.")
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    kb_names = [k.name for k in cfg.kbs]
    out_df = load_output(_out(name, user), df, kb_names)

    if not doc_id:
        if idx < 0 or idx >= len(df):
            raise HTTPException(404, "Row index out of range")
        doc_id = str(df.iloc[idx].get(cfg.doc_id_col, "")).strip()
    same = df.index[df[cfg.doc_id_col].astype(str).str.strip() == doc_id].tolist()

    mentions = []
    for i in same:
        row = df.iloc[i].fillna("").to_dict()
        mentions.append({
            "idx": int(i),
            "label": str(row.get(cfg.label_column, "")),
            "span": str(row.get(cfg.span_col, "") or "") if cfg.span_col else "",
            "selected": {kb: str(out_df.at[i, kb] or "") for kb in kb_names},
        })
    return {"doc_id": doc_id, "kb_names": kb_names, "mentions": mentions}



def _check_doc(name: str, idx: int):
    """(cfg, input df, doc_id, rows of the document) for the check endpoints."""
    cfg = _load_cfg(name)
    if not cfg.doc_id_col:
        raise HTTPException(400, "This session has no doc_id_col configured.")
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if idx < 0 or idx >= len(df):
        raise HTTPException(404, "Row index out of range")
    doc_id = str(df.iloc[idx].get(cfg.doc_id_col, "")).strip()
    same = df.index[df[cfg.doc_id_col].astype(str).str.strip() == doc_id].tolist()
    return cfg, df, doc_id, same


@app.get("/api/sessions/{name}/documents/check")
def document_check(name: str, idx: int = -1, user=Depends(session_access)):
    """Everything the end-of-document check shows: each mention with the caller's
    pick, its same-word head, the suggestion fields the row screen uses, and the
    caller's check record (None before the first event)."""
    cfg, df, doc_id, same = _check_doc(name, idx)
    kb_names = [k.name for k in cfg.kbs]
    out_df = load_output(_out(name, user), df, kb_names,
                         same_word=_same_word_on(cfg), suggestion=_suggestion_cols_on(cfg))
    head_map = same_word.heads(df, cfg.doc_id_col, cfg.label_column)
    sugs = session_suggestions(name, cfg, df)
    cut = unsure_cut(sugs, cfg.check_unsure_quantile)
    store = near_tie.AiAnswerStore(ai_answers_path(name))
    mentions = []
    for i in same:
        row = df.iloc[i].fillna("").to_dict()
        filled = (str(out_df.at[i, FILLED_FROM_COL] or "").strip()
                  if FILLED_FROM_COL in out_df.columns else "")
        sug = suggestion_payload(sugs.get(i), cut, cfg)
        ai = None
        if sug is not None and sug["near_tie"]:
            ai = near_tie.ai_info(name, i, sug["id"], store)
        mentions.append({
            "idx": int(i),
            "label": str(row.get(cfg.label_column, "")),
            "span": str(row.get(cfg.span_col, "") or "") if cfg.span_col else "",
            "selected": {kb: str(out_df.at[i, kb] or "") for kb in kb_names},
            "filled_from": int(filled) if filled.lstrip("-").isdigit() else None,
            "head": int(head_map.get(i, i)),
            "confidence": sug["confidence"] if sug else None,
            "near_tie": bool(sug["near_tie"]) if sug else False,
            "unsure": bool(sug["unsure"]) if sug else False,
            "suggested_id": sug["id"] if sug else "",
            "ai": ai,
        })
    return {"doc_id": doc_id, "kb_names": kb_names, "unsure_cut": cut, "mentions": mentions,
            "check": checks.read_check(checks_path(name, user.id if user else None), doc_id)}


class CheckEventRequest(BaseModel):
    idx: int
    event: Literal["open", "finish", "looks_right", "opened", "changed"]
    row: int | None = None
    flagged: list[int] | None = None


@app.post("/api/sessions/{name}/documents/check")
def document_check_event(name: str, req: CheckEventRequest, user=Depends(annotator_access)):
    """Store one thing the annotator did on the check screen. Never touches the
    annotation layer."""
    _, _, doc_id, same = _check_doc(name, req.idx)
    row = None
    if req.event in ("looks_right", "opened", "changed"):
        if req.row is None:
            raise HTTPException(400, "This event needs a row.")
        if req.row not in same:
            raise HTTPException(400, "Row is not in this document.")
        row = req.row
    flagged = req.flagged if req.event == "open" else None
    if flagged is not None and any(i not in same for i in flagged):
        raise HTTPException(400, "A flagged row is not in this document.")
    with _WRITE_LOCK:
        return checks.apply_event(checks_path(name, user.id if user else None),
                                  doc_id, req.event, row, flagged)

class AskAiRequest(BaseModel):
    idx: int


def _asks_live_model(cfg: SessionConfig) -> bool:
    """The session asks its model on near ties (spec 5.10): never in C1, and
    only through the OpenAI-compatible provider."""
    return bool(cfg.near_tie_llm and cfg.study_condition != "C1"
                and cfg.llm_provider == "openai")


@app.post("/api/sessions/{name}/documents/ask-ai")
def ask_ai(name: str, req: AskAiRequest, user=Depends(annotator_access)):
    """Ask the session's model, in the background, about the near-tie rows of
    the document of row ``idx`` that have no answer yet. Returns at once: the
    rows queued now, and the document's near-tie rows still waiting."""
    cfg = _load_cfg(name)
    if not _asks_live_model(cfg):
        return {"asked": [], "pending": []}
    df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
    if not 0 <= req.idx < len(df):
        raise HTTPException(404, "Row index out of range")
    rows = [req.idx]
    if cfg.doc_id_col:
        doc_id = str(df.iloc[req.idx].get(cfg.doc_id_col, "")).strip()
        if doc_id:
            rows = df.index[df[cfg.doc_id_col].astype(str).str.strip() == doc_id].tolist()
    sugs = session_suggestions(name, cfg, df)
    near = [sugs[i] for i in rows
            if i in sugs and (suggestion_payload(sugs[i], None, cfg) or {}).get("near_tie")]
    # a self-service session's policy: its own key and limits, never the server's
    policy = policy_for(name)

    def client() -> LLMReranker:
        return _get_reranker(cfg.llm_model, cfg.llm_top_n, cfg.llm_prompt, cfg.llm_api_key,
                             provider=cfg.llm_provider, base_url=cfg.llm_base_url,
                             policy=policy)

    asker = near_tie.asker_for(name)
    asked = asker.ask(near, near_tie.AiAnswerStore(ai_answers_path(name)), client)
    return {"asked": asked, "pending": [s.row_idx for s in near if asker.is_pending(s.row_idx)]}


# ── KB test ───────────────────────────────────────────────────────────────────

class TestKBRequest(BaseModel):
    kb_config: dict[str, Any]
    label: str = Field(default="test", max_length=MAX_LABEL_CHARS)
    session_name: str | None = None


def _existing_or_none(session_name: str | None) -> SessionConfig | None:
    """The named session's config, or None if absent/invalid (never a 404)."""
    if not session_name or not SLUG_RE.fullmatch(session_name):
        return None
    try:
        return _load_cfg(session_name)
    except Exception:
        return None


def _safe_validation_error(e: ValidationError) -> str:
    """Format a validation error without echoing input values (they may be secrets)."""
    return "; ".join(
        f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
        for err in e.errors(include_input=False, include_url=False)
    )


@app.post("/api/kb/test")
def test_kb(req: TestKBRequest, user=Depends(_may_test)):
    policy = _test_policy(user, req.session_name)
    try:
        try:
            kb_dict = fill_kb_secret(req.kb_config, _existing_or_none(req.session_name))
            kb_cfg = KBConfig(**kb_dict)
        except ValidationError as e:
            return {"ok": False, "error": _safe_validation_error(e)}
        cands = KBClient(kb_cfg, policy=policy).query(req.label)
        return {"ok": True, "candidates": _serialize_candidates(cands)}
    except Exception as e:
        return {"ok": False, "error": _test_error(e, user, GENERIC_KB_TEST_ERROR)}


# ── performance tracking (latency + memory) ───────────────────────────────────

class MetricsToggleRequest(BaseModel):
    enabled: bool


@app.get("/api/metrics/status", dependencies=[Depends(require_admin)])
def metrics_status():
    return {"enabled": metrics.enabled}


@app.post("/api/metrics/toggle", dependencies=[Depends(require_admin)])
def metrics_toggle(req: MetricsToggleRequest):
    metrics.set_enabled(req.enabled)
    return {"enabled": metrics.enabled}


@app.get("/api/sessions/{name}/metrics/insights", dependencies=[Depends(require_admin)])
def metrics_insights(name: str):
    _load_cfg(name)
    return {"enabled": metrics.enabled, **metrics.insights(name)}


@app.post("/api/sessions/{name}/metrics/reset", dependencies=[Depends(require_admin)])
def metrics_reset(name: str):
    _load_cfg(name)
    metrics.reset(name)
    return {"ok": True}


@app.get("/api/sessions/{name}/graph/stats", dependencies=[Depends(require_admin)])
def graph_stats(name: str):
    """Neo4j query cost / scale for each graph-optimise call (always recorded)."""
    _load_cfg(name)
    return metrics.graph_insights(name)


@app.post("/api/sessions/{name}/graph/stats/reset", dependencies=[Depends(require_admin)])
def graph_stats_reset(name: str):
    _load_cfg(name)
    metrics.reset_graph(name)
    return {"ok": True}


@app.get("/api/sessions/{name}/metrics/export", dependencies=[Depends(require_admin)])
def metrics_export(name: str):
    _load_cfg(name)
    path = session_dir(name) / "metrics.jsonl"
    if not path.exists():
        raise HTTPException(404, "No metrics recorded yet")
    return StreamingResponse(
        io.BytesIO(path.read_bytes()),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{name}_metrics.jsonl"'},
    )


# ── export & per-step snapshots ───────────────────────────────────────────────

_STAGE_RE = re.compile(r"[A-Za-z0-9_-]+")   # always used with fullmatch


@app.post("/api/sessions/{name}/snapshot")
def snapshot_stage(name: str, stage: str, user=Depends(annotator_access)):
    """Copy the caller's current output to a per-step snapshot (e.g. 'retrieval', 'graph')."""
    _load_cfg(name)
    if not _STAGE_RE.fullmatch(stage):
        raise HTTPException(400, "Invalid stage name.")
    src = _out(name, user)
    with _WRITE_LOCK:
        if not src.exists():
            raise HTTPException(404, "No output file yet")
        copy_csv(src, output_snapshot_path(name, stage, user.id if user else None))
    return {"ok": True, "stage": stage}


@app.get("/api/sessions/{name}/snapshots")
def list_snapshots(name: str, user=Depends(session_access)):
    """Which per-step snapshots exist for this session (the caller's own, in auth mode)."""
    _load_cfg(name)
    d = session_dir(name)
    if user is None:
        stages = []
        if d.exists():
            for p in d.glob("annotated.*.csv"):
                stages.append(p.name[len("annotated."):-len(".csv")])
        return {"stages": sorted(stages)}
    # Stage names cannot contain '.' (_STAGE_RE), so annotated.<stage>.<uid>.csv
    # parses unambiguously and a legacy annotated.<stage>.csv never matches.
    suffix = f".{user.id}.csv"
    stages = [p.name[len("annotated."):-len(suffix)] for p in d.glob(f"annotated.*{suffix}")]
    return {"stages": sorted(s for s in stages if _STAGE_RE.fullmatch(s))}


@app.get("/api/sessions/{name}/export")
def export_csv(name: str, request: Request, stage: str = "", user: int | None = None,
               final: bool = False, legacy: bool = False, caller=Depends(session_access)):
    """Download the caller's output, or a per-step snapshot via ?stage=retrieval|graph.

    In auth mode an admin may name another user's layer with ?user=<id>, a
    reviewer or admin may download the reviewed set with ?final=1, and an admin
    may download the session's pre-accounts ``annotated.csv`` as-is with ?legacy=1.
    In auth mode a layer's cells are spreadsheet-guarded (they come from users).
    """
    _require_session_name(name)
    if final:
        review_routes.reviewer_access(name, request)
        if stage or user is not None or legacy:
            raise HTTPException(400, "?final= cannot be combined with ?stage=, ?user= or "
                                "?legacy=.")
        return review_routes.final_export(name)
    if legacy:
        require_admin(request)
        if stage or user is not None:
            raise HTTPException(400, "?legacy= cannot be combined with ?stage= or ?user=.")
        path = output_csv_path(name, None)
        if not path.exists():
            raise HTTPException(404, "This session has no legacy annotated.csv")
        return _csv_download(_spreadsheet_safe_csv(path.read_bytes()),
                             f"{name}_legacy_annotated.csv")
    layer = _export_layer(caller, user)
    if stage:
        if not _STAGE_RE.fullmatch(stage):
            raise HTTPException(400, "Invalid stage name.")
        path = output_snapshot_path(name, stage, layer)
        fname = f"{name}_{stage}.csv"
    else:
        path = output_csv_path(name, layer)
        fname = f"{name}_annotated.csv"
    # A snapshot, or another user's layer, must exist. The caller's own may not
    # yet: it is then shown as it stands, without creating it.
    if not path.exists() and (stage or user is not None):
        raise HTTPException(404, "No output file for that stage yet")
    if stage:
        raw = path.read_bytes()
    else:       # reconciled in memory, e.g. with a KB added since the last save
        cfg = _load_cfg(name)
        df, _ = load_input(Path(cfg.input_path), cfg.delimiter)
        layer_df = load_output(path, df, [k.name for k in cfg.kbs])
        raw = layer_df.to_csv(index=False).encode("utf-8")
    data = _spreadsheet_safe_csv(raw) if caller is not None else raw
    return _csv_download(data, fname)


def _csv_download(data: bytes, fname: str) -> StreamingResponse:
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


def _spreadsheet_safe_csv(data: bytes) -> bytes:
    """A layer CSV with every cell passed through ``spreadsheet_safe_cell``."""
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    for row in rows:
        out.writerow([spreadsheet_safe_cell(c) for c in row])
    return buf.getvalue().encode("utf-8")


def _export_layer(caller: userdb.User | None, user_id: int | None) -> int | None:
    """Whose layer an export reads: ?user=<id> (admins only), else the caller's own."""
    if user_id is None:
        return caller.id if caller else None
    if caller is None:
        raise HTTPException(400, "?user= needs sign-in mode (HELIX_AUTH=1).")
    if caller.role != "admin":
        raise HTTPException(403, "Administrators only")
    return user_id


# ── helper ────────────────────────────────────────────────────────────────────

def _load_cfg(name: str) -> SessionConfig:
    path = session_config_path(_require_session_name(name))
    if not path.exists():
        raise HTTPException(404, "Session not found")
    cfg = SessionConfig.load(path)
    _check_confined(cfg, name)
    return cfg
