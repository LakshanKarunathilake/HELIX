"""Login gate: the cookie, the middleware and the role dependencies.

Nothing here runs unless ``HELIX_AUTH=1``. Tokens and cookies are never logged.
"""
from __future__ import annotations

import os
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from eltool import userdb
from eltool.config import SLUG_RE
from eltool.hosting import auth_enabled, hosted_mode

COOKIE_NAME = "helix_session"
# Exact paths an anonymous caller may use. Every other /api/ path needs a login.
PUBLIC_PATHS = frozenset({"/api/info", "/api/auth/session"})
# Methods that change nothing; every other method must come from HELIX itself.
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Where the web app runs in local development, when HELIX_PUBLIC_URL is not set.
DEV_PUBLIC_URL = "http://localhost:5173"
CSRF_MSG = ("Request refused: its Origin does not match this HELIX server's public URL "
            "(HELIX_PUBLIC_URL).")
_PORTS = {"http": 80, "https": 443}


def _origin(url: str) -> tuple[str, str, int] | None:
    """``(scheme, host, port)`` of an http(s) URL, or None if it has none."""
    try:
        parts = urlsplit(url.strip())
        scheme, host, port = parts.scheme.lower(), parts.hostname, parts.port
    except ValueError:
        return None
    if scheme not in _PORTS or not host or "@" in parts.netloc or "\\" in url:
        return None
    return scheme, host, port if port is not None else _PORTS[scheme]


def _from_this_site(request: Request) -> bool:
    """True when the Origin header (the Referer only if there is no Origin) is
    HELIX's own public URL."""
    public = os.environ.get("HELIX_PUBLIC_URL", "").strip()
    if not public:
        if hosted_mode():
            return False
        public = DEV_PUBLIC_URL
    sent = request.headers.get("origin")
    if sent is None:
        sent = request.headers.get("referer", "")
    expected = _origin(public)
    return expected is not None and _origin(sent) == expected


async def csrf_gate(request: Request, call_next):
    """Middleware: with accounts on, or on a hosted server, a state-changing
    request must come from HELIX's own origin. A local single-user install has no
    login cookie to ride on and is also driven by scripts, so it is left open."""
    if ((auth_enabled() or hosted_mode()) and request.method not in SAFE_METHODS
            and not _from_this_site(request)):
        return JSONResponse({"detail": CSRF_MSG}, status_code=403)
    return await call_next(request)


def set_login_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME, token,
        max_age=userdb.AUTH_SESSION_DAYS * 24 * 3600,
        httponly=True, samesite="strict", secure=hosted_mode(), path="/")


def clear_login_cookie(response: Response) -> None:
    response.delete_cookie(
        COOKIE_NAME, httponly=True, samesite="strict", secure=hosted_mode(), path="/")


async def auth_gate(request: Request, call_next):
    """Middleware: with auth on, every /api/ path but PUBLIC_PATHS needs a login."""
    path = request.url.path
    if auth_enabled() and path.startswith("/api/") and path not in PUBLIC_PATHS:
        token = request.cookies.get(COOKIE_NAME)
        user = await run_in_threadpool(userdb.user_for_token, token) if token else None
        if user is None:
            return JSONResponse({"detail": "Not signed in"}, status_code=401)
        request.state.user = user
    return await call_next(request)


def current_user(request: Request) -> userdb.User | None:
    """The signed-in user, or None when auth is off."""
    if not auth_enabled():
        return None
    return getattr(request.state, "user", None)


def require_admin(request: Request) -> userdb.User | None:
    """Dependency: admin only. With auth off there are no roles, so it passes."""
    if not auth_enabled():
        return None
    user = current_user(request)
    if user is None or user.role != "admin":
        raise HTTPException(403, "Administrators only")
    return user


def require_reviewer(request: Request) -> userdb.User | None:
    """Dependency: admin or reviewer. With auth off there are no roles, so it passes."""
    if not auth_enabled():
        return None
    user = current_user(request)
    if user is None or user.role not in ("admin", "reviewer"):
        raise HTTPException(403, "Reviewers only")
    return user


def session_access(name: str, request: Request) -> userdb.User | None:
    """Dependency: the caller may open session ``name`` (admin, or a member).

    With auth off it passes (None). A session the caller may not see is a 404,
    not a 403, so its existence is never revealed. A non-slug name is a 404 too.
    """
    if not isinstance(name, str) or not SLUG_RE.fullmatch(name):
        raise HTTPException(404, "Session not found")
    if not auth_enabled():
        return None
    user = current_user(request)
    if user is None:
        raise HTTPException(404, "Session not found")
    if user.role == "admin" or userdb.is_member(name, user.id):
        return user
    raise HTTPException(404, "Session not found")


def annotator_access(name: str, request: Request) -> userdb.User | None:
    """Dependency: ``session_access`` (404 first), then 403 for a reviewer, who
    judges the annotators' work and so writes none. With auth off it passes."""
    user = session_access(name, request)
    if user is not None and user.role == "reviewer":
        raise HTTPException(403, "Reviewers cannot annotate")
    return user


def creator_access(request: Request) -> userdb.User | None:
    """Dependency: may create a session of their own (admin or annotator).

    A reviewer judges others' work and may not. With auth off it passes (None).
    """
    if not auth_enabled():
        return None
    user = current_user(request)
    if user is None or user.role not in ("admin", "annotator"):
        raise HTTPException(403, "Reviewers cannot create sessions")
    return user


def session_owner_access(name: str, request: Request) -> userdb.User | None:
    """Dependency: an admin, or the owner of self-service session ``name`` who
    may still create sessions (an annotator: an owner demoted to reviewer is
    refused, since reviewers judge others' work and own none).

    Anyone else gets 404 whether or not the session exists, so nothing leaks.
    With auth off it passes (None).
    """
    if not isinstance(name, str) or not SLUG_RE.fullmatch(name):
        raise HTTPException(404, "Session not found")
    if not auth_enabled():
        return None
    user = current_user(request)
    if user is None:
        raise HTTPException(404, "Session not found")
    if user.role == "admin":
        return user
    if user.role == "annotator" and userdb.owner_of(name) == user.id:
        return user
    raise HTTPException(404, "Session not found")
