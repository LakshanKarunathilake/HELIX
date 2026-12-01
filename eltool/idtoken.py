"""Verify a Firebase ID token (the one the browser gets after Google sign-in).

google-auth is imported inside the function so the API imports without it.
The token is never logged and never put in an error message.
"""
from __future__ import annotations

import os
import re
import threading
import time


class IdTokenError(Exception):
    """The token could not be verified (bad, expired, foreign project, no config).

    Messages are fixed strings (at most an exception type name), never token
    content, so they are safe to log."""


# Tolerated clock difference between this server and Google's token issuer.
CLOCK_SKEW_SECONDS = 10
# Timeout for fetching Google's signing certificates (google-auth defaults to 120 s).
CERT_FETCH_TIMEOUT = 5
# How long a fetched certificate set is reused: what Google's Cache-Control says,
# within these bounds.
CERT_CACHE_DEFAULT_SECONDS = 3600
CERT_CACHE_MAX_SECONDS = 24 * 3600
# A sign-in must be this recent: an older token cannot open a new HELIX session.
MAX_AUTH_AGE_SECONDS = 300
MAX_TOKEN_CHARS = 4096
# header.payload.signature, each base64url
_JWT_RE = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")

_CERT_CACHE: dict[str, tuple[float, object]] = {}      # url -> (expiry, response)
_CERT_LOCK = threading.Lock()


def _cache_seconds(headers) -> int:
    value = next((v for k, v in (headers or {}).items() if k.lower() == "cache-control"), "")
    if "no-store" in value or "no-cache" in value:
        return 0
    found = re.search(r"max-age=(\d+)", value)
    age = int(found.group(1)) if found else CERT_CACHE_DEFAULT_SECONDS
    return min(age, CERT_CACHE_MAX_SECONDS)


def verify_id_token(token: str) -> dict:
    """Return ``{uid, email, email_verified, name, provider}`` for a valid token."""
    project = os.environ.get("HELIX_FIREBASE_PROJECT_ID", "").strip()
    if not project:
        raise IdTokenError("HELIX_FIREBASE_PROJECT_ID is not set")
    # Cheap shape checks first, so junk never causes a certificate fetch.
    if len(token) > MAX_TOKEN_CHARS or not _JWT_RE.fullmatch(token):
        raise IdTokenError("token rejected (format)")
    try:
        import google.auth.exceptions as google_errors
        import google.auth.transport.requests as google_requests
        import google.oauth2.id_token as google_id_token

        class _CertRequest(google_requests.Request):
            """A transport with a short timeout that caches successful GETs
            (the only calls token verification makes: Google's certificates)."""

            def __call__(self, url, method="GET", body=None, headers=None,
                         timeout=CERT_FETCH_TIMEOUT, **kwargs):
                def fetch():
                    return super(_CertRequest, self).__call__(
                        url, method=method, body=body, headers=headers,
                        timeout=timeout, **kwargs)

                if method != "GET" or body is not None:
                    return fetch()
                # One fetch at a time; the rest reuse it. Nobody waits longer than a
                # fetch may take, so an outage cannot build a queue of sign-ins.
                if not _CERT_LOCK.acquire(timeout=CERT_FETCH_TIMEOUT):
                    raise google_errors.TransportError("certificate fetch is busy")
                try:
                    hit = _CERT_CACHE.get(url)
                    if hit is not None and time.monotonic() < hit[0]:
                        return hit[1]
                    response = fetch()
                    if response.status == 200:
                        keep = _cache_seconds(response.headers)
                        if keep > 0:
                            _CERT_CACHE[url] = (time.monotonic() + keep, response)
                    return response
                finally:
                    _CERT_LOCK.release()

        payload = google_id_token.verify_firebase_token(
            token, _CertRequest(), audience=project,
            clock_skew_in_seconds=CLOCK_SKEW_SECONDS)
        if not payload:
            raise IdTokenError("empty token payload")
        if payload.get("iss") != f"https://securetoken.google.com/{project}":
            raise IdTokenError("token rejected (issuer)")
        auth_time = payload.get("auth_time")
        if type(auth_time) not in (int, float) \
                or time.time() - auth_time > MAX_AUTH_AGE_SECONDS:
            raise IdTokenError("token rejected (sign-in is not recent)")
        return {
            "uid": payload["sub"],
            "email": payload.get("email") or "",
            "email_verified": payload.get("email_verified") is True,
            "name": payload.get("name") or "",
            "provider": (payload.get("firebase") or {}).get("sign_in_provider") or "",
        }
    except IdTokenError:
        raise
    except Exception as e:  # noqa: BLE001 - every failure is the same to the caller
        raise IdTokenError(f"token rejected ({type(e).__name__})") from None
