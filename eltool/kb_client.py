from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import requests

from . import limits, pinning
from .config import KBConfig
from .hosting import check_outbound_url
from .outbound import ADMIN, OutboundPolicy
from .store import MAX_CELL_CHARS


@dataclass
class Candidate:
    id: str
    label: str
    score: float | None = None
    matched_alias: str = ""
    aliases: list[str] = None
    semantic_groups: str = ""
    semantic_types: str = ""
    definition: str = ""

    def __post_init__(self):
        if self.aliases is None:
            self.aliases = []


def _dotted_get(obj: Any, path: str) -> Any:
    if not path:
        return obj
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return cur


def _render_template(template: str, label: str, top_k: int) -> str:
    return template.replace("{label}", json.dumps(label)[1:-1]).replace("{top_k}", str(top_k))


def entity_url(base: str, entity_id: str) -> str:
    """The KB's by-id lookup route, derived from its configured /query URL.

    The id is escaped (composite dictionary ids contain '|') and stripped of
    path separators so it cannot steer the request off the /entity route.
    """
    root = base.rstrip("/")
    if root.endswith("/query"):
        root = root[: -len("/query")]
    safe = quote(str(entity_id).replace("/", "").replace("..", ""), safe="")
    return f"{root}/entity/{safe}"


def _raise_on_redirect(resp) -> None:
    if 300 <= resp.status_code < 400:
        loc = resp.headers.get("Location", "")
        raise ValueError(f"KB redirected to {loc}; redirects are not followed")


# Bytes read per step when a self-service reply is streamed.
_CHUNK = 8192


# The text when a reply cannot be streamed (so its size cannot be capped).
CANNOT_READ = "The reply from your server could not be read."


def _open(verb: str, url: str, stack: ExitStack, **kw):
    """Send a self-service request on a session pinned to checked addresses
    (``pinning.pinned_requests_session``), kept open by ``stack``. There is no
    other way: whatever stands in for ``requests.get``/``post`` is never used
    for a self-service call (tests replace ``pinned_requests_session``)."""
    session = stack.enter_context(pinning.pinned_requests_session(url))
    return session.request(verb, url, **kw)


def _budget(kw: dict) -> float:
    """The wall-clock budget of one KB call: its ``timeout`` (15 s by default)."""
    t = kw.get("timeout")
    if isinstance(t, (tuple, list)):
        t = max((x for x in t if x is not None), default=None)
    return float(t) if t else 15.0


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if close is not None:
        close()


def _send(verb: str, url: str, policy: OutboundPolicy, **kw):
    """Send one KB request and return ``(response, json body)``.

    Admin: exactly as before (the reply is read whole); a non-admin caller of
    an admin-made session counts against their own limits (``limits``).
    Self-service: the call takes one of the owner's slots and a place under the
    shared cap and counts against their hour, it connects only to a checked
    public address of the host, the whole call (connect, reply) must finish
    within its timeout, and the reply is streamed and dropped once it passes
    ``max_response_kb``.
    """
    if not policy.strict:
        method = requests.post if verb == "POST" else requests.get
        with limits.outbound_call(policy):
            resp = method(url, **kw)
        return resp, None
    with limits.outbound_call(policy), ExitStack() as stack:
        # the deadline ends before the stack closes the reply and the session
        with pinning.deadline(_budget(kw)) as dl:
            try:
                resp = _open(verb, url, stack, stream=True, **kw)
                stack.callback(_close, resp)
                _raise_on_redirect(resp)
                if resp.status_code == 404:
                    return resp, None
                resp.raise_for_status()
                return resp, _read_capped(resp, limits.max_response_bytes(), dl)
            except Exception as e:
                if dl.passed():
                    raise ValueError(limits.TOO_SLOW) from e
                raise


def _read_capped(resp, cap: int, dl: "pinning.CallDeadline | None" = None) -> Any:
    """The JSON body of a streamed reply, read only up to ``cap`` bytes (and,
    with ``dl``, only while the call's deadline has not passed)."""
    try:
        announced = int((resp.headers or {}).get("Content-Length") or 0)
    except (TypeError, ValueError):
        announced = 0
    if announced > cap:
        raise ValueError(limits.TOO_LARGE)
    if not hasattr(resp, "iter_content"):
        # Not a streamed requests.Response: its size cannot be capped. Refused.
        raise ValueError(CANNOT_READ)
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=_CHUNK):
        if dl is not None and dl.passed():
            raise ValueError(limits.TOO_SLOW)
        buf += chunk
        if len(buf) > cap:
            raise ValueError(limits.TOO_LARGE)
    return json.loads(bytes(buf))


def fetch_entity(cfg: KBConfig, entity_id: str, timeout: float = 10.0,
                 policy: OutboundPolicy = ADMIN) -> dict | None:
    """Look an id up on the KB's /entity route, sending the KB's headers.

    Returns None on 404; raises requests.HTTPError on other errors.
    """
    # The base is checked as configured: the id is escaped and cannot move the host.
    url = entity_url(check_outbound_url(cfg.endpoint_url, strict=policy.strict), entity_id)
    url = check_outbound_url(url, strict=policy.strict)
    resp, body = _send(
        "GET", url, policy,
        headers=json.loads(cfg.headers or "{}"),
        timeout=timeout,
        allow_redirects=False,
    )
    _raise_on_redirect(resp)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return body if policy.strict else resp.json()


class KBClient:
    def __init__(self, cfg: KBConfig, timeout: float = 15.0, policy: OutboundPolicy = ADMIN):
        self.cfg = cfg
        self.timeout = timeout
        self.policy = policy

    def _headers(self) -> dict:
        return json.loads(self.cfg.headers or "{}")

    def query(self, label: str, entity_type: str = "") -> list[Candidate]:
        rendered = _render_template(self.cfg.request_template, label, self.cfg.top_k)
        try:
            payload = json.loads(rendered)
        except json.JSONDecodeError as e:
            raise ValueError(f"request_template did not render to valid JSON: {e}") from e
        if entity_type and isinstance(payload, dict):
            payload["type"] = entity_type

        url = check_outbound_url(self.cfg.endpoint_url, strict=self.policy.strict)
        if self.cfg.method == "POST":
            resp, data = _send(
                "POST",
                url,
                self.policy,
                json=payload,
                headers=self._headers(),
                timeout=self.timeout,
                allow_redirects=False,
            )
        else:
            resp, data = _send(
                "GET",
                url,
                self.policy,
                params=payload,
                headers=self._headers(),
                timeout=self.timeout,
                allow_redirects=False,
            )
        _raise_on_redirect(resp)
        resp.raise_for_status()
        if not self.policy.strict:
            data = resp.json()

        candidates_raw = _dotted_get(data, self.cfg.response_path)
        if not isinstance(candidates_raw, list):
            raise ValueError(
                f"Expected a list at response_path '{self.cfg.response_path}', got {type(candidates_raw).__name__}."
            )

        out: list[Candidate] = []
        for item in candidates_raw:
            cid    = _dotted_get(item, self.cfg.id_field)
            clabel = _dotted_get(item, self.cfg.label_field)
            cscore = _dotted_get(item, self.cfg.score_field)
            if cid is None or len(str(cid)) > MAX_CELL_CHARS:
                continue        # an id too long to be saved is not offered
            try:
                score = float(cscore) if cscore is not None else None
            except (TypeError, ValueError):
                score = None
            # pass-through extra disambiguation fields when the server returns them
            aliases          = item.get("aliases") or []
            matched_alias    = item.get("matched_alias") or item.get("primary_alias") or ""
            out.append(Candidate(
                id=str(cid),
                label=str(clabel) if clabel is not None else "",
                score=score,
                matched_alias=str(matched_alias),
                aliases=[str(a) for a in aliases] if aliases else [],
                semantic_groups=str(item.get("semantic_groups") or ""),
                semantic_types=str(item.get("semantic_types") or ""),
                definition=str(item.get("definition") or ""),
            ))
        return out
