"""Final-review fixes 7-8: no fail-open seams.

* ``decisions.delete_history`` always needs the user whose history it is.
* A self-service KB call goes only through the pinned session (the one seam
  tests replace), never through something standing in for requests.get/post,
  and a reply that cannot be streamed (so cannot be capped) is refused.
"""
from __future__ import annotations

import json
import socket

import pytest

from eltool import decisions, kb_client, limits, pinning
from eltool.config import KBConfig
from eltool.kb_client import KBClient, fetch_entity
from eltool.outbound import OutboundPolicy

KB = "https://kb.example.org/query"
STRICT = OutboundPolicy(strict=True, owner_id=1)
_BODY = json.dumps([{"id": "C1", "label": "lung", "score": 0.9}]).encode()


# ── 7. delete_history ───────────────────────────────────────────────────────

def test_delete_history_needs_the_owner(make_user):
    owner = make_user("owner@x.org")
    with decisions.transaction() as tx:
        tx.add("s1", 0, owner.id, "human", "save", {"UMLS": "C1"}, {})
    with pytest.raises(TypeError):
        decisions.delete_history("s1")
    with pytest.raises(TypeError):
        decisions.delete_history("s1", only_user=None)
    assert decisions.has_decisions("s1")
    decisions.delete_history("s1", only_user=owner.id)
    assert not decisions.has_decisions("s1")


# ── 8. the KB client fails closed ───────────────────────────────────────────

class _Streamed:
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=1, decode_unicode=False):
        yield _BODY

    def json(self):                 # read whole: only an admin call does this
        return json.loads(_BODY)

    def close(self):
        pass


class _Whole:
    """A reply that cannot be streamed: its size cannot be capped."""
    status_code = 200
    headers: dict = {}

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(_BODY)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    monkeypatch.setattr("eltool.hosting.socket.getaddrinfo", fake)
    for k in ("HELIX_HOSTED", "HELIX_URL_ALLOWLIST", "HELIX_SELF_CALLS_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    limits.reset_for_tests()
    yield
    limits.reset_for_tests()


def _seam(monkeypatch, reply):
    used = []

    class Session:
        def __init__(self, url):
            used.append(url)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def request(self, verb, url, **kw):
            return reply()

        def close(self):
            pass

    monkeypatch.setattr(pinning, "pinned_requests_session", Session)
    return used


def test_a_self_service_call_never_uses_a_stand_in_for_requests(monkeypatch):
    bypass = []

    def stand_in(url, **kw):
        bypass.append(url)
        return _Streamed()

    monkeypatch.setattr("eltool.kb_client.requests.post", stand_in)
    monkeypatch.setattr("eltool.kb_client.requests.get", stand_in)
    used = _seam(monkeypatch, _Streamed)
    cfg = KBConfig(name="UMLS", endpoint_url=KB)
    assert KBClient(cfg, policy=STRICT).query("lung")[0].id == "C1"
    assert fetch_entity(cfg, "C1", policy=STRICT) == json.loads(_BODY)
    assert bypass == [] and len(used) == 2          # only through the pinned session

    # an admin call is unchanged: through requests.get/post as before
    assert KBClient(cfg).query("lung")[0].id == "C1"
    assert bypass == [KB] and len(used) == 2


def test_a_reply_that_cannot_be_streamed_is_refused(monkeypatch):
    _seam(monkeypatch, _Whole)
    cfg = KBConfig(name="UMLS", endpoint_url=KB)
    with pytest.raises(ValueError, match="could not be read"):
        KBClient(cfg, policy=STRICT).query("lung")
    with pytest.raises(ValueError, match="could not be read"):
        fetch_entity(cfg, "C1", policy=STRICT)
    assert kb_client.CANNOT_READ == "The reply from your server could not be read."

