"""Outbound policy: which rules a session's KB, Neo4j and LLM calls follow.

A self-service session (one with a ``session_owners`` row) is strict: its
addresses must be public and encrypted whatever ``HELIX_URL_ALLOWLIST`` or
hosted mode say, and it never uses the server's own LLM keys. Every other
session is ``ADMIN`` and behaves exactly as before. The policy keys off the
owner row, never off the sign-up setting.
"""
from __future__ import annotations

from dataclasses import dataclass

from eltool import userdb


@dataclass(frozen=True)
class OutboundPolicy:
    strict: bool = False
    owner_id: int | None = None


ADMIN = OutboundPolicy()


def policy_for(session_name: str) -> OutboundPolicy:
    """Strict, with the owner's id, when ``session_name`` has an owner row."""
    owner = userdb.owner_of(session_name)
    if owner is None:
        return ADMIN
    return OutboundPolicy(strict=True, owner_id=owner)
