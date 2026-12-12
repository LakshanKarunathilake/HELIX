"""Per-connection pool of Neo4j graph clients, and session -> client resolution."""
from __future__ import annotations

import threading
from collections import OrderedDict

from pydantic import ValidationError

from eltool.config import GraphConnection, SessionConfig
from eltool.graph_client import GraphError, Neo4jGraphClient, load_neo4j_settings
from eltool.hosting import hosted_mode
from eltool.outbound import ADMIN, OutboundPolicy


class GraphClientPool:
    """LRU pool keyed on the full connection (uri, credentials, schema), on
    whether the strict self-service rules apply and on the owner, so a strict
    client is never shared with an admin one, nor counted against another
    owner's call limits.

    Strict (self-service) clients live in their own partition, with its own
    ``max_size``: however many self-service connections come and go, they can
    only evict (and close) each other, never an admin session's client."""

    def __init__(self, max_size: int = 32):
        self.max_size = max_size
        self._clients: OrderedDict[str, Neo4jGraphClient] = OrderedDict()   # admin
        self._strict: OrderedDict[str, Neo4jGraphClient] = OrderedDict()    # self-service
        self._lock = threading.Lock()

    def get(self, conn: GraphConnection, policy: OutboundPolicy = ADMIN) -> Neo4jGraphClient:
        key = f"strict={policy.strict}:owner={policy.owner_id}:{conn.model_dump_json()}"
        part = self._strict if policy.strict else self._clients
        evicted: list[Neo4jGraphClient] = []
        with self._lock:
            client = part.get(key)
            if client is not None:
                part.move_to_end(key)
            else:
                client = Neo4jGraphClient.from_connection(conn, policy)
                part[key] = client
                while len(part) > self.max_size:
                    _, old = part.popitem(last=False)
                    evicted.append(old)
        for old in evicted:
            try:
                old.close()
            except Exception:  # pragma: no cover
                pass
        return client


def connection_from_settings(settings: dict) -> GraphConnection:
    """Map the load_neo4j_settings() dict (incl. its schema block) to a GraphConnection."""
    known = set(GraphConnection.model_fields) - {"uri", "user", "password", "database"}
    schema = settings.get("schema") or {}
    extra = {k: v for k, v in schema.items() if k in known}
    for k in ("rel_include", "rel_exclude"):
        if extra.get(k) is None:
            extra.pop(k, None)
    try:
        return GraphConnection(
            uri=settings["uri"],
            user=settings.get("user") or "neo4j",
            password=settings.get("password") or "",
            database=settings.get("database") or None,
            **extra,
        )
    except ValidationError as e:
        raise GraphError(f"Invalid Neo4j settings in neo4j.yaml: {e}") from e


def resolve_graph_client(cfg: SessionConfig, pool: GraphClientPool,
                         policy: OutboundPolicy = ADMIN) -> Neo4jGraphClient:
    """session.graph, else (local, admin sessions only) the server neo4j.yaml,
    else GraphError. A self-service session never falls back to the server's graph."""
    if cfg.graph is not None:
        return pool.get(cfg.graph, policy)
    if hosted_mode() or policy.strict:
        raise GraphError("This session has no Neo4j connection configured.")
    return pool.get(connection_from_settings(load_neo4j_settings()))
