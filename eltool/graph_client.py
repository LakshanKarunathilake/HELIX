"""
Neo4j graph client for HELIX candidate/entity neighborhoods.

Two levels of graph exploration:

* **Individual level** — given the candidate CUIs retrieved for one mention,
  ``candidate_graph`` returns how those candidates connect to each other and to
  their 1-hop neighbors. Seeing that one "lung" candidate sits among *anatomy*
  concepts and another among *disease* concepts makes disambiguation obvious.

* **Document level** — given the CUIs a human accepted across all mentions of a
  document, ``document_graph`` returns the subgraph among those selections plus a
  per-node connection count. Well-connected entities corroborate each other; an
  isolated selection (0 links to the rest) is flagged so the annotator can
  reconsider / switch it during the document-level "negotiation" step.

Schema (from the user's Neo4j):
    (:Concept {cui})  -[:RELATES_TO {rel}]-  (:Concept {cui})
The relationship *type* is generic ``RELATES_TO``; the semantic label lives in
the ``rel`` property (e.g. "mapped_from", "is_a"). Label / id-prop / rel-type /
rel-prop are all configurable but validated as identifiers to keep the
interpolated Cypher injection-safe.
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eltool import limits
from eltool.hosting import UnsafeURLError, check_neo4j_uri
from eltool.outbound import OutboundPolicy

logger = logging.getLogger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Limits on one neighbourhood request, and on how long any query may run.
MAX_CANDIDATE_IDS = 200
MAX_NEIGHBOR_LIMIT = 100
QUERY_TIMEOUT_SECONDS = 30
# The most records one self-service query may return (with max_response_kb).
MAX_STRICT_RECORDS = 50_000
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def _norm_label(text: str) -> str:
    """Case/punctuation-insensitive mention text, to spot repeats of the same mention."""
    return " ".join(_NON_ALNUM.sub(" ", str(text or "").lower()).split())


def id_parts(cid: Any) -> list[str]:
    """Graph lookup keys of one candidate id, the whole id first.

    Dictionary ids can be composite: ``601367|D002544`` lists alternative ids of one
    concept (OMIM|MeSH), ``D010051|D001943`` the concepts of a composite mention.
    A graph node holds a single code, so each part is looked up on its own; the
    whole id is kept as a key too, for a graph that stores it as is.
    """
    whole = str(cid or "").strip()
    parts = [p.strip() for p in whole.split("|") if p.strip()]
    return list(dict.fromkeys([whole, *parts])) if len(parts) > 1 else ([whole] if whole else [])


class _IdMap:
    """Candidate ids <-> graph keys, for ids that match several nodes.

    Neo4j is queried with every part of every id; the node-level rows are mapped
    back to the original ids. Two ids that share a part are the same concept, so a
    relation between them is not a link (an id must never support itself).
    """

    def __init__(self, ids):
        self.ids = list(dict.fromkeys(str(i).strip() for i in ids if i and str(i).strip()))
        self.parts = {i: set(id_parts(i)) for i in self.ids}
        owners: dict[str, list[str]] = defaultdict(list)
        for i in self.ids:
            for p in id_parts(i):
                owners[p].append(i)
        self.owners = dict(owners)
        self.keys = sorted(self.owners)

    def same(self, a: str, b: str) -> bool:
        return a == b or bool(self.parts.get(a, {a}) & self.parts.get(b, {b}))

    def lift(self, rows) -> list[dict[str, Any]]:
        """Node-level ``{source, target, rel}`` rows -> rows between original ids."""
        out, seen = [], set()
        for r in rows:
            for a in self.owners.get(r["source"], ()):
                for b in self.owners.get(r["target"], ()):
                    key = (min(a, b), max(a, b), r.get("rel"))
                    if not self.same(a, b) and key not in seen:
                        seen.add(key)
                        out.append({**r, "source": a, "target": b})
        return out

# Repo root = parent of the eltool package.
_ROOT = Path(__file__).resolve().parent.parent


def _config_search_paths() -> list[Path]:
    """Where we look for the Neo4j config file, in priority order."""
    paths: list[Path] = []
    env_path = os.environ.get("HELIX_NEO4J_CONFIG")
    if env_path:
        paths.append(Path(env_path))
    paths += [
        _ROOT / "neo4j.yaml",
        _ROOT / "neo4j.yml",
        _ROOT / "config" / "neo4j.yaml",
    ]
    return paths


def load_neo4j_settings() -> dict[str, Any]:
    """
    Resolve Neo4j settings. Precedence: config file > environment > defaults.

    File format (YAML):
        uri: bolt://localhost:7687
        user: neo4j
        password: secret
        database: neo4j          # optional
        schema:                  # optional; overrides the built-in defaults
          node_label: Concept
          id_prop: cui
          rel_type: RELATES_TO
          rel_prop: rel
          name_prop: concept
    """
    file_cfg: dict[str, Any] = {}
    src: Path | None = None
    for path in _config_search_paths():
        if path.is_file():
            try:
                import yaml
                file_cfg = yaml.safe_load(path.read_text()) or {}
                src = path
                break
            except Exception as e:  # pragma: no cover
                logger.warning("Failed to read Neo4j config %s: %s", path, e)
    if src:
        logger.info("Loaded Neo4j settings from %s", src)

    def pick(key: str, env: str, default: str | None) -> str | None:
        val = file_cfg.get(key)
        if val is not None and str(val) != "":
            return str(val)
        return os.environ.get(env, default)

    schema_cfg = file_cfg.get("schema") or {}
    return {
        "uri": pick("uri", "NEO4J_URI", "bolt://localhost:7687"),
        "user": pick("user", "NEO4J_USER", "neo4j"),
        "password": pick("password", "NEO4J_PASSWORD", ""),
        "database": pick("database", "NEO4J_DATABASE", None) or None,
        "schema": schema_cfg if isinstance(schema_cfg, dict) else {},
        "source": str(src) if src else None,
    }


class GraphError(RuntimeError):
    """Raised when a graph query cannot be completed; callers degrade gracefully."""


def _read_records(result, dl) -> list[dict[str, Any]]:
    """The records of a self-service query, read while ``dl`` has not passed,
    and only up to ``MAX_STRICT_RECORDS`` records and ``max_response_kb``
    (each record counted as its JSON size): past either, ``GraphError(TOO_LARGE)``."""
    cap = limits.max_response_bytes()
    out: list[dict[str, Any]] = []
    size = 0
    for record in result:
        if dl.passed():
            raise GraphError(limits.TOO_SLOW)
        data = record.data()
        size += len(json.dumps(data, default=str, ensure_ascii=False).encode("utf-8"))
        out.append(data)
        if len(out) > MAX_STRICT_RECORDS or size > cap:
            raise GraphError(limits.TOO_LARGE)
    return out


def _shutdown_driver_sockets(driver) -> None:
    """Shut down every socket of ``driver``'s pool (best effort), which wakes a
    read blocked on one. Used when a self-service query runs out of time."""
    pool = getattr(driver, "_pool", None)
    for conns in list((getattr(pool, "connections", None) or {}).values()):
        for conn in list(conns):
            raw = getattr(getattr(conn, "socket", None), "_socket", None)
            if raw is not None:
                try:
                    socket.socket.shutdown(raw, socket.SHUT_RDWR)
                except (OSError, ValueError, TypeError):
                    pass


class GraphDriverError(GraphError):
    """A GraphError whose text carries the Neo4j driver's own message (host, server
    error codes). Its text is for an admin and the logs, never for a self-service
    owner; every other GraphError text is built by this code and is safe to show."""


def _ident(value: str, what: str) -> str:
    """Validate a Cypher identifier (label / property / rel type) before interpolation."""
    if not _IDENT_RE.match(value or ""):
        raise GraphError(f"Invalid {what} for Cypher: {value!r}")
    return value


@dataclass
class GraphSchema:
    node_label: str = "Concept"
    id_prop: str = "cui"
    rel_type: str = "RELATES_TO"
    rel_prop: str = "rel"          # property holding the semantic relation label
    name_prop: str = "concept"     # human-readable node label property (falls back to cui)
    # Optional relation-label filters (values of the `rel` property). Empty = all.
    rel_include: list[str] = field(default_factory=list)
    rel_exclude: list[str] = field(default_factory=list)

    def validated(self) -> "GraphSchema":
        _ident(self.node_label, "node_label")
        _ident(self.id_prop, "id_prop")
        _ident(self.rel_type, "rel_type")
        _ident(self.rel_prop, "rel_prop")
        _ident(self.name_prop, "name_prop")
        return self

    def rel_filter(self, alias: str = "r") -> tuple[str, dict[str, Any]]:
        """Extra WHERE fragment (leading ' AND …') + params for relation filtering."""
        clauses, params = [], {}
        if self.rel_include:
            clauses.append(f"{alias}.{self.rel_prop} IN $rel_include")
            params["rel_include"] = list(self.rel_include)
        if self.rel_exclude:
            clauses.append(f"NOT {alias}.{self.rel_prop} IN $rel_exclude")
            params["rel_exclude"] = list(self.rel_exclude)
        clause = (" AND " + " AND ".join(clauses)) if clauses else ""
        return clause, params


@dataclass
class GraphResult:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges}


class Neo4jGraphClient:
    """Thin wrapper over the official neo4j driver. Lazily connects."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        schema: GraphSchema | None = None,
        *,
        _use_settings: bool = True,
        strict: bool = False,
        owner_id: int | None = None,
    ):
        # strict: a self-service session's graph (encrypted, public address
        # only), whose queries count against owner_id's call limits
        self.strict = strict
        self.owner_id = owner_id
        if _use_settings:
            settings = load_neo4j_settings()
            self.uri = uri or settings["uri"]
            self.user = user or settings["user"]
            self.password = password or settings["password"]
            self.database = database or settings["database"]
        else:
            settings = {"schema": {}}
            self.uri = uri or ""
            self.user = user or ""
            self.password = password or ""
            self.database = database or None
        # Schema precedence: explicit arg > file's `schema:` block > built-in defaults.
        if schema is None:
            known = GraphSchema().__dict__
            overrides = {k: v for k, v in settings["schema"].items() if k in known}
            schema = GraphSchema(**{**known, **overrides})
        self.schema = schema.validated()
        self._driver = None
        self._closed = False

    @classmethod
    def from_connection(cls, conn, policy=None) -> "Neo4jGraphClient":
        """Build a client purely from a session's GraphConnection (no neo4j.yaml).

        ``policy`` is an ``eltool.outbound.OutboundPolicy`` (default: ADMIN)."""
        schema = GraphSchema(
            node_label=conn.node_label, id_prop=conn.id_prop, rel_type=conn.rel_type,
            rel_prop=conn.rel_prop, name_prop=conn.name_prop,
            rel_include=list(conn.rel_include), rel_exclude=list(conn.rel_exclude),
        )
        strict = bool(policy and policy.strict)
        return cls(conn.uri, conn.user, conn.password, conn.database, schema,
                   _use_settings=False, strict=strict,
                   owner_id=policy.owner_id if strict else None)

    def ping(self) -> int:
        """Count nodes with the configured label; proves connectivity + schema."""
        L = self.schema.node_label
        rows = self._run(f"MATCH (n:{L}) RETURN count(n) AS c")
        return int(rows[0]["c"]) if rows else 0

    # ── connection ───────────────────────────────────────────────────────────
    def _driver_lazy(self):
        if self._closed:
            raise GraphError("graph client was closed")
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as e:  # pragma: no cover
                raise GraphError("neo4j driver not installed (pip install neo4j).") from e
            try:
                uri = check_neo4j_uri(self.uri, strict=self.strict)
            except UnsafeURLError as e:
                raise GraphError(str(e)) from e
            if self.strict:
                # a self-service graph: connect only to a checked address,
                # with TLS still verifying the original host name
                from eltool import pinning
                try:
                    # (the pinned driver has its own deadline for opening a
                    # connection; reads are bounded by _run_strict)
                    driver = pinning.neo4j_driver_pinned(
                        uri, (self.user, self.password), connection_timeout=10)
                except UnsafeURLError as e:
                    raise GraphError(str(e)) from e
                except Exception as e:
                    raise GraphDriverError(f"Could not connect to Neo4j at {self.uri}: {e}") from e
            try:
                if self.strict:
                    self._driver = driver
                else:
                    self._driver = GraphDatabase.driver(
                        uri, auth=(self.user, self.password), connection_timeout=10,
                    )
                self._driver.verify_connectivity()
            except Exception as e:
                self._driver = None
                raise GraphDriverError(f"Could not connect to Neo4j at {self.uri}: {e}") from e
        return self._driver

    def _run(self, cypher: str, **params) -> list[dict[str, Any]]:
        # A self-service graph: each query (with the connect it may need) takes
        # one of the owner's slots and counts against their hour. Admin: no-op
        # (a non-admin caller of an admin-made session counts against their
        # own limits). LimitExceeded is raised as is, never as a GraphError.
        strict = getattr(self, "strict", False)
        policy = OutboundPolicy(strict, getattr(self, "owner_id", None))
        with limits.outbound_call(policy):
            if not strict:
                driver = self._driver_lazy()
                try:
                    from neo4j import Query
                    query = Query(cypher, timeout=QUERY_TIMEOUT_SECONDS)
                    with driver.session(database=self.database) as sess:
                        return [r.data() for r in sess.run(query, **params)]
                except GraphError:
                    raise
                except Exception as e:
                    raise GraphDriverError(f"Cypher query failed: {e}") from e
            return self._run_strict(cypher, params)

    def _run_strict(self, cypher: str, params: dict) -> list[dict[str, Any]]:
        """A self-service query: the whole of it (connect, query, reading the
        records) within ``QUERY_TIMEOUT_SECONDS`` of wall-clock time, and the
        reply cut off past ``MAX_STRICT_RECORDS`` records or ``max_response_kb``."""
        from eltool import pinning
        with pinning.deadline(QUERY_TIMEOUT_SECONDS) as dl:
            # the driver opens its own sockets: cut them when the time is up
            dl.on_expire(lambda: _shutdown_driver_sockets(self._driver))
            try:
                driver = self._driver_lazy()
                from neo4j import Query
                query = Query(cypher, timeout=QUERY_TIMEOUT_SECONDS)
                with driver.session(database=self.database) as sess:
                    return _read_records(sess.run(query, **params), dl)
            except Exception as e:
                if dl.passed():
                    raise GraphError(limits.TOO_SLOW) from e
                if isinstance(e, GraphError):
                    raise
                raise GraphDriverError(f"Cypher query failed: {e}") from e

    def close(self) -> None:
        self._closed = True
        if self._driver is not None:
            try:
                self._driver.close()
            finally:
                self._driver = None

    # ── individual level: candidate neighborhood ─────────────────────────────
    def candidate_graph(self, ids: list[str], neighbor_limit: int = 25) -> GraphResult:
        """How the candidate CUIs connect to each other and to their 1-hop neighbors.

        Composite ids are matched through each of their parts (see ``id_parts``)."""
        m = _IdMap(list(ids)[:MAX_CANDIDATE_IDS])
        if not m.ids:
            return GraphResult()
        neighbor_limit = max(1, min(MAX_NEIGHBOR_LIMIT, int(neighbor_limit)))
        s = self.schema
        L, P, R, RP, N = s.node_label, s.id_prop, s.rel_type, s.rel_prop, s.name_prop
        rf, rparams = s.rel_filter("r")

        # Edges strictly among the candidate set (undirected match, dedup by ordering).
        among = self._run(
            f"MATCH (a:{L})-[r:{R}]-(b:{L}) "
            f"WHERE a.{P} IN $ids AND b.{P} IN $ids AND a.{P} < b.{P}{rf} "
            f"RETURN DISTINCT a.{P} AS source, b.{P} AS target, r.{RP} AS rel",
            ids=m.keys, **rparams,
        )
        # 1-hop neighbors of each candidate (excluding other candidates), capped.
        neigh = self._run(
            f"UNWIND $ids AS cid "
            f"MATCH (c:{L} {{{P}: cid}})-[r:{R}]-(n:{L}) "
            f"WHERE NOT n.{P} IN $ids{rf} "
            f"WITH cid, n, r LIMIT $lim "
            f"RETURN cid AS source, n.{P} AS target, r.{RP} AS rel, "
            f"n.{N} AS target_name",
            ids=m.keys, lim=neighbor_limit, **rparams,
        )
        lifted_neigh = [{**r, "source": a} for r in neigh for a in m.owners.get(r["source"], ())]
        return self._assemble(m.ids, m.lift(among), lifted_neigh)

    # ── names for a set of ids (so nodes show a human-readable label) ─────────
    def _names_for(self, ids: list[str]) -> dict[str, str]:
        """id -> human-readable name (from the schema's name_prop). Empty if none.

        A composite id gets the names of its parts that have a node, joined by " | "."""
        m = _IdMap(ids)
        if not m.ids:
            return {}
        s = self.schema
        L, P, N = s.node_label, s.id_prop, s.name_prop
        rows = self._run(
            f"MATCH (n:{L}) WHERE n.{P} IN $ids RETURN n.{P} AS id, n.{N} AS name",
            ids=m.keys,
        )
        by_key: dict[str, str] = {}
        for r in rows:                      # a code on several nodes: keep the first name
            if r.get("name"):
                by_key.setdefault(r["id"], r["name"])
        out: dict[str, str] = {}
        for i in m.ids:
            keys = id_parts(i)
            if keys[0] in by_key:
                out[i] = by_key[keys[0]]
            else:
                names = list(dict.fromkeys(by_key[k] for k in keys[1:] if k in by_key))
                if names:
                    out[i] = " | ".join(names)
        return out

    # ── document level: subgraph among accepted entities ─────────────────────
    def document_graph(self, cuis: list[str]) -> GraphResult:
        """Subgraph among the CUIs the human accepted across a document."""
        m = _IdMap(cuis)
        cuis = m.ids
        if not cuis:
            return GraphResult()
        s = self.schema
        L, P, R, RP = s.node_label, s.id_prop, s.rel_type, s.rel_prop
        rf, rparams = s.rel_filter("r")
        among = self._run(
            f"MATCH (a:{L})-[r:{R}]-(b:{L}) "
            f"WHERE a.{P} IN $ids AND b.{P} IN $ids AND a.{P} < b.{P}{rf} "
            f"RETURN DISTINCT a.{P} AS source, b.{P} AS target, r.{RP} AS rel",
            ids=m.keys, **rparams,
        )
        res = self._assemble(cuis, m.lift(among), [])
        # human-readable names for the accepted nodes (the `among` query only returns ids)
        names = self._names_for(cuis)
        # connection count per accepted node → drives the "isolated pick" flag.
        degree: dict[str, int] = {c: 0 for c in cuis}
        for e in res.edges:
            degree[e["source"]] = degree.get(e["source"], 0) + 1
            degree[e["target"]] = degree.get(e["target"], 0) + 1
        for n in res.nodes:
            n["degree"] = degree.get(n["id"], 0)
            n["isolated"] = degree.get(n["id"], 0) == 0
            if names.get(n["id"]):
                n["name"] = names[n["id"]]
        return res

    # ── automatic collective disambiguation ─────────────────────────────────
    def _edges_among(self, cuis: list[str]) -> list[tuple[str, str]]:
        """Undirected edges (as ordered pairs) among the given ids.

        Composite ids are linked through any of their parts; ids sharing a part are
        the same concept and never linked to each other."""
        m = _IdMap(cuis)
        if not m.ids:
            return []
        s = self.schema
        L, P, R = s.node_label, s.id_prop, s.rel_type
        rf, rparams = s.rel_filter("r")
        rows = self._run(
            f"MATCH (a:{L})-[r:{R}]-(b:{L}) "
            f"WHERE a.{P} IN $ids AND b.{P} IN $ids AND a.{P} < b.{P}{rf} "
            f"RETURN DISTINCT a.{P} AS source, b.{P} AS target",
            ids=m.keys, **rparams,
        )
        return sorted({(min(r["source"], r["target"]), max(r["source"], r["target"]))
                       for r in m.lift(rows)})

    def optimize_selection(
        self,
        mention_candidates: list[tuple[int, list]],
        fixed: dict[int, str] | None = None,
        pin_threshold: float = 0.90,
        switch_margin: float = 0.02,
        iterations: int = 1,
        labels: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        """
        Graph tie-breaking across a document -- the rule measured offline in
        eval/run_graph_scoring.py (docs/graph-scoring-findings.md).

        The graph re-ranks only candidates retrieval cannot tell apart:

        * an **exact tie** at the top (several ids share the top-1 score -- e.g. one
          name shared by many CUIs) is always eligible, however high the score;
          that is where nearly all of the measured gain is, so a confidence pin
          must not block it;
        * otherwise a mention is eligible only when its top-1 score is below
          ``pin_threshold``, and only candidates within ``switch_margin`` of it may
          win (wider margins lost accuracy on every dataset).

        Graph support of a candidate = the number of distinct anchor concepts it
        shares a relation with. Anchors are the other mentions' retrieval top-1 (or
        the human's accepted id for ``fixed`` mentions), excluding mentions with the
        same ``labels`` text: a repeat would only echo the mention's own top-1. A
        candidate replaces the top-1 only with strictly more support. Hub weighting
        and relation filtering were tested and not adopted (no robust gain).

        ``mention_candidates``: ``[(mention_idx, [(cui, score), ...]), ...]``,
        ranked by score descending. Bare ``[cui, ...]`` lists are accepted too
        (all score 0.0, i.e. one big tie: fully graph-decided).
        ``fixed``: mentions pinned to a CUI (already accepted by the human); they
        anchor but never move. ``iterations`` is accepted for compatibility; the
        rule is a single pass against fixed anchors, so it is ignored.
        """
        fixed = dict(fixed or {})
        labels = {k: _norm_label(v) for k, v in (labels or {}).items()}

        # normalise candidates to [(cui, score)], drop empties
        mc: list[tuple[int, list[tuple[str, float]]]] = []
        for idx, cands in mention_candidates:
            norm: list[tuple[str, float]] = []
            for c in cands:
                if isinstance(c, (tuple, list)):
                    cid, sc = (c[0], float(c[1] or 0.0) if len(c) > 1 else 0.0)
                else:
                    cid, sc = c, 0.0
                if cid:
                    norm.append((cid, sc))
            if norm:
                mc.append((idx, norm))
        candmap = dict(mc)
        order = [idx for idx, _ in mc]
        universe = sorted({cid for _, cands in mc for cid, _ in cands} | set(fixed.values()))
        empty = {"selections": {}, "edges_before": 0, "edges_after": 0, "changed": 0,
                 "pinned": 0, "free": 0, "nodes_queried": 0, "edges_found": 0,
                 "query_ms": 0.0, "iterations": 0}
        if not universe or not order:
            return empty

        # Neo4j edge query -- the expensive part; measure it explicitly.
        _t0 = time.perf_counter()
        edge_pairs = self._edges_among(universe)
        query_ms = (time.perf_counter() - _t0) * 1000.0
        adj: dict[str, set[str]] = defaultdict(set)
        for a, b in edge_pairs:
            adj[a].add(b)
            adj[b].add(a)

        # anchors: retrieval top-1 of every mention, the human's id for fixed ones
        anchor_of: dict[int, str] = {**fixed, **{idx: candmap[idx][0][0] for idx in order}}
        initial = {idx: candmap[idx][0][0] for idx in order}
        sel = dict(initial)

        free: list[int] = []
        for idx in order:
            cands = candmap[idx]
            top = cands[0][1]
            tied = [cid for cid, sc in cands if sc == top]
            if len(tied) > 1:
                eligible = tied                                  # exact tie: always
            elif top < pin_threshold:
                eligible = [cid for cid, sc in cands if top - sc <= switch_margin]
            else:
                continue                                         # confident and unique
            if len(eligible) < 2:
                continue
            free.append(idx)
            mine = labels.get(idx)
            anchors = {cid for j, cid in anchor_of.items()
                       if j != idx and not (mine and labels.get(j) == mine)}
            support = {cid: len((adj.get(cid, set()) & anchors) - {cid}) for cid in eligible}
            best = max(eligible, key=lambda c: support[c])      # max keeps the first on ties
            if support[best] > support[eligible[0]]:
                sel[idx] = best

        def internal_edges(values) -> int:
            vals = list({v for v in values})
            c = 0
            for i in range(len(vals)):
                ai = adj.get(vals[i], ())
                for j in range(i + 1, len(vals)):
                    if vals[j] in ai:
                        c += 1
            return c

        return {
            "selections": {str(idx): sel[idx] for idx in order},
            "edges_before": internal_edges(list(initial.values()) + list(fixed.values())),
            "edges_after": internal_edges(list(sel.values()) + list(fixed.values())),
            "changed": sum(1 for idx in order if sel[idx] != initial[idx]),
            "pinned": len(order) - len(free),    # mentions the graph may not move
            "free": len(free),                   # mentions with a tie the graph may break
            "nodes_queried": len(universe),      # candidate CUIs sent to Neo4j
            "edges_found": len(edge_pairs),      # edges Neo4j returned among them
            "query_ms": round(query_ms, 2),      # Neo4j edge-query latency
            "iterations": 1,
        }

    # ── shared assembly ──────────────────────────────────────────────────────
    def _assemble(self, ids: list[str], among, neigh) -> GraphResult:
        candidate_set = set(ids)
        node_ids = set(ids)
        names: dict[str, str] = {}
        # Collapse the two stored directions (e.g. mapped_to / mapped_from) into
        # a single undirected edge per pair, merging the distinct relation labels.
        pair_rels: dict[tuple[str, str], set[str]] = {}

        def add_edge(a: str, b: str, rel: str | None) -> None:
            if a == b:
                return
            key = (a, b) if a < b else (b, a)
            rels = pair_rels.setdefault(key, set())
            if rel:
                rels.add(rel)

        for row in among:
            add_edge(row["source"], row["target"], row.get("rel"))
        for row in neigh:
            tgt = row["target"]
            node_ids.add(tgt)
            if row.get("target_name"):
                names[tgt] = row["target_name"]
            add_edge(row["source"], tgt, row.get("rel"))

        edges = [
            {"source": a, "target": b,
             "rel": " / ".join(sorted(rels)), "rels": sorted(rels)}
            for (a, b), rels in pair_rels.items()
        ]
        nodes = [
            {"id": nid, "name": names.get(nid, nid), "is_candidate": nid in candidate_set}
            for nid in node_ids
        ]
        return GraphResult(nodes=nodes, edges=edges)
