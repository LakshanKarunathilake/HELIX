#!/usr/bin/env python3
"""Point study sessions at their search server and graph, in place, and switch on the
questions after each decision.

The study sessions are built before the search server and the graph exist. This sets
them afterwards without rebuilding (a rebuild would lose the annotations): the search
server's address and headers on every session of a prefix, and the Neo4j connection
on the sessions that have the graph on (condition C3). ``--collect-feedback`` makes every
session of the prefix ask for the main reason and the confidence after each decision, and
record which panels were opened. ``--type-col`` and ``--expand-abbreviations`` turn on the
search inside the mention's type and by an abbreviation's long form. Nothing else in a session.json changes. It needs nothing from HELIX, so it can run in the api container:

    ./hc exec -T api python - --prefix study3 --kb-url http://kb-study:8765/query \
        --kb-headers '{"Authorization": "Bearer ..."}' \
        --graph-uri bolt://neo4j-study:7687 < scripts/set_study_connections.py

The Neo4j password is read from $STUDY_GRAPH_PASSWORD, never from an argument.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def apply(sessions_dir: Path, prefix: str, *, kb_url: str | None = None,
          kb_headers: str | None = None, graph: dict | None = None,
          collect_feedback: bool = False, type_col: str | None = None,
          expand_abbreviations: bool = False) -> list[str]:
    """Update every ``<prefix>-*`` session; returns the names changed."""
    changed = []
    for path in sorted(Path(sessions_dir).glob(f"{prefix}-*/session.json")):
        cfg = json.loads(path.read_text())
        before = json.dumps(cfg, sort_keys=True)
        for kb in cfg.get("kbs", []):
            if kb_url:
                kb["endpoint_url"] = kb_url
            if kb_headers is not None:
                kb["headers"] = kb_headers
            if type_col:
                kb["search_in_type"] = True
            if expand_abbreviations:
                kb["expand_abbreviations"] = True
        if type_col:
            cfg["entity_type_col"] = type_col
        if graph is not None and cfg.get("enable_graph"):
            cfg["graph"] = graph
        if collect_feedback:
            cfg["collect_feedback"] = True
        if json.dumps(cfg, sort_keys=True) != before:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cfg, indent=2))
            tmp.replace(path)
            changed.append(path.parent.name)
    return changed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sessions-dir", default="/app/sessions")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--kb-url")
    ap.add_argument("--kb-headers", help='JSON object, e.g. \'{"Authorization": "Bearer x"}\'')
    ap.add_argument("--graph-uri")
    ap.add_argument("--graph-user", default="neo4j")
    ap.add_argument("--graph-database")
    ap.add_argument("--collect-feedback", action="store_true",
                    help="ask for reason and confidence after each decision")
    ap.add_argument("--type-col", help="input column with the mention's type; searches inside it")
    ap.add_argument("--expand-abbreviations", action="store_true",
                    help="search with the long form the document defines")
    args = ap.parse_args(argv)
    if args.kb_headers is not None:
        try:
            if not isinstance(json.loads(args.kb_headers), dict):
                raise ValueError
        except ValueError:
            ap.error("--kb-headers must be a JSON object")
    graph = None
    if args.graph_uri:
        password = os.environ.get("STUDY_GRAPH_PASSWORD", "")
        if not password:
            ap.error("--graph-uri needs the password in $STUDY_GRAPH_PASSWORD")
        graph = {"uri": args.graph_uri, "user": args.graph_user, "password": password,
                 "database": args.graph_database, "node_label": "Concept", "id_prop": "cui",
                 "rel_type": "RELATES_TO", "rel_prop": "rel", "name_prop": "name"}
    names = apply(Path(args.sessions_dir), args.prefix, kb_url=args.kb_url,
                  kb_headers=args.kb_headers, graph=graph, collect_feedback=args.collect_feedback,
                  type_col=args.type_col, expand_abbreviations=args.expand_abbreviations)
    print(f"updated {len(names)} session(s)" + (": " + ", ".join(names) if names else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
