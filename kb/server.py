#!/usr/bin/env python3
"""
SAPBERT KB REST server for ELTool.

QUICK START (run from the ELTool root):

    python kb/server.py

Configuration is read from kb/config.yaml. CLI flags and environment
variables override the file values when supplied.

CLI overrides:
    python kb/server.py --config kb/config.yaml   # explicit config path
    python kb/server.py --index_path /other/index --port 9000

Environment variable overrides:
    KB_CONFIG       path to a different config file
    KB_INDEX_PATH   index prefix path
    KB_ADAPTER_PATH local adapter directory
    KB_ADAPTER_NAME HF Hub adapter name
    KB_HOST         bind host
    KB_PORT         port
    KB_AUTH_TOKEN   if set, every route except /health needs 'Authorization: Bearer <token>'
    KB_THREADS      waitress worker threads (default 8)
    KB_NPROBE       index lists searched per query. 0 (default) = all, an exact search; fewer is
                    faster but can miss the nearest names. No effect on a flat index.
    KB_CACHE_MAX    cached query results per search strand (default 5000, 0 disables)

─────────────────────────────────────────────────────────────────────────────
HTTP API

  POST /query
      Body:    {"label": "<mention>", "top_k": <int>, "type": "<optional entity type>"}
      Returns: {"results": [{"id": "...", "label": "...", "score": 0.97,
                             "aliases": [...], "rank": 1}, ...]}

  GET  /health       — liveness + index stats
  GET  /entity/<id>  — look up one entity by id

─────────────────────────────────────────────────────────────────────────────
ELTool KB config (Configure → Add KB):
    Endpoint URL      http://127.0.0.1:8765/query
    Method            POST
    request_template  {"label": "{label}", "top_k": {top_k}}
    response_path     results
    id_field          id
    label_field       label
    score_field       score
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

from flask import Flask, jsonify, request

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required: pip install pyyaml")

# ── importable from any cwd ─────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "kb"))

from search_sapbert_index import DEFAULT_NPROBE, SAPBERTIndexSearcher  # noqa: E402
from lexical_search import LexicalSearcher             # noqa: E402
from auth import install_bearer_auth                   # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Silence Werkzeug's per-request access log ("POST /query/dense HTTP/1.1 200").
# During bulk annotation this fires tens of thousands of times and its synchronous
# I/O dominates throughput. Set KB_ACCESS_LOG=1 to restore it for debugging.
if os.environ.get("KB_ACCESS_LOG", "0") != "1":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

app = Flask(__name__)
searcher: SAPBERTIndexSearcher | None = None
lexical:  LexicalSearcher | None = None

# ── query-result cache ───────────────────────────────────────────────────────
# The costly step is the SAPBERT embedding + FAISS (or BM25) search. Identical
# text queries recur constantly — the same mention appears across a corpus, and
# bulk auto-annotation re-asks for it every time — so we memoise results in a
# bounded LRU. The index is immutable for a server run, so cached entries never
# go stale (restart, or POST /cache/clear, to invalidate). One cache per strand,
# keyed by (label, top_k, type filter). Size-bounded by KB_CACHE_MAX entries (0 disables).
_CACHE_MAX = int(os.environ.get("KB_CACHE_MAX", "5000"))
MAX_LABEL_CHARS = 256
MAX_TYPE_CHARS = 100
MAX_BODY_BYTES = 64 * 1024     # far above any query body
_dense_cache: "OrderedDict[tuple, list]" = OrderedDict()
_lex_cache: "OrderedDict[tuple, list]" = OrderedDict()
_cache_lock = threading.Lock()
_cache_stats = {"dense_hit": 0, "dense_miss": 0, "lex_hit": 0, "lex_miss": 0}


def _cached_search(cache: "OrderedDict", strand: str, search_fn, label: str, top_k: int,
                   *extra) -> list:
    """Serialized results for (label, top_k, *extra), memoised with a bounded LRU."""
    if _CACHE_MAX <= 0:
        return [_result_to_eltool(r) for r in search_fn(label, top_k, *extra)]
    key = (label, top_k, *extra)
    with _cache_lock:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            _cache_stats[strand + "_hit"] += 1
            return hit
        _cache_stats[strand + "_miss"] += 1
    results = [_result_to_eltool(r) for r in search_fn(label, top_k, *extra)]
    with _cache_lock:
        cache[key] = results
        while len(cache) > _CACHE_MAX:
            cache.popitem(last=False)
    return results
LEX_THRESHOLD = 8  # used only in main() to log info; /query always uses FAISS

_DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


# ── config loading ───────────────────────────────────────────────────────────

def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_config(args: argparse.Namespace) -> dict:
    """Merge config.yaml → env vars → CLI flags (highest priority wins)."""
    config_path = Path(args.config) if args.config else Path(os.environ.get("KB_CONFIG", _DEFAULT_CONFIG))
    cfg = _load_yaml(config_path)
    logger.info(f"Loaded config from {config_path}")

    # Resolved values: file → env → CLI
    index_path   = (args.index_path
                    or os.environ.get("KB_INDEX_PATH")
                    or cfg.get("index", {}).get("path", ""))
    adapter_path = (args.adapter_path
                    or os.environ.get("KB_ADAPTER_PATH")
                    or cfg.get("adapter", {}).get("path"))
    adapter_name = (args.adapter_name
                    or os.environ.get("KB_ADAPTER_NAME")
                    or cfg.get("adapter", {}).get("name"))
    host         = (args.host
                    or os.environ.get("KB_HOST")
                    or cfg.get("server", {}).get("host", "127.0.0.1"))
    port         = (args.port
                    or int(os.environ.get("KB_PORT", 0))
                    or cfg.get("server", {}).get("port", 8765))

    nprobe       = int(os.environ.get("KB_NPROBE")
                       or cfg.get("search", {}).get("nprobe")
                       or DEFAULT_NPROBE)
    if nprobe < 0:
        sys.exit("ERROR: KB_NPROBE / search.nprobe must be 0 (all lists) or more.")

    return dict(
        nprobe=nprobe,
        index_path=index_path,
        adapter_path=adapter_path or None,
        adapter_name=adapter_name or None,
        host=host,
        port=int(port),
    )


# ── helpers ──────────────────────────────────────────────────────────────────

def _result_to_eltool(result: dict) -> dict:
    """Normalise one search result; include full alias list for disambiguation."""
    all_aliases   = result.get("all_aliases") or result.get("aliases") or []
    primary_alias = result.get("primary_alias") or (all_aliases[0] if all_aliases else "")
    matched_alias = result.get("processed_text") or primary_alias  # the variant that was embedded
    label         = primary_alias or result.get("entity_id", "")
    return {
        "id":              result.get("entity_id", ""),
        "label":           label,
        "score":           result.get("similarity_score"),
        "matched_alias":   matched_alias,
        "aliases":         all_aliases,
        "semantic_groups": result.get("semantic_groups") or "",
        "semantic_types":  result.get("semantic_types") or "",
        "definition":      result.get("definition") or "",
        "rank":            result.get("rank"),
    }


# ── routes ───────────────────────────────────────────────────────────────────

def _dense_fn(label, k, type_key=None):
    return searcher.search(label, k=k, return_scores=True, entity_type=type_key)


def _dense_response(label, top_k):
    """Dense results; ``type_filter`` tells the caller which filter was applied, if any."""
    body = request.get_json(force=True, silent=True) or {}
    given = str(body.get("type") or "")[:MAX_TYPE_CHARS]
    type_key = searcher.type_key(given) if given else None
    results = _cached_search(_dense_cache, "dense", _dense_fn, label, top_k,
                             *([type_key] if type_key else []))
    return jsonify({"results": results, "type_filter": type_key})


def _lex_fn(label, k):
    return lexical.search(label, k=k)


def _read_query():
    """``(label, top_k, None)`` from the request body, else ``(None, None, error)``."""
    def bad(message):
        return None, None, (jsonify({"error": message}), 400)

    body = request.get_json(force=True, silent=True) or {}
    if not isinstance(body, dict):
        return bad("the body must be a JSON object")
    label = str(body.get("label", "")).strip()
    try:
        top_k = int(body.get("top_k", 10))
    except (TypeError, ValueError, OverflowError):
        return bad("top_k must be a whole number")
    if not label:
        return bad("label is required")
    if len(label) > MAX_LABEL_CHARS:
        return bad(f"label must be at most {MAX_LABEL_CHARS} characters")
    if not (1 <= top_k <= 100):
        return bad("top_k must be 1–100")
    return label, top_k, None


@app.post("/query")
def query():
    label, top_k, error = _read_query()
    if error:
        return error

    try:
        return _dense_response(label, top_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Search failed")
        return jsonify({"error": str(exc)}), 500


@app.post("/query/dense")
def query_dense():
    """Always uses FAISS dense search regardless of query length."""
    label, top_k, error = _read_query()
    if error:
        return error

    try:
        return _dense_response(label, top_k)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Dense search failed")
        return jsonify({"error": str(exc)}), 500


@app.post("/query/lexical")
def query_lexical():
    """Always uses lexical search regardless of query length. Useful for testing."""
    label, top_k, error = _read_query()
    if error:
        return error
    if lexical is None:
        return jsonify({"error": "lexical index not initialised"}), 503

    try:
        return jsonify({"results": _cached_search(_lex_cache, "lex", _lex_fn, label, top_k)})
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lexical search failed")
        return jsonify({"error": str(exc)}), 500


@app.post("/cache/clear")
def cache_clear():
    with _cache_lock:
        _dense_cache.clear(); _lex_cache.clear()
        for k in _cache_stats: _cache_stats[k] = 0
    return jsonify({"ok": True})


@app.get("/health")
def health():
    if searcher is None or searcher.index is None:
        return jsonify({"status": "not_ready"}), 503
    with _cache_lock:
        cache = {**_cache_stats, "dense_entries": len(_dense_cache),
                 "lex_entries": len(_lex_cache), "max_entries": _CACHE_MAX}
    return jsonify({
        "status": "ok",
        "index":   searcher.get_index_stats(),
        "lexical": lexical.get_stats() if lexical else None,
        "cache":   cache,
    })


@app.get("/entity/<entity_id>")
def get_entity(entity_id: str):
    try:
        ent = searcher.get_entity_by_id(entity_id)
        if ent is None:
            return jsonify({"error": f"'{entity_id}' not found"}), 404
        return jsonify(ent)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SAPBERT KB REST server for ELTool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config",       default=None, metavar="FILE",
                   help=f"Config file path (default: kb/config.yaml). Env: KB_CONFIG")
    p.add_argument("--index_path",   default=None, metavar="PATH",
                   help="Override index.path from config. Env: KB_INDEX_PATH")
    p.add_argument("--adapter_path", default=None, metavar="PATH",
                   help="Override adapter.path from config. Env: KB_ADAPTER_PATH")
    p.add_argument("--adapter_name", default=None, metavar="NAME",
                   help="Override adapter.name from config. Env: KB_ADAPTER_NAME")
    p.add_argument("--host",         default=None,
                   help="Override server.host from config. Env: KB_HOST")
    p.add_argument("--port",         default=None, type=int,
                   help="Override server.port from config. Env: KB_PORT")
    return p.parse_args()


# ── entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    global searcher, lexical, LEX_THRESHOLD
    args = _parse_args()
    cfg  = _resolve_config(args)

    if not cfg["index_path"]:
        sys.exit(
            "ERROR: index path is not set.\n"
            "Edit index.path in kb/config.yaml, or pass --index_path <prefix>."
        )

    logger.info("Initialising SAPBERTIndexSearcher …")
    searcher = SAPBERTIndexSearcher(
        adapter_path=cfg["adapter_path"],
        adapter_name=cfg["adapter_name"],
    )

    searcher.nprobe = cfg.get("nprobe", DEFAULT_NPROBE)
    logger.info(f"Loading index: {cfg['index_path']}")
    index_cfg = searcher.load_index(cfg["index_path"])
    searcher.warm_up()  # load the model before the port opens
    logger.info(
        f"Index ready — {len(searcher.metadata):,} entities | "
        f"model: {index_cfg.get('model_name')} | "
        f"adapter: {'ON' if searcher.use_adapter else 'OFF'}"
    )

    # Build lexical index from the same metadata (no extra files needed)
    config_path = Path(args.config) if args.config else Path(os.environ.get("KB_CONFIG", _DEFAULT_CONFIG))
    lex_cfg     = _load_yaml(config_path).get("lexical", {})
    if lex_cfg.get("enabled", True):
        logger.info("Building lexical index …")
        lexical = LexicalSearcher(searcher, lex_cfg)
        logger.info("Lexical index ready.")
    else:
        logger.warning("Lexical search is DISABLED in config (lexical.enabled: false). "
                       "POST /query/lexical will return 503.")

    logger.info(f"Server starting on http://{cfg['host']}:{cfg['port']}")
    install_bearer_auth(app, os.environ.get("KB_AUTH_TOKEN"))
    if os.environ.get("KB_AUTH_TOKEN"):
        logger.info("Bearer auth enabled (every route except /health).")

    import waitress  # imported here so tools that only import this module don't need it
    waitress.serve(app, host=cfg["host"], port=cfg["port"],
                   threads=int(os.environ.get("KB_THREADS", "8")),
                   max_request_body_size=MAX_BODY_BYTES)


if __name__ == "__main__":
    main()
