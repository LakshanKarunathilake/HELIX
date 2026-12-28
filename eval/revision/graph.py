"""RQ2 (E1, E3): when candidates tie, does evidence from the document's graph help beyond simple facts about each concept?

  python -m eval.revision.graph picks        # results/tiebreak_picks.<dataset>.<split>.json for dev and test (no scoring)
  python -m eval.revision.graph run dev      # E1, E3, near ties on train and dev       -> results/graph.json["dev"]
  python -m eval.revision.graph run test     # the same script, scored once on test     -> results/graph.json["test"]

Document links of a candidate = number of distinct anchors it is related to (MRREL 2025AA without SIB, either direction).
Anchors = the first candidate (``core.top(row, 1)``) of every other mention of the document, leaving out mentions that
share the mention's normalised text or long form; an anchor that is the same concept (same id, id part or CUI) never counts.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from eval.debate.data import surfaces

from . import core

RESULTS = core.OUT / "results"
SHUFFLES, REWIRES = 20, 5
PIN, MARGIN = 0.90, 0.02


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -- graph and document context ---------------------------------------------------------------------------------------

def concept_graph(kb: dict) -> dict[str, set[str]]:
    """Undirected concept graph: two concepts are linked when any of their CUIs are related, unless they share an id part
    or a CUI (then they are the same concept)."""
    by_cui: dict[str, set[str]] = defaultdict(set)
    for c, xs in kb["cuis"].items():
        for x in xs:
            by_cui[x].add(c)
    adj: dict[str, set[str]] = defaultdict(set)
    for x, ys in kb["rel"].items():
        for y in ys:
            for a in by_cui.get(x, ()):
                for b in by_cui.get(y, ()):
                    if a != b and not core.id_parts(a) & core.id_parts(b) and not kb["cuis"][a] & kb["cuis"][b]:
                        adj[a].add(b)
                        adj[b].add(a)
    return dict(adj)


def links(c: str, anchors, adj: dict) -> float:
    """Related anchors of c; ``anchors`` is a set, or {anchor: probability} for the average over tied anchors."""
    near = adj.get(c, ())
    if isinstance(anchors, dict):
        return sum(w for a, w in anchors.items() if a in near)
    return sum(a in near for a in anchors)


class Context:
    """The mentions of one split by document, with their first candidate and tied leaders."""

    def __init__(self, rows: list[dict]):
        self.by_doc: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            self.by_doc[r["doc"]].append(r)
        self.surf = {r["id"]: surfaces(r) for r in rows}
        self.first = {r["id"]: (core.top(r, 1)[0][0] if r["cands"] else None) for r in rows}
        self.lead = {r["id"]: core.leaders(r) for r in rows}

    def _others(self, r: dict, doc: str | None):
        s = self.surf[r["id"]]
        return [j for j in self.by_doc[doc or r["doc"]]
                if j["id"] != r["id"] and self.first[j["id"]] and not self.surf[j["id"]] & s]

    def anchors(self, r: dict, doc: str | None = None) -> set[str]:
        return {self.first[j["id"]] for j in self._others(r, doc)}

    def soft_anchors(self, r: dict, doc: str | None = None) -> dict[str, float]:
        """Chance that each concept is among the anchors when every tied anchor is drawn at random. Mentions with the same
        query and type in a document share one tie order (core.neutral_order), so they are one draw."""
        groups = {(j["query"], j["type"]): self.lead[j["id"]] for j in self._others(r, doc)}
        miss: dict[str, float] = defaultdict(lambda: 1.0)
        for lead in groups.values():
            for a in lead:
                miss[a] *= 1 - 1 / len(lead)
        return {a: 1 - m for a, m in miss.items()}


def partners(rows: list[dict], seed: int) -> dict[str, str]:
    """Each document gets another document of similar size: documents sorted by size (random order among equal sizes),
    cut into blocks of ten, and rotated by one inside a shuffled block."""
    size = Counter(r["doc"] for r in rows)
    rng = random.Random(f"{core.SEED}:{seed}")
    docs = sorted(size, key=lambda d: (size[d], rng.random()))
    blocks = [docs[i:i + 10] for i in range(0, len(docs), 10)]
    if len(blocks) > 1 and len(blocks[-1]) < 2:
        blocks[-2] += blocks.pop()
    out = {}
    for b in blocks:
        rng.shuffle(b)
        out.update({d: b[(k + 1) % len(b)] for k, d in enumerate(b)})
    return out


def rewire(adj: dict[str, set[str]], seed: int, per_edge: int = 10) -> tuple[dict[str, set[str]], int]:
    """Degree-preserving random graph by double-edge swaps (per_edge successful swaps per edge)."""
    nodes = sorted(adj)
    ix = {c: i for i, c in enumerate(nodes)}
    n = len(nodes)
    edges = sorted({(min(ix[a], ix[b]), max(ix[a], ix[b])) for a in adj for b in adj[a]})
    u, v = [a for a, _ in edges], [b for _, b in edges]
    have = {a * n + b for a, b in edges}
    rng, m, done = random.Random(seed), len(edges), 0
    while done < per_edge * m:
        i, j = int(rng.random() * m), int(rng.random() * m)
        if i == j:
            continue
        a, b, c, d = u[i], v[i], u[j], v[j]
        if rng.random() < 0.5:
            c, d = d, c
        if a == d or c == b:
            continue
        e1, e2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        k1, k2 = e1[0] * n + e1[1], e2[0] * n + e2[1]
        if k1 == k2 or k1 in have or k2 in have:
            continue
        have.discard(u[i] * n + v[i])
        have.discard(u[j] * n + v[j])
        have.update((k1, k2))
        (u[i], v[i]), (u[j], v[j]) = e1, e2
        done += 1
    out: dict[str, set[str]] = defaultdict(set)
    for a, b in zip(u, v):
        out[nodes[a]].add(nodes[b])
        out[nodes[b]].add(nodes[a])
    return dict(out), done


# -- picks --------------------------------------------------------------------------------------------------------------

def pick(row: dict, value) -> str | None:
    """Largest value among the tied leaders; remaining ties in the neutral order. No tie: the first candidate."""
    order = [c for c, _ in core.top(row, len(core.leaders(row)))]
    return max(order, key=lambda c: (value(c), -order.index(c))) if order else None


def near_set(row: dict) -> list[str]:
    """Candidates of a near tie (Alg. 1): the first score is below PIN and not tied, the others within MARGIN (top ten)."""
    if len(core.leaders(row)) != 1 or row["cands"][0][1] >= PIN:
        return []
    top = core.top(row, 10)
    near = [c for c, s in top if top[0][1] - s <= MARGIN + 1e-9]
    return near if len(near) > 1 else []


def near_tie_pick(row: dict, support, degree) -> str | None:
    """Alg. 1 with degree on ties: an exact tie goes to the largest degree; on a near tie a later candidate wins only with
    strictly more document links than the first (equal links: larger degree, then the neutral order)."""
    if not row["cands"]:
        return None
    if len(core.leaders(row)) > 1:
        return pick(row, lambda c: degree(c) or 0)
    near = near_set(row)
    if not near:
        return core.top(row, 1)[0][0]
    s = lambda c: support(c) or 0
    best = max(near[1:], key=lambda c: (s(c), degree(c) or 0, -near.index(c)))
    return best if s(best) > s(near[0]) else near[0]


# -- conditional logit --------------------------------------------------------------------------------------------------

def fit_logit(sets: list[tuple[np.ndarray, np.ndarray]], ridge: float = 1e-3) -> np.ndarray:
    """Conditional logit over sets (features k x F, correct flags k); only sets with a correct and a wrong concept."""
    sets = [(x, h) for x, h in sets if h.any() and not h.all()]
    size = np.array([len(h) for _, h in sets])
    A, h = np.vstack([x for x, _ in sets]), np.concatenate([h for _, h in sets]).astype(float)
    start = np.r_[0, np.cumsum(size)[:-1]]

    def f(w):
        s = A @ w
        e = np.exp(s - np.repeat(np.maximum.reduceat(s, start), size))
        d, q = np.add.reduceat(e, start), np.add.reduceat(e * h, start)
        g = (A * (e / np.repeat(d, size) - e * h / np.repeat(q, size))[:, None]).sum(0)
        return -(np.log(q) - np.log(d)).sum() + ridge * w @ w, g + 2 * ridge * w

    return minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x


# -- features of one split ----------------------------------------------------------------------------------------------

def age_rank(cands: list[str]) -> dict[str, float]:
    """0 for the oldest (lowest id number) to 1 for the newest inside the set."""
    num = {c: int(re.sub(r"\D", "", c) or 0) for c in cands}
    order = sorted(cands, key=lambda c: num[c])
    return {c: (order.index(c) / (len(cands) - 1) if len(cands) > 1 else 0.0) for c in cands}


def features(rows: list[dict], kb: dict, adj: dict, shuffles: int = SHUFFLES) -> dict[str, dict[str, dict]]:
    """{mention id: {candidate: {names, degree, age, links, soft, other: [per shuffle]}}} for tied and near-tied mentions."""
    ctx, out = Context(rows), {}
    pairs = [partners(rows, s) for s in range(shuffles)]
    for r in rows:
        cand = core.leaders(r) if len(core.leaders(r)) > 1 else near_set(r)
        if not cand:
            continue
        a, soft = ctx.anchors(r), ctx.soft_anchors(r)
        others = [ctx.anchors(r, p[r["doc"]]) for p in pairs]
        age = age_rank(cand)
        out[r["id"]] = {c: {"names": kb["names"].get(c, 0), "degree": kb["degree"].get(c, 0), "age": age[c],
                            "links": links(c, a, adj), "soft": links(c, soft, adj),
                            "other": [links(c, o, adj) for o in others]} for c in cand}
    return out


def random_graph_links(rows: list[dict], feats: dict, adj: dict, key: str) -> None:
    ctx = Context(rows)
    for r in rows:
        if r["id"] in feats:
            a = ctx.anchors(r)
            for c, f in feats[r["id"]].items():
                f.setdefault(key, []).append(links(c, a, adj))


# -- scoring ----------------------------------------------------------------------------------------------------------

def tied(rows):
    return [r for r in rows if len(core.leaders(r)) > 1]


def values(rows: list[dict], value_of, gold: str = "gold") -> dict[str, float]:
    """{mention id: expected correctness}; value_of(row) -> function of a concept (ties: largest value, rest random)."""
    return {r["id"]: core.expected_pick(r, value_of(r), gold) for r in rows}


ID_SCORING = "acc_updated and acc_tied_updated: updated ids; acc_old: old ids"


def summary(rows: list[dict], split: str, new: dict, old: dict, ties: str, lists: str = "strong") -> dict:
    t = {r["id"] for r in tied(rows)}
    return {"split": split, "lists": lists, "tie_handling": ties, "id_scoring": ID_SCORING, "n": len(rows),
            "documents": len({r["doc"] for r in rows}), "n_tied": len(t),
            "acc_updated": 100 * sum(new.values()) / len(rows), "acc_old": 100 * sum(old.values()) / len(rows),
            "acc_tied_updated": 100 * sum(new[i] for i in t) / max(1, len(t))}


def stat(rows, a, b, label) -> dict:
    out = core.compare_values(rows, a, b)
    out.update(id_scoring="updated", comparison=label)
    return out


class Scaler:
    """log(1+x) then standardised with the training sets' mean and standard deviation; age is a rank, not logged."""

    def __init__(self, train_sets):
        X = np.vstack([x for x, _ in train_sets])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12

    def __call__(self, x):
        return (x - self.mu) / self.sd


COLS = ("names", "degree", "links", "other", "age", "random")


def raw_matrix(cands: list[str], f: dict, other_seed: int = 0, random_seed: int = 0) -> np.ndarray:
    get = lambda c: [math.log1p(f[c]["names"]), math.log1p(f[c]["degree"]), math.log1p(f[c]["links"]),
                     math.log1p(f[c]["other"][other_seed]), f[c]["age"],
                     math.log1p(f[c]["random"][random_seed]) if "random" in f[c] else 0.0]
    return np.array([get(c) for c in cands], float)


MODELS = {"names": ("names",), "degree": ("degree",), "names_degree": ("names", "degree"),
          "names_degree_links": ("names", "degree", "links"), "names_degree_otherlinks": ("names", "degree", "other"),
          "names_degree_age": ("names", "degree", "age"), "names_degree_age_links": ("names", "degree", "age", "links"),
          "names_degree_randomgraphlinks": ("names", "degree", "random")}


def tie_sets(rows, feats, gold="gold", **seeds):
    out = []
    for r in tied(rows):
        cands = core.leaders(r)
        out.append((r, cands, raw_matrix(cands, feats[r["id"]], **seeds), np.array([core.correct(c, r[gold]) for c in cands])))
    return out


def fit_models(train_rows, train_feats, other_seed=0, random_seed=0, only=None) -> tuple[dict, Scaler]:
    sets = [(x, h) for _, _, x, h in tie_sets(train_rows, train_feats, other_seed=other_seed, random_seed=random_seed)]
    scale = Scaler([(x, h) for x, h in sets if h.any() and not h.all()])
    sets = [(scale(x), h) for x, h in sets]
    weights = {}
    for name, cols in MODELS.items():
        if only and name != only:
            continue
        idx = [COLS.index(c) for c in cols]
        weights[name] = (idx, fit_logit([(x[:, idx], h) for x, h in sets]))
    return weights, scale


def model_values(rows, feats, model, scale, gold="gold", **seeds) -> dict[str, float]:
    idx, w = model
    score = {}
    for r, cands, x, _ in tie_sets(rows, feats, **seeds):
        score[r["id"]] = dict(zip(cands, scale(x)[:, idx] @ w))
    return values(rows, lambda r: (score[r["id"]].get if r["id"] in score else (lambda c: 0)), gold)


# -- the main runs ------------------------------------------------------------------------------------------------------

def load_split(ds, split, kb, adj, shuffles=SHUFFLES):
    rows = core.load(ds, split)
    t = time.time()
    feats = features(rows, kb, adj, shuffles)
    log(f"{ds} {split}: {len(rows)} mentions, {len(tied(rows))} tied, features of {len(feats)} in {time.time() - t:.0f}s")
    return rows, feats


def picks():
    """Picks of every tie-breaker for dev and test (no gold is read for this)."""
    kb = core.load_kb("medmentions")
    adj = concept_graph(kb)
    train, tf = load_split("medmentions", "train", kb, adj, shuffles=1)
    weights, scale = fit_models(train, tf)
    for ds in core.DATASETS:
        kb = core.load_kb(ds)
        adj = concept_graph(kb)
        for split in ("dev", "test"):
            rows, feats = load_split(ds, split, kb, adj, shuffles=1)
            out = {}
            for r in rows:
                f = feats.get(r["id"], {})
                deg = lambda c: kb["degree"].get(c, 0)
                sc = {}
                if len(core.leaders(r)) > 1:
                    cands = core.leaders(r)
                    x = scale(raw_matrix(cands, f))
                    for name in ("names_degree", "names_degree_links"):
                        idx, w = weights[name]
                        sc[name] = dict(zip(cands, x[:, idx] @ w))
                out[r["id"]] = {
                    "names": pick(r, lambda c: kb["names"].get(c, 0)), "degree": pick(r, deg),
                    "doclinks": pick(r, lambda c: f[c]["links"] if c in f else 0),
                    "names_degree": pick(r, lambda c: sc.get("names_degree", {}).get(c, 0)),
                    "names_degree_links": pick(r, lambda c: sc.get("names_degree_links", {}).get(c, 0)),
                    "near_tie_rule": near_tie_pick(r, lambda c: f[c]["links"] if c in f else 0, deg)}
            path = RESULTS / f"tiebreak_picks.{ds}.{split}.json"
            path.write_text(json.dumps(out))
            log("wrote", path)
    return weights


def e1(ds, split, rows, feats, kb) -> dict:
    """Tie-breakers, expected accuracy with remaining ties at random."""
    num = lambda c: int(re.sub(r"\D", "", c) or 0)
    f = lambda r, k: (lambda c: feats[r["id"]][c][k]) if r["id"] in feats and len(core.leaders(r)) > 1 else (lambda c: 0)
    methods = {"newest": lambda r: num, "random": lambda r: (lambda c: 0), "names": lambda r: (lambda c: kb["names"].get(c, 0)),
               "degree": lambda r: (lambda c: kb["degree"].get(c, 0)), "oldest": lambda r: (lambda c: -num(c)),
               "doclinks": lambda r: f(r, "links"), "doclinks_avg_tied_anchors": lambda r: f(r, "soft")}
    out, val = {}, {}
    for name, v in methods.items():
        val[name] = values(rows, v)
        out[name] = summary(rows, split, val[name], values(rows, v, "gold_old"), f"{name}, rest random (expected)")
    per, per_old = [], []
    for s in range(SHUFFLES):
        g = lambda r: (lambda c: feats[r["id"]][c]["other"][s]) if r["id"] in feats and len(core.leaders(r)) > 1 else (lambda c: 0)
        per.append(values(rows, g))
        per_old.append(values(rows, g, "gold_old"))
    val["otherdoc_links"] = {i: np.mean([p[i] for p in per]) for i in per[0]}
    out["otherdoc_links"] = summary(rows, split, val["otherdoc_links"], {i: np.mean([p[i] for p in per_old]) for i in per_old[0]},
                                    f"links to another document's anchors, mean of {SHUFFLES} shuffles, rest random")
    accs = [100 * sum(p.values()) / len(rows) for p in per]
    out["otherdoc_links"].update(shuffle_min=min(accs), shuffle_max=max(accs))
    if ds == "medmentions":
        as_returned = sum(core.correct(r["cands"][0][0], r["gold_old"]) for r in rows if r["cands"]) / len(rows)
        out["newest"]["check_as_returned_first_old_ids"] = 100 * as_returned
    stats = {f"{m}_vs_random": stat(rows, val[m], val["random"], f"{m} - random")
             for m in val if m != "random" and tied(rows)}
    if tied(rows):
        stats["doclinks_vs_otherdoc_links"] = stat(rows, val["doclinks"], val["otherdoc_links"], "doclinks - otherdoc (mean)")
    return {"methods": out, "stats": stats}, val


def e3(train, tfeat, rows, feats, split) -> tuple[dict, dict]:
    weights, scale = fit_models(train, tfeat)
    out, val = {}, {}
    for name, model in weights.items():
        if name == "names_degree_randomgraphlinks":
            continue
        val[name] = model_values(rows, feats, model, scale)
        out[name] = summary(rows, split, val[name], model_values(rows, feats, model, scale, "gold_old"),
                            "fitted conditional logit, equal scores at random")
        out[name]["weights"] = dict(zip([COLS[i] for i in model[0]], map(float, model[1])))
    # other-document links and random graphs over all seeds
    for key, seeds, label in (("other", SHUFFLES, "names_degree_otherlinks"), ("random", REWIRES, "names_degree_randomgraphlinks")):
        accs, per = [], []
        for s in range(seeds):
            kw = {"other_seed": s} if key == "other" else {"random_seed": s}
            w, sc = fit_models(train, tfeat, only=label, **kw)
            v = model_values(rows, feats, w[label], sc, **kw)
            per.append(v)
            if s == 0:
                w0 = dict(zip([COLS[i] for i in w[label][0]], map(float, w[label][1])))
            accs.append(100 * sum(v.values()) / len(rows))
        val[label] = {i: np.mean([p[i] for p in per]) for i in per[0]}
        out[label] = summary(rows, split, val[label], {i: 0.0 for i in val[label]}, f"fitted, mean of {seeds} seeds")
        out[label].pop("acc_old")
        out[label].update(seed_min=min(accs), seed_max=max(accs), weights_seed0=w0)
    t = tied(rows)
    out["train_sets_fitted"] = sum(h.any() and not h.all() for *_, h in tie_sets(train, tfeat))
    stats = {"links_vs_names_degree": stat(rows, val["names_degree_links"], val["names_degree"], "n+d+links - n+d"),
             "links_vs_names_degree_on_tied": stat(t, val["names_degree_links"], val["names_degree"], "n+d+links - n+d, tied only"),
             "links_vs_otherlinks": stat(rows, val["names_degree_links"], val["names_degree_otherlinks"], "n+d+links - n+d+otherlinks"),
             "links_vs_randomgraph": stat(rows, val["names_degree_links"], val["names_degree_randomgraphlinks"], "n+d+links - n+d+random-graph links"),
             "age_links_vs_age": stat(rows, val["names_degree_age_links"], val["names_degree_age"], "n+d+age+links - n+d+age")}
    return {"models": out, "stats": stats}, val


def near_ties(ds, split, rows, feats, kb) -> dict:
    deg = lambda c: kb["degree"].get(c, 0)
    sup = lambda r, s=None: ((lambda c: feats[r["id"]][c]["links"] if s is None else feats[r["id"]][c]["other"][s])
                             if r["id"] in feats else (lambda c: 0))
    first = {r["id"]: (core.top(r, 1)[0][0] if r["cands"] else None) for r in rows}
    rule = {r["id"]: near_tie_pick(r, sup(r), deg) for r in rows}
    degree = {r["id"]: pick(r, deg) for r in rows}
    eligible = sum(bool(near_set(r)) for r in rows)
    out = {"split": split, "lists": "strong", "tie_handling": "exact ties by degree then neutral order; near ties by Alg. 1",
           "id_scoring": "updated", "n": len(rows), "documents": len({r["doc"] for r in rows}), "near_tie_mentions": eligible,
           "vs_first": core.compare(rows, rule, first), "vs_degree_only": core.compare(rows, rule, degree),
           "vs_first_old_ids": core.compare(rows, rule, first, "gold_old")}
    ctrl, ok = [], lambda p, r: float(core.correct(p[r["id"]], r["gold"]))
    for s in range(SHUFFLES):
        ctrl.append({r["id"]: near_tie_pick(r, sup(r, s), deg) for r in rows})
    cval = {r["id"]: np.mean([ok(c, r) for c in ctrl]) for r in rows}
    accs = [100 * sum(ok(c, r) for r in rows) / len(rows) for c in ctrl]
    out["otherdoc_control"] = {"acc_mean": float(np.mean(accs)), "acc_min": min(accs), "acc_max": max(accs),
                               "real_vs_control": core.compare_values(rows, {r["id"]: ok(rule, r) for r in rows}, cval)}
    return out


def correlations(rows, kb) -> dict:
    pooled, within = [], []
    for r in tied(rows):
        c = core.leaders(r)
        n, d = [kb["names"].get(x, 0) for x in c], [kb["degree"].get(x, 0) for x in c]
        pooled += list(zip(n, d))
        if len(c) > 2 and len(set(n)) > 1 and len(set(d)) > 1:
            within.append(spearmanr(n, d)[0])
    allc = [(kb["names"][x], kb["degree"][x]) for x in kb["names"]]
    return {"spearman_tied_candidates_pooled": float(spearmanr(*zip(*pooled))[0]),
            "spearman_within_tied_sets_mean": float(np.mean(within)), "tied_sets_used": len(within),
            "spearman_all_kb_concepts": float(spearmanr(*zip(*allc))[0]), "kb_concepts": len(allc)}


def save(key, value):
    path = RESULTS / "graph.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1, default=float))
    log("saved", key)


def run(split: str):
    res = {}
    kb = core.load_kb("medmentions")
    adj = concept_graph(kb)
    train, tfeat = load_split("medmentions", "train", kb, adj)
    rows, feats = load_split("medmentions", split, kb, adj)
    for s in range(REWIRES):
        t = time.time()
        radj, swaps = rewire(adj, seed=core.SEED + s)
        random_graph_links(train, tfeat, radj, "random")
        random_graph_links(rows, feats, radj, "random")
        res.setdefault("random_graph", []).append({"seed": core.SEED + s, "swaps": swaps,
                                                   "edges": sum(map(len, adj.values())) // 2})
        log(f"random graph {s}: {swaps} swaps, {time.time() - t:.0f}s")
    if split == "dev":
        res["e1_train_medmentions"] = e1("medmentions", "train", train, tfeat, kb)[0]
    res["e1_medmentions"], v1 = e1("medmentions", split, rows, feats, kb)
    # E1 on the random graph: document links counted on each rewired graph
    rg = []
    for s in range(REWIRES):
        v = values(rows, lambda r: (lambda c: feats[r["id"]][c]["random"][s]) if r["id"] in feats and len(core.leaders(r)) > 1 else (lambda c: 0))
        rg.append(v)
    rv = {i: np.mean([p[i] for p in rg]) for i in rg[0]}
    res["e1_medmentions"]["random_graph_doclinks"] = {"acc_mean": 100 * sum(rv.values()) / len(rows),
                                                      "acc_per_seed": [100 * sum(p.values()) / len(rows) for p in rg],
                                                      "doclinks_vs_random_graph": stat(rows, v1["doclinks"], rv, "doclinks - random-graph doclinks")}
    res["e3_medmentions"], v3 = e3(train, tfeat, rows, feats, split)
    res["correlations_medmentions"] = correlations(rows, kb)
    res["correlations_medmentions"]["split"] = split
    res["near_ties"] = {"medmentions": near_ties("medmentions", split, rows, feats, kb)}
    for ds in ("bc5cdr-dis", "bc5cdr-chem"):
        bkb = core.load_kb(ds)
        badj = concept_graph(bkb)
        brows, bfeats = load_split(ds, split, bkb, badj)
        res[f"e1_{ds}"] = e1(ds, split, brows, bfeats, bkb)[0]
        res["near_ties"][ds] = near_ties(ds, split, brows, bfeats, bkb)
    if split == "test":
        fam = {"medmentions_ties_names_degree_links_vs_names_degree": res["e3_medmentions"]["stats"]["links_vs_names_degree"]["p"],
               "medmentions_ties_doclinks_vs_random": res["e1_medmentions"]["stats"]["doclinks_vs_random"]["p"],
               "bc5cdr-dis_near_tie_rule_vs_first": res["near_ties"]["bc5cdr-dis"]["vs_first"]["p"]}
        res["family_B"] = {"p": fam, "holm": core.holm(fam)}
    save(split, res)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "picks":
        picks()
    elif cmd == "run":
        assert sys.argv[2] in ("dev", "test")
        run(sys.argv[2])
