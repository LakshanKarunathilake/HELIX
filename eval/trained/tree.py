"""Tree re-ranker (eval/revision/PROTOCOL-2.md, method T): gradient-boosted trees over the first candidates of the exact-search
lists, one model per corpus. Fitted on the training split; the development split only checks it, and the answers of the
test split are removed before anything else.

  python -m eval.trained.tree tune <dataset>      # cross-validation on train -> round2/tree.<dataset>.settings.json
  python -m eval.trained.tree predict <dataset>   # -> round2/tree.<dataset>.{dev,test}.pkl {mention: {concept: probability}}
  python -m eval.trained.tree documents <dataset> # how many annotated documents a smaller version needs (train and dev)
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from eval.revision import core, graph

SEED, FOLDS, POOL = 20261218, 5, 30
OUT = core.OUT / "round2"
FEATURES = ("score", "rank", "gap_top", "gap_next", "tied", "tie_size", "log_names", "log_degree", "doc_links", "type",
            "raw_is_name", "query_is_name", "expanded", "chars", "prior", "mem_share", "mem_seen", "word", "trigram")


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def trigrams(s: str) -> set[str]:
    padded = f"  {s} "
    return {padded[i:i + 3] for i in range(len(s) + 2)}


def read_names(dataset: str, need: set[str]) -> dict[str, set[str]]:
    """{concept: its normalised names} for the candidates."""
    names: dict[str, set[str]] = defaultdict(set)
    if dataset == "medmentions":
        csv.field_size_limit(10 ** 9)
        with open(core.MAIN / "eval/out/umls_full.dict.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["CUI"] in need:
                    names[row["CUI"]] = {norm(x) for x in row["Terms"].split("||")}
        return names
    by_code: dict[str, set[str]] = defaultdict(set)
    for c in need:
        for p in core.id_parts(c):
            by_code[p].add(c)
    with open(core.META / "MRCONSO.RRF", encoding="utf-8") as f:      # as build_lists.py: every MSH and OMIM name
        for line in f:
            if "|MSH|" in line or "|OMIM|" in line:
                x = line.split("|")
                if x[11] in ("MSH", "OMIM") and x[13] in by_code:
                    for c in by_code[x[13]]:
                        names[c].add(norm(x[14]))
    return names


class Corpus:
    """The lists of one corpus and the features of their candidates."""

    def __init__(self, dataset: str, splits: tuple[str, ...]):
        self.dataset = dataset
        self.rows = {s: core.load(dataset, s) for s in splits}
        for r in self.rows.get("test", ()):
            del r["gold"], r["gold_old"]
        self.kb = core.load_kb(dataset)
        self.adj = graph.concept_graph(self.kb)
        self.names = read_names(dataset, {c for rows in self.rows.values() for r in rows for c, _ in core.top(r, POOL)})
        self.types = sorted({r["type"] for s in ("train", "dev") for r in self.rows[s]})
        self.similar: dict[tuple[str, str], tuple[float, float]] = {}
        docs = sorted({r["doc"] for r in self.rows["train"]})
        random.Random(SEED).shuffle(docs)
        self.set_folds(docs)

    def set_folds(self, docs: list[str]) -> None:
        self.fold = {d: i % FOLDS for i, d in enumerate(docs)}
        self.counts = {k: self._counts(k) for k in (*range(FOLDS), None)}

    def _counts(self, left_out: int | None) -> tuple[Counter, Counter, Counter]:
        """How often each concept, wording-concept pair and wording was annotated in train, without one fold."""
        concept, pair, wording = Counter(), Counter(), Counter()
        for r in self.rows["train"]:
            if self.fold[r["doc"]] == left_out:
                continue
            w = norm(r["text"])
            wording[w] += 1
            for g in r["gold"]:
                concept[g] += 1
                pair[w, g] += 1
        return concept, pair, wording

    def similarity(self, query: str, c: str) -> tuple[float, float]:
        """Best overlap of the query with a name of the concept: words (Jaccard) and character trigrams (Dice)."""
        if (query, c) not in self.similar:
            qw, qt, word, tri = set(query.split()), trigrams(query), 0.0, 0.0
            for n in self.names.get(c, ()):
                nw, nt = set(n.split()), trigrams(n)
                if qw | nw:
                    word = max(word, len(qw & nw) / len(qw | nw))
                tri = max(tri, 2 * len(qt & nt) / (len(qt) + len(nt)))
            self.similar[query, c] = (word, tri)
        return self.similar[query, c]

    def features(self, split: str, k: int) -> tuple[np.ndarray, list[list]]:
        """One row per candidate, and the first k candidates of each mention. A training document is described with the
        counts of the other folds, so the model does not learn from a document's own annotation."""
        rows, context = self.rows[split], graph.Context(self.rows[split])
        X, pools = [], []
        for r in rows:
            concept, pair, wording = self.counts[self.fold[r["doc"]] if split == "train" else None]
            cands = core.top(r, k)
            pools.append(cands)
            s = [x for _, x in cands]
            w, q = norm(r["text"]), norm(r["query"])
            anchors = context.anchors(r)
            tied = sum(s[0] - x <= core.TIE for x in s) if s else 0
            for i, (c, v) in enumerate(cands):
                names, parts = self.names.get(c, ()), core.id_parts(c)
                hit = max((pair[w, p] for p in parts), default=0)
                X.append([v, i, s[0] - v, v - (s[i + 1] if i + 1 < len(s) else v), float(s[0] - v <= core.TIE), tied,
                          math.log1p(self.kb["names"].get(c, 0)), math.log1p(self.kb["degree"].get(c, 0)),
                          graph.links(c, anchors, self.adj), self.types.index(r["type"]),
                          float(w in names), float(q in names), float(q != w), len(r["text"]),
                          math.log1p(sum(concept[p] for p in parts)), hit / wording[w] if wording[w] else -1.0,
                          math.log1p(wording[w]), *self.similarity(q, c)])
        return np.array(X, np.float32), pools

    def labels(self, split: str, pools: list[list]) -> tuple[np.ndarray, np.ndarray]:
        """Per candidate: is it correct, and does its mention have a correct candidate at all (only those are fitted)."""
        rows = self.rows[split]
        y = np.array([core.correct(c, r["gold"]) for r, cs in zip(rows, pools) for c, _ in cs])
        usable = np.array([any(core.correct(c, r["gold"]) for c, _ in cs) for r, cs in zip(rows, pools) for _ in cs])
        return y, usable


def fit(X, y, leaves: int, trees: int = 250, min_leaf: int = 100) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=trees, learning_rate=0.06, max_leaf_nodes=leaves, min_samples_leaf=min_leaf, early_stopping=False,
        categorical_features=[FEATURES.index("type")], random_state=SEED).fit(X, y)


def by_mention(p: np.ndarray, pools: list[list]) -> list[np.ndarray]:
    out, at = [], 0
    for cs in pools:
        out.append(p[at:at + len(cs)])
        at += len(cs)
    return out


def accuracy(p: np.ndarray, pools: list[list], rows: list[dict]) -> float:
    picks = [cs[int(np.argmax(v))][0] if len(cs) else None for v, cs in zip(by_mention(p, pools), pools)]
    return 100 * float(np.mean([core.correct(c, r["gold"]) for c, r in zip(picks, rows)]))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tune(dataset: str) -> dict:
    """Number of candidates and leaves by cross-validation over the training documents."""
    data = Corpus(dataset, ("train", "dev"))
    folds = lambda pools: np.array([data.fold[r["doc"]] for r, cs in zip(data.rows["train"], pools) for _ in cs])
    scores = {}
    for k in (10, POOL):
        X, pools = data.features("train", k)
        (y, usable), fold = data.labels("train", pools), folds(pools)
        for leaves in (15, 63):
            p = np.zeros(len(y))
            for f in range(FOLDS):
                train = (fold != f) & usable
                p[fold == f] = fit(X[train], y[train], leaves).predict_proba(X[fold == f])[:, 1]
            scores[k, leaves] = accuracy(p, pools, data.rows["train"])
            log(f"{dataset}: {k} candidates, {leaves} leaves: {scores[k, leaves]:.2f}")
    k, leaves = max(scores, key=scores.get)
    out = {"candidates": k, "leaves": leaves, "cross_validation": {f"{a}/{b}": v for (a, b), v in scores.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tree.{dataset}.settings.json").write_text(json.dumps(out, indent=1))
    return out


def predict(dataset: str) -> None:
    settings = json.loads((OUT / f"tree.{dataset}.settings.json").read_text())
    k, leaves = settings["candidates"], settings["leaves"]
    data = Corpus(dataset, ("train", "dev", "test"))
    X, pools = data.features("train", k)
    y, usable = data.labels("train", pools)
    model = fit(X[usable], y[usable], leaves)
    del X
    for split in ("dev", "test"):
        X, pools = data.features(split, k)
        p = model.predict_proba(X)[:, 1]
        if split == "dev":
            log(f"{dataset} dev: {accuracy(p, pools, data.rows['dev']):.2f}")
        out = {r["id"]: {c: float(v) for (c, _), v in zip(cs, ps)}
               for r, cs, ps in zip(data.rows[split], pools, by_mention(p, pools))}
        with open(OUT / f"tree.{dataset}.{split}.pkl", "wb") as f:
            pickle.dump(out, f)
        log(f"{dataset} {split}: {len(out)} mentions")


def documents(dataset: str) -> None:
    """Exploratory: development Acc@1 of a smaller re-ranker trained on n random training documents."""
    data = Corpus(dataset, ("train", "dev"))
    everything = data.rows["train"]
    all_docs = sorted({r["doc"] for r in everything})
    for n in (10, 25, 50, 100, 250, len(all_docs)):
        results = []
        for seed in ((1, 2, 3) if n < 200 else (1,)):
            docs = list(all_docs)
            random.Random(seed).shuffle(docs)
            docs = docs[:n]
            keep = set(docs)
            data.rows["train"] = [r for r in everything if r["doc"] in keep]
            data.set_folds(docs)
            X, pools = data.features("train", 10)
            y, usable = data.labels("train", pools)
            model = fit(X[usable], y[usable], 15, trees=120, min_leaf=20 if n < 200 else 100)
            X, pools = data.features("dev", 10)
            results.append((len(data.rows["train"]), accuracy(model.predict_proba(X)[:, 1], pools, data.rows["dev"])))
        log(f"{dataset}: {n} documents, {np.mean([m for m, _ in results]):.0f} mentions, "
            f"Acc@1 {np.mean([a for _, a in results]):.2f}")


if __name__ == "__main__":
    {"tune": tune, "predict": predict, "documents": documents}[sys.argv[1]](sys.argv[2])
