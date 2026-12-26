"""E7: what errors remain. Test errors of the strong lists with ties broken by degree, labelled by fixed rules, and a
stratified sample of them for a person to check (the CSVs hold UMLS names: they stay on this Mac).

  python -m eval.revision.errors dev    # errors/work/dev_candidates.<dataset>.csv, to pick the README examples
  python -m eval.revision.errors test   # results/error_sample.json, errors/error_sample.<dataset>.csv, errors/key.csv

Method: strong lists, one pick per mention = ``degree`` of results/tiebreak_picks.<dataset>.<split>.json (a tie that degree leaves
open is drawn in the seeded order), updated ids, no model. An error is a pick that is not a gold concept (or no pick).

Rule label, first match wins (see ``label``):
  1 gold_not_in_index            no concept of the index carries a gold id (updated or old)
  2 gold_removed_by_type_filter  such a concept exists, but none has a type allowed for the mention's given type
  3 gold_not_in_first_100        allowed, but not in the list (up to 100 concepts)
  4 gold_rank_11_100             in the list at position 11 to 100 of the seeded order (``core.neutral_order``)
  5 same_name_tie                in the first ten, and chosen and gold share a normalised English name
  6 parent_child_neighbour       in the first ten, chosen and gold are linked by MRREL PAR, CHD, RB or RN (either direction)
  7 other_in_top10               in the first ten, anything else
"""
from __future__ import annotations

import csv
import json
import pickle
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from eval import paths

from . import core

OUT = core.OUT / "errors"
RESULT = core.OUT / "results" / "error_sample.json"
SAMPLE, FLOOR, PER_DOC, REPEATS, WINDOW = 200, 10, 3, 40, 300
TYPE_FILTER = Path(__file__).resolve().parents[1] / "type_filter"
CDR = paths.CDR_PUBTATOR
LABELS = ("gold_not_in_index", "gold_removed_by_type_filter", "gold_not_in_first_100", "gold_rank_11_100",
          "same_name_tie", "parent_child_neighbour", "other_in_top10")
CHECKED = ("same_name", "too_broad", "too_narrow", "abbreviation", "not_retrieved", "gold_doubtful", "other")
HIER = {"PAR", "CHD", "RB", "RN"}
BROADER, NARROWER = {"PAR", "RB"}, {"CHD", "RN"}
FLIP = {"PAR": "CHD", "CHD": "PAR", "RB": "RN", "RN": "RB"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -- the rules --------------------------------------------------------------------------------------------------------

def gold_rank(row: dict) -> int | None:
    """Position (1 is first) of the first gold concept in the seeded order of the list, or None."""
    for i, (c, _) in enumerate(core.neutral_order(row)):
        if core.correct(c, row["gold"]):
            return i + 1
    return None


def label(row: dict, pick: str | None, in_index: bool, type_ok: bool, same_name: bool, related: bool) -> tuple[str, int | None]:
    """(rule label, gold rank). The three facts that need other data come in as arguments; the first four rules
    never look at the pick."""
    rank = gold_rank(row)
    if rank is None:
        if not in_index:
            return "gold_not_in_index", None
        return ("gold_not_in_first_100" if type_ok else "gold_removed_by_type_filter"), None
    if rank > 10:
        return "gold_rank_11_100", rank
    if same_name:
        return "same_name_tie", rank
    return ("parent_child_neighbour" if related else "other_in_top10"), rank


# -- data about the concepts --------------------------------------------------------------------------------------------

def kb_of(ds: str) -> str:
    return "umls" if ds == "medmentions" else "mesh"


class Names:
    """Normalised English names and one preferred name per id part (CUI for UMLS, MeSH or OMIM number for the others)."""

    def __init__(self, parts: dict[str, set[str]] | None = None, saved: dict | None = None):
        self.names, self.pref = {"umls": defaultdict(set), "mesh": defaultdict(set)}, {"umls": {}, "mesh": {}}
        if saved:
            self.names, self.pref = saved["names"], saved["pref"]
            return
        from eval.run_hint_analysis import norm
        best: dict = {}
        with open(core.META / "MRCONSO.RRF", encoding="utf-8") as f:
            for line in f:
                c = line.split("|")
                if c[1] == "ENG" and c[0] in parts["umls"]:
                    k = ("umls", c[0])
                    self.names["umls"][c[0]].add(norm(c[14]))
                    score = (c[2] != "P", c[4] != "PF", c[6] != "Y")
                elif c[11] in ("MSH", "OMIM") and c[13] in parts["mesh"]:
                    k = ("mesh", c[13])
                    self.names["mesh"][c[13]].add(norm(c[14]))
                    score = ({"MH": 0, "NM": 0, "PT": 1, "PTN": 2}.get(c[12], 3), c[6] != "Y")
                else:
                    continue
                if k not in best or score < best[k]:
                    best[k] = score
                    self.pref[k[0]][k[1]] = c[14]

    def dump(self) -> dict:
        return {"names": {k: dict(v) for k, v in self.names.items()}, "pref": self.pref}

    def of(self, kb: str, cid: str) -> set[str]:
        return set().union(*(self.names[kb].get(p, set()) for p in core.id_parts(cid)))

    def show(self, kb: str, cid: str) -> str:
        return " | ".join(self.pref[kb].get(p, "(no name)") for p in sorted(core.id_parts(cid)))


def relation(kb: dict, a: str, b: str) -> set[str]:
    """MRREL codes between two concepts (any of their CUIs, either direction, read as codes of b relative to a)."""
    out: set[str] = set()
    for x in kb["cuis"].get(a, ()):
        for y in kb["cuis"].get(b, ()):
            out |= kb["rel"].get(x, {}).get(y, set())
            out |= {FLIP[r] for r in kb["rel"].get(y, {}).get(x, set()) if r in FLIP}
    return out


def index_checks(ds: str, rows: list[dict]) -> dict[str, tuple[bool, bool]]:
    """{mention id: (gold in the index, gold allowed by the type filter)} for the given mentions."""
    import numpy as np
    sys.path.insert(0, str(TYPE_FILTER))
    from common import Net, Schemes, load_types, mask_for
    concepts, _, bits = load_types(kb_of(ds))
    need = set().union(*(r["gold"] for r in rows)) if rows else set()
    where: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(concepts.tolist()):
        for p in c.split("|"):
            if p in need:
                where[p].append(i)
    net, out, allowed = Net(), {}, {}
    sch = Schemes(ds, net, {})
    for r in rows:
        hits = sorted({i for g in r["gold"] for i in where.get(g, ())})
        key = sch.key("S1", {"entity_type": r["type"]})
        if key not in allowed:
            tuis = sch.allowed(key)
            allowed[key] = None if tuis is None else net.bits(tuis)
        ok = bool(hits) and (allowed[key] is None or bool(mask_for(allowed[key], bits[hits]).any()))
        out[r["id"]] = (bool(hits), ok)
    return out


# -- context ----------------------------------------------------------------------------------------------------------

def _flat(s: str) -> str:
    return " ".join(s.split())


def context(text: str, span: str, mention: str, width: int = WINDOW) -> str:
    """About ``width`` characters around the mention, the mention as [[...]], white space flattened, cut at word borders."""
    start, end = (int(x) for x in span.split("-")[:2])
    if text[start:end] != mention and "|" not in mention:   # offsets that do not fit: take the nearest copy of the text
        # (a split mention "a|b" keeps its span: the whole stretch is marked)
        spots = [m.start() for m in re.finditer(re.escape(mention), text)]
        if not spots:
            return _flat(text[max(0, start - width // 2):start + width // 2])
        start = min(spots, key=lambda s: abs(s - start))
        end = start + len(mention)
    before = max(0, (width - (end - start)) // 2)
    lo, hi = start - before, end + max(0, width - (end - start) - before)
    if lo < 0:
        lo, hi = 0, min(len(text), hi - lo)
    if hi > len(text):
        lo, hi = max(0, lo - (hi - len(text))), len(text)
    left, right = text[lo:start], text[end:hi]
    if lo > 0 and not text[lo - 1].isspace() and not left[:1].isspace():       # drop a cut word
        left = left.split(" ", 1)[1] if " " in left else ""
    if hi < len(text) and not text[hi].isspace() and not right[-1:].isspace():
        right = right.rsplit(" ", 1)[0] if " " in right else ""
    return ("…" if lo > 0 else "") + _flat(left) + (" " if left[-1:].isspace() else "") + "[[" + _flat(text[start:end]) + "]]" \
        + (" " if right[:1].isspace() else "") + _flat(right) + ("…" if hi < len(text) else "")


def doc_texts(ds: str) -> dict[str, str]:
    if ds == "medmentions":
        return {p.stem: p.read_text(encoding="utf-8") for p in (core.MAIN / "eval/out/medmentions_ctx").glob("*.txt")}
    title, abstract = {}, {}
    for path in CDR.glob("*.PubTator.txt"):
        for line in open(path, encoding="utf-8"):
            parts = line.rstrip("\n").split("|", 2)
            if len(parts) == 3 and parts[1] in ("t", "a"):
                (title if parts[1] == "t" else abstract)[parts[0]] = parts[2]
    return {d: title[d] + " " + abstract.get(d, "") for d in title}


def type_names() -> dict[str, str]:
    out = {}
    with open(core.META / "MRSTY.RRF", encoding="utf-8") as f:
        for line in f:
            c = line.split("|")
            out[c[1]] = c[3]
    return out


# -- sampling ---------------------------------------------------------------------------------------------------------

def allocate(counts: dict[str, int], total: int = SAMPLE, floor: int = FLOOR) -> dict[str, int]:
    """Places per label: proportional to the counts, at least ``floor`` (or all of a small label), at most the count;
    empty labels are left out. With fewer errors than ``total`` everything is taken."""
    counts = {k: v for k, v in counts.items() if v}
    if sum(counts.values()) <= total:
        return dict(counts)
    n = sum(counts.values())
    exact = {k: total * v / n for k, v in counts.items()}
    got = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - got[k], reverse=True)[:total - sum(got.values())]:
        got[k] += 1
    low = {k: min(floor, v) for k, v in counts.items()}
    for k in got:
        got[k] = max(got[k], low[k])
    while sum(got.values()) > total:                         # the floors cost places: take them from the largest labels
        got[max((k for k in got if got[k] > low[k]), key=got.get)] -= 1
    return got


def sample(items: list[dict], total: int, floor: int, rng: random.Random, per_doc: int = PER_DOC) -> list[dict]:
    """``items`` carry id, doc, label. Random within each label, at most ``per_doc`` per document in all, rare labels first.
    A label that cannot reach its places because of the cap is topped up from the largest labels."""
    by = defaultdict(list)
    for it in items:
        by[it["label"]].append(it)
    plan = allocate({k: len(v) for k, v in by.items()}, total, floor)
    for v in by.values():
        rng.shuffle(v)
    used, taken = Counter(), {k: [] for k in plan}

    def take(label, want):
        for it in by[label]:
            if want <= 0:
                break
            if it not in taken[label] and used[it["doc"]] < per_doc:
                taken[label].append(it)
                used[it["doc"]] += 1
                want -= 1

    for k in sorted(plan, key=lambda k: len(by[k])):
        take(k, plan[k])
    short = total - sum(map(len, taken.values()))
    for k in sorted(plan, key=lambda k: -len(by[k])):        # shortfall from the cap
        if short <= 0:
            break
        before = len(taken[k])
        take(k, short)
        short -= len(taken[k]) - before
    return [it for k in plan for it in taken[k]]


def with_repeats(rows: list[dict], k: int, rng: random.Random) -> tuple[list[dict], dict[int, int]]:
    """Insert k copies of random rows, each far from its original. Returns the new order and {copy index: original index}."""
    order = [(r, False) for r in rows]
    for i in rng.sample(range(len(rows)), k):
        mid = rows[i]["mention_id"]
        o = next(j for j, (r, dup) in enumerate(order) if r["mention_id"] == mid and not dup)
        far = int(0.3 * len(order))
        spots = [p for p in range(len(order) + 1) if abs(p - o) > far]
        order.insert(rng.choice(spots), (dict(rows[i]), True))
    first = {r["mention_id"]: j for j, (r, dup) in reversed(list(enumerate(order))) if not dup}
    return [r for r, _ in order], {j: first[r["mention_id"]] for j, (r, dup) in enumerate(order) if dup}


# -- one corpus ---------------------------------------------------------------------------------------------------------

def find_errors(ds: str, split: str) -> tuple[list[dict], int, int]:
    """(rows with the pick and the mechanical facts, mentions, documents). Names are added later."""
    rows = core.load(ds, split)
    picks = json.loads((core.OUT / f"results/tiebreak_picks.{ds}.{split}.json").read_text())
    wrong = [dict(r, pick=picks[r["id"]]["degree"]) for r in rows]
    wrong = [r for r in wrong if not core.correct(r["pick"], r["gold"])]
    return wrong, len(rows), len({r["doc"] for r in rows})


def annotate(ds: str, errors: list[dict]) -> None:
    """Add label, rank, names and the display columns to each error (in place)."""
    kb, kname = core.load_kb(ds), kb_of(ds)
    absent = [r for r in errors if gold_rank(r) is None]
    checks = index_checks(ds, absent)
    mapping = core.id_mapping(ds)
    for r in errors:
        r["gold_cands"] = [c for c, _ in core.top(r, 10) if core.correct(c, r["gold"])]
        r["gold_show"] = sorted(r["gold"] - {g for g in r["gold_old"] if g in mapping}) or sorted(r["gold"])
    parts = {"umls": set(), "mesh": set()}
    for r in errors:
        for c in [r["pick"], *r["gold_cands"], *r["gold_show"]]:
            parts[kname] |= core.id_parts(c or "")
    cache = OUT / "work" / f"names.{ds}.pkl"
    saved = pickle.loads(cache.read_bytes()) if cache.exists() else None
    if saved and parts[kname] <= saved["known"]:
        names = Names(saved=saved)
    else:
        names = Names(parts)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(dict(names.dump(), known=parts[kname])))
    for r in errors:
        same = related = False
        r["direction"] = ""
        if r["pick"] and r["gold_cands"]:
            mine = names.of(kname, r["pick"])
            same = any(mine & names.of(kname, g) for g in r["gold_cands"])
            rels = set().union(*(relation(kb, g, r["pick"]) for g in r["gold_cands"]))
            related = bool(rels & HIER)
            r["direction"] = ("mixed" if rels & BROADER and rels & NARROWER else "broader" if rels & BROADER
                              else "narrower" if rels & NARROWER else "")
        in_index, type_ok = checks.get(r["id"], (True, True))
        r["label"], r["rank"] = label(r, r["pick"], in_index, type_ok, same, related)
        if r["label"] != "parent_child_neighbour":
            r["direction"] = ""
        r["gold_id"] = "; ".join(r["gold_show"])
        r["gold_name"] = "; ".join(names.show(kname, g) for g in r["gold_show"])
        r["chosen_id"] = r["pick"] or ""
        r["chosen_name"] = names.show(kname, r["pick"]) if r["pick"] else "(no candidate)"


def table(ds: str, rows: list[dict]) -> list[dict]:
    texts = doc_texts(ds)
    tui = type_names() if ds == "medmentions" else {}
    out = []
    for r in rows:
        out.append({"mention_id": r["id"], "mention": r["text"], "long_form": r["expanded"] or "",
                    "context": context(texts[r["doc"]], r["span"], r["text"]),
                    "type": f"{r['type']} {tui.get(r['type'], '')}".strip(), "gold_id": r["gold_id"], "gold_name": r["gold_name"],
                    "chosen_id": r["chosen_id"], "chosen_name": r["chosen_name"], "rule_label": r["label"],
                    "gold_rank": r["rank"] or "", "checked_label": "", "comment": ""})
    return out


COLUMNS = ["row", "mention", "long_form", "context", "type", "gold_id", "gold_name", "chosen_id", "chosen_name",
           "rule_label", "gold_rank", "checked_label", "comment"]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:      # BOM so that Excel reads the UTF-8 right
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# -- runs -------------------------------------------------------------------------------------------------------------

def dev():
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    for ds in core.DATASETS:
        errors, n, docs = find_errors(ds, "dev")
        annotate(ds, errors)
        rows = table(ds, errors)
        rng = random.Random(core.SEED)
        rng.shuffle(rows)
        write_csv(OUT / "work" / f"dev_candidates.{ds}.csv", [dict(r, row=i + 1) for i, r in enumerate(rows)],
                  ["row", "mention_id", *COLUMNS[1:]])
        log(ds, "dev", n, "mentions", len(errors), "errors", dict(Counter(r["label"] for r in errors)))


def test():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"note": dict(split="test", lists="strong lists (eval/out/revision/lists)",
                           tie_handling="pick = degree (results/tiebreak_picks), a tie degree leaves open uses the seeded order",
                           id_scoring="updated", method="no model", sample=f"{SAMPLE} errors per corpus, seed {core.SEED}, "
                           f"min {FLOOR} per non-empty label, max {PER_DOC} per document, plus {REPEATS} repeated rows in all"),
              "corpora": {}}
    sampled, total_rows = {}, {}
    for ds in core.DATASETS:
        errors, n, docs = find_errors(ds, "test")
        annotate(ds, errors)
        counts = Counter(r["label"] for r in errors)
        picked = sample([{"id": r["id"], "doc": r["doc"], "label": r["label"]} for r in errors], SAMPLE, FLOOR,
                        random.Random(core.SEED), PER_DOC)
        keep = {p["id"] for p in picked}
        sampled[ds] = [r for r in errors if r["id"] in keep]
        write_csv(OUT / f"all_errors.{ds}.csv", table(ds, errors), ["mention_id", *COLUMNS[1:]])
        result["corpora"][ds] = {
            **{k: result["note"][k] for k in ("split", "lists", "tie_handling", "id_scoring")}, "n": n, "documents": docs, "errors": len(errors), "acc_pick": 100 * (n - len(errors)) / n,
            "labels": {k: {"n": counts[k], "share": 100 * counts[k] / len(errors)} for k in LABELS},
            "neighbour_direction": dict(Counter(r["direction"] for r in errors if r["label"] == "parent_child_neighbour")),
            "sample": {"n": len(keep), "documents": len({r["doc"] for r in sampled[ds]}),
                       "max_per_document": max(Counter(r["doc"] for r in sampled[ds]).values()),
                       "labels": dict(Counter(r["label"] for r in sampled[ds]))}}
        log(ds, n, "mentions", len(errors), "errors", {k: counts[k] for k in LABELS}, "sample", len(keep))
    # shuffle, then 40 repeats spread over the corpora in proportion to the sample size
    rng = random.Random(core.SEED + 1)
    key = []
    reps = dict(zip(core.DATASETS, [REPEATS // 3 + (i < REPEATS % 3) for i in range(3)]))
    for ds in core.DATASETS:
        rows = table(ds, sampled[ds])
        rng.shuffle(rows)
        order, repeat_of = with_repeats(rows, reps[ds], rng)
        write_csv(OUT / f"error_sample.{ds}.csv", [dict(r, row=i + 1) for i, r in enumerate(order)], COLUMNS)
        key += [{"corpus": ds, "row": i + 1, "mention_id": r["mention_id"], "repeat_of_row": repeat_of[i] + 1 if i in repeat_of else ""}
                for i, r in enumerate(order)]
        result["corpora"][ds]["sample"]["rows_in_csv"] = len(order)
        result["corpora"][ds]["sample"]["repeated_rows"] = len(repeat_of)
    write_csv(OUT / "key.csv", key, ["corpus", "row", "mention_id", "repeat_of_row"])
    RESULT.write_text(json.dumps(result, indent=1))
    log("written", RESULT)


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
