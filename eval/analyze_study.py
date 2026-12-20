#!/usr/bin/env python3
"""Score the pilot study (paper Sec. 4.5).

Joins each study session's annotations to the gold file that was deliberately
kept out of the sessions, and reports per condition:

  * the retrieval baseline Acc@1 and the human's final Acc@1 over the SAME
    mentions, and the paired **delta** between them. Both terms come from the
    identical mentions, so document difficulty cancels — necessary because
    per-document Acc@1 varies by ~18 points and each condition has only two
    documents, which would swamp a raw between-condition comparison.
  * who changed it: ``rescued``/``broken`` say how often the answer differs from the
    search's first candidate for better or worse, ``*_by_graph`` how many of those were
    Auto-match's concept kept by the annotator. Mentions only a program touched are left
    out of the human numbers and reported apart (``script_only``, ``final_acc1``).
  * whether the correct concept was in the list on screen, and the accuracy with and
    without it.
  * time per mention, the accept/confirm/override mix, and revisit counts. ``work`` time
    leaves out the wait for the search and the time in the document view.
  * for sessions that collected per-decision feedback (Annotation Guide
    Sec. 8): which hint decided each answer, the human's Acc@1 per hint and per
    confidence level, and how often each UI panel was opened.

Reads the local ``annotated.csv`` and the per-annotator files of a hosted server
(``annotations/<user id>.csv``); copy the server's sessions folder and name it with
``--sessions-dir``.

Usage:
    python eval/analyze_study.py                     # all study2-* sessions
    python eval/analyze_study.py --prefix study3 --sessions-dir ~/study3 --exclude-user 1
    python eval/analyze_study.py --prefix study2 --json out.json
    python eval/analyze_study.py --review-prefix review   # + mode C summary
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # run as a file, not as a module
    sys.path.insert(0, str(ROOT))

from eltool.provenance import SCRIPT_METHODS  # noqa: E402

GOLD_FILE = ROOT / "eval" / "out" / "study_gold.csv"
UID_COL = "mention_uid"


def _idset(v) -> set[str]:
    """Any-match id set. A gold cell may list several equivalent ids, and a KB
    id may itself be composite (e.g. '601367|D002544'), so both sides split on
    '|' and match on any shared component — the convention eval/score.py uses.
    """
    return {p.strip() for p in str(v or "").split("|") if p.strip()}


def _hit(pred, gold) -> bool:
    return bool(_idset(pred) & _idset(gold))


def _text(df: pd.DataFrame, col: str) -> pd.Series:
    """A column as stripped text; empty when these sessions do not have it."""
    if col not in df.columns:
        return pd.Series("", index=df.index, dtype=object)
    return df[col].fillna("").astype(str).str.strip()


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(_text(df, col), errors="coerce")


def _by_program(df: pd.DataFrame) -> pd.Series:
    """Answered rows no person has decided. Before 2026-12-16 Auto-match left the method
    blank, so a blank one is a program's too."""
    if "_method" not in df.columns:
        return pd.Series(False, index=df.index)
    return _text(df, "_method").isin({"", *SCRIPT_METHODS})


def _capture_summary(g: pd.DataFrame, kb_col: str, known: pd.Series, base: pd.Series,
                     human: pd.Series) -> dict:
    """What sessions since 2026-12-16 also record; zeros or None for older ones."""
    graph = (_text(g, kb_col) == _text(g, "_auto_match_id")) & (_text(g, "_auto_match_id") != "")
    listed = _text(g, "_candidates")
    seen = g[listed != ""]
    offered = pd.Series([any(_hit(c, gold) for c, _ in json.loads(cell)) for cell, gold
                         in zip(listed[seen.index], seen["gold_cui"])], index=seen.index, dtype=bool)
    acc = lambda m: 100.0 * float(human[m.index[m]].mean()) if m.any() else None  # noqa: E731
    ms, wait = _num(g, "_elapsed_ms"), _num(g, "_search_ms").fillna(0) + _num(g, "_docview_ms").fillna(0)
    work = (ms - wait).clip(lower=0).dropna() / 1000.0
    first = _text(g, "_first_id")
    return {
        "unknown_top1": int((~known).sum()),
        "rescued_by_graph": int((graph & known & ~base & human).sum()),
        "broken_by_graph": int((graph & known & base & ~human).sum()),
        "offered_share": 100.0 * float(offered.mean()) if len(offered) else None,
        "acc1_offered": acc(offered),
        "acc1_not_offered": acc(~offered),
        "median_work_secs": float(work.median()) if len(work) else None,
        "search_failed": int((_text(g, "_search_failed") == "1").sum()),
        "away_mins": float(_num(g, "_away_ms").fillna(0).sum() / 60000),
        "changed_later": int(((first != "") & (first != _text(g, kb_col))).sum()),
    }


def summarise(df: pd.DataFrame, kb_col: str) -> dict[str, dict]:
    """Per-condition metrics. Rows with no annotation are ignored; ``n`` and the accuracies
    count the mentions a person decided and whose first candidate is known."""
    out: dict[str, dict] = {}
    done = df[df[kb_col].astype(str).str.strip() != ""].copy()

    # Rows annotated while the debug gold display was on cannot count toward
    # accuracy — the annotator was shown the answer. Sessions predating the
    # flag have no such column and are treated as clean.
    if "_debug_gold_shown" not in done.columns:
        done["_debug_gold_shown"] = "0"
    dirty = done["_debug_gold_shown"].astype(str).str.strip() == "1"
    excluded = done[dirty].groupby("_condition").size().to_dict()
    done = done[~dirty]

    # Same-word fills copy a person's pick to repeats of the same word. They are
    # not decisions, so they stay out of every decision metric and are counted
    # on their own ("filled", "filled_acc1").
    if "_filled_from" in done.columns:
        is_fill = done["_filled_from"].astype(str).str.strip() != ""
    else:
        is_fill = pd.Series(False, index=done.index)
    fills = done[is_fill]
    done = done[~is_fill]
    fill_stats: dict[str, dict] = {}
    for cond, f in fills.groupby("_condition", sort=True):
        hits = [_hit(r[kb_col], r["gold_cui"]) for _, r in f.iterrows()]
        fill_stats[str(cond)] = {"filled": len(f),
                                 "filled_acc1": 100.0 * sum(hits) / len(f)}
    no_fills = {"filled": 0, "filled_acc1": None}

    for cond, everything in done.groupby("_condition", sort=True):
        program = _by_program(everything)
        final = [_hit(a, b) for a, b in zip(everything[kb_col], everything["gold_cui"])]
        overall = {"n_final": len(everything), "final_acc1": 100.0 * sum(final) / len(final),
                   "script_only": int(program.sum()), "excluded_debug": int(excluded.get(cond, 0))}
        g = everything[~program]
        # "" with a list reported as empty: the search found nothing, so it was wrong.
        # "" with no list reported, or from a search that failed: nobody knows what it
        # would have ranked first.
        answered = (_text(g, "_candidates") != "") & (_text(g, "_search_failed") != "1")
        known = (_text(g, "_top1_id") != "") | answered | ("_candidates" not in g.columns)
        if not known.any():
            out[str(cond)] = {"n": 0, "unknown_top1": len(g), **overall}
            continue
        secs = pd.to_numeric(g["_elapsed_ms"], errors="coerce").dropna() / 1000.0
        ranks = pd.to_numeric(g["_selected_rank"], errors="coerce").dropna()
        revs = pd.to_numeric(g.get("_revisions"), errors="coerce").fillna(0)

        hits = lambda col: pd.Series([_hit(a, b) for a, b in zip(g[col], g["gold_cui"])],  # noqa: E731
                                     index=g.index, dtype=bool)
        base, human = hits("_top1_id"), hits(kb_col)
        b = 100.0 * float(base[known].mean())
        h = 100.0 * float(human[known].mean())

        out[str(cond)] = {
            "n": int(known.sum()),
            "baseline_acc1": b,
            "human_acc1": h,
            "delta": h - b,
            "rescued": int((known & ~base & human).sum()),
            "broken": int((known & base & ~human).sum()),
            "median_secs": float(secs.median()) if len(secs) else None,
            "mean_secs": float(secs.mean()) if len(secs) else None,
            "total_mins": float(secs.sum() / 60) if len(secs) else None,
            "mean_rank": float(ranks.mean()) if len(ranks) else None,
            "revisit_rate": float((revs > 0).mean() * 100) if len(revs) else 0.0,
            "methods": dict(Counter(g["_method"].fillna(""))),
            **overall,
            "suggestion_accepted": _suggestion_accepted(g, kb_col),
            **fill_stats.get(str(cond), no_fills),
            **_capture_summary(g, kb_col, known, base, human),
            **_feedback_summary(g, list(human)),
        }
    for cond, n in excluded.items():                 # conditions with ONLY dirty rows
        out.setdefault(str(cond), {"n": 0, "excluded_debug": int(n)})
    for cond, st in fill_stats.items():              # conditions with ONLY filled rows
        e = out.setdefault(cond, {
            "n": 0, "baseline_acc1": None, "human_acc1": None, "delta": None,
            "rescued": 0, "broken": 0, "median_secs": None, "mean_secs": None,
            "total_mins": None, "mean_rank": None, "revisit_rate": 0.0,
            "methods": {}, "excluded_debug": int(excluded.get(cond, 0)),
            "suggestion_accepted": None,
        })
        e.update(st)
    return out


def _suggestion_accepted(g: pd.DataFrame, kb_col: str) -> float | None:
    """Share of decision rows whose value equals a non-empty ``_suggested_id``;
    None when the column is absent or no row has a suggestion."""
    if "_suggested_id" not in g.columns:
        return None
    sug = g["_suggested_id"].astype(str).str.strip()
    if not (sug != "").any():
        return None
    ok = sum(bool(s) and str(v).strip() == s for v, s in zip(g[kb_col], sug))
    return 100.0 * ok / len(g)


def coverage(df: pd.DataFrame, kb_col: str) -> list[dict]:
    """Who answered what: one entry per session and annotator file. An unexpected one is
    a file that does not belong to the study (an administrator trying it out)."""
    rows = []
    for (session, user), g in df.groupby(["_session", "_user"], sort=True):
        done = _answered(g, kb_col)
        fill = _text(done, "_filled_from") != ""          # same-word fills, apart as in summarise
        program = int((_by_program(done) & ~fill).sum())
        rows.append({"session": session, "user": user, "mentions": len(g),
                     "human": len(done) - program - int(fill.sum()), "script_only": program,
                     "filled": int(fill.sum())})
    return rows


def _feedback_summary(g: pd.DataFrame, human: list[bool]) -> dict:
    """Hint / confidence / panel breakdowns; empty for sessions without feedback."""
    if "_hint" not in g.columns:
        return {}
    hit = pd.Series(human, index=g.index)

    def acc_by(col: str) -> dict[str, dict]:
        out = {}
        for key, idx in g.groupby(g[col].astype(str).str.strip()).groups.items():
            if key:
                out[key] = {"n": len(idx), "human_acc1": 100.0 * hit[idx].mean()}
        return out

    panels = Counter(
        p for cell in g["_panels"].astype(str) for p in cell.split(";")
        if p and p != "none"
    ) if "_panels" in g.columns else Counter()
    return {
        "feedback_missing": int((g["_hint"].astype(str).str.strip() == "").sum()),
        "by_hint": acc_by("_hint"),
        "by_confidence": acc_by("_confidence"),
        "panels_opened": dict(panels),
    }


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two label lists; 0.0 if empty or chance agreement is 1."""
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe >= 1.0:
        return 0.0
    return (po - pe) / (1.0 - pe)


def _answered(df: pd.DataFrame, kb_col: str) -> pd.DataFrame:
    return df[df[kb_col].astype(str).str.strip() != ""]


def _acc_by_level(j: pd.DataFrame, col: str, hit: pd.Series) -> dict[str, dict]:
    if col not in j.columns:
        return {}
    out = {}
    for key, idx in j.groupby(j[col].astype(str).str.strip()).groups.items():
        if key:
            out[key] = {"n": len(idx), "acc1": 100.0 * float(hit[idx].mean())}
    return out


def compare_human_ai(human: pd.DataFrame, ai: pd.DataFrame, kb_col: str) -> dict[str, dict]:
    """Paired human-vs-AI comparison per condition, joined on mention_uid.

    Only mentions with a non-empty answer on both sides count; human rows
    annotated with the debug gold shown are dropped, and so are same-word fills
    (a non-empty ``_filled_from``), which are not a person's decision (as in
    ``summarise``). Human-answered mentions lacking an AI answer are reported as
    ``ai_missing``.
    """
    h = _answered(human, kb_col)
    h = h[~_by_program(h)]
    if "_debug_gold_shown" in h.columns:
        h = h[h["_debug_gold_shown"].astype(str).str.strip() != "1"]
    if "_filled_from" in h.columns:
        h = h[h["_filled_from"].astype(str).str.strip() == ""]
    a = _answered(ai, kb_col).drop_duplicates(UID_COL, keep="last")
    a = a.set_index(UID_COL)

    out: dict[str, dict] = {}
    for cond, g in h.groupby("_condition", sort=True):
        g = g[g[UID_COL].isin(a.index)]
        total = int((h["_condition"] == cond).sum())
        j = g.reset_index(drop=True)
        aj = a.loc[j[UID_COL]].reset_index()
        n = len(j)
        entry = {"n": n, "ai_missing": total - n}
        if n == 0:
            out[str(cond)] = entry
            continue
        gold = j["gold_cui"]
        hh = pd.Series([_hit(x, y) for x, y in zip(j[kb_col], gold)])
        aa = pd.Series([_hit(x, y) for x, y in zip(aj[kb_col], gold)])
        rr = [_hit(x, y) for x, y in zip(j["_top1_id"], gold)]
        agree = [_hit(x, y) for x, y in zip(j[kb_col], aj[kb_col])]

        hint_kappa = None
        if "_hint" in j.columns and "_hint" in aj.columns:
            ha = j["_hint"].astype(str).str.strip()
            hb = aj["_hint"].astype(str).str.strip()
            both = (ha != "") & (hb != "")
            if both.any():
                hint_kappa = cohen_kappa(list(ha[both]), list(hb[both]))

        entry.update({
            "human_acc1": 100.0 * float(hh.mean()),
            "ai_acc1": 100.0 * float(aa.mean()),
            "retrieval_acc1": 100.0 * sum(rr) / n,
            "agreement": 100.0 * sum(agree) / n,
            "ai_only_right": int((aa & ~hh).sum()),
            "human_only_right": int((hh & ~aa).sum()),
            "hint_kappa": hint_kappa,
            "ai_by_confidence": _acc_by_level(aj, "_confidence", aa),
            "human_by_confidence": _acc_by_level(j, "_confidence", hh),
        })
        out[str(cond)] = entry
    return out


def summarise_review(df: pd.DataFrame, kb_col: str) -> dict:
    """Mode C (review queue) summary over review-session rows merged with gold.

    Auto rows are the LLM's answers accepted without a human, so their Acc@1
    vs gold is the auto-accept quality. Spot-check rows reached the human
    WITHOUT the AI's answer, so agreement with ``_llm_id`` there is an
    unprimed estimate of the same thing. Percentages are 0-100; rows not yet
    answered by a human are ignored for accuracy and time.
    """
    def col(name: str) -> pd.Series:      # optional columns read as empty
        if name in df.columns:
            return df[name].astype(str).str.strip()
        return pd.Series("", index=df.index)

    route = col("_route")
    method = col("_method")
    answered = col(kb_col) != ""
    human_saved = answered & (method != "llm_auto")

    # Auto-accept quality is scored on the AI's own answer (_llm_id, written by
    # pre-annotation and never overwritten), so it holds even if the row's KB
    # cell was ever edited. The API refuses human saves on auto rows.
    llm_id = col("_llm_id")
    auto = df[(route == "auto") & (llm_id != "")]
    review = df[(route == "review") & human_saved]
    spot = df[(route == "spotcheck") & human_saved]
    queue = df[route.isin(["review", "spotcheck"]) & human_saved]

    def pct(hits: list[bool]) -> float | None:
        return 100.0 * sum(hits) / len(hits) if hits else None

    secs = pd.to_numeric(col("_elapsed_ms")[queue.index], errors="coerce").dropna() / 1000.0
    median = float(secs.median()) if len(secs) else None
    n_auto = int((route == "auto").sum())
    return {
        "n_auto": n_auto,
        "n_review": int((route == "review").sum()),
        "n_spotcheck": int((route == "spotcheck").sum()),
        "auto_acc1": pct([_hit(p, g) for p, g in zip(llm_id[auto.index], auto["gold_cui"])]),
        "spotcheck_agreement": pct([_hit(p, a) for p, a in zip(spot[kb_col], col("_llm_id")[spot.index])]),
        "review_acc1": pct([_hit(p, g) for p, g in zip(review[kb_col], review["gold_cui"])]),
        "human_median_secs": median,
        "human_minutes": float(secs.sum() / 60),
        "est_minutes_saved": n_auto * median / 60 if median is not None else None,
    }


def _print_review(s: dict) -> None:
    f = lambda v, unit="%": "n/a" if v is None else f"{v:.1f}{unit}"  # noqa: E731
    print("\nReview queue (mode C)")
    print(f"  routes: {s['n_auto']} auto, {s['n_review']} review, {s['n_spotcheck']} spot-check")
    print(f"  auto-accepted Acc@1 (vs gold)      {f(s['auto_acc1'])}")
    print(f"  spot-check agreement with the AI   {f(s['spotcheck_agreement'])}")
    print(f"  reviewed rows Acc@1 (vs gold)      {f(s['review_acc1'])}")
    print(f"  human time {f(s['human_minutes'], ' min')}; "
          f"est. saved {f(s['est_minutes_saved'], ' min')} "
          f"(auto rows x median {f(s['human_median_secs'], ' s')})")


def load(prefix: str, sessions_dir: Path | None = None,
         exclude_users: list[str] | None = None) -> tuple[pd.DataFrame, str]:
    """Every annotation file of the prefix's sessions, joined to the gold. ``_session`` and
    ``_user`` (the hosted user id, "" for a local ``annotated.csv``) say where a row is from."""
    gold = pd.read_csv(GOLD_FILE, dtype=str, keep_default_na=False)
    frames, kb_col = [], None
    for sdir in sorted(Path(sessions_dir or ROOT / "sessions").glob(f"{prefix}-*")):
        layers = [(p, "") for p in [sdir / "annotated.csv"] if p.exists()]
        layers += [(p, p.stem) for p in sorted((sdir / "annotations").glob("*.csv"))]
        layers = [(p, user) for p, user in layers if user not in set(map(str, exclude_users or []))]
        if not layers:
            continue
        cfg = json.loads((sdir / "session.json").read_text())
        kb_col = cfg["kbs"][0]["name"]
        for path, user in layers:
            layer = pd.read_csv(path, dtype=str, keep_default_na=False)
            # Auto-match once left the condition blank; the session knows it.
            blank = _text(layer, "_condition") == ""
            layer["_condition"] = _text(layer, "_condition").mask(blank, cfg.get("study_condition") or "")
            frames.append(layer.assign(_session=sdir.name, _user=user))
    if not frames:
        raise SystemExit(f"no annotated sessions matching '{prefix}-*' yet")
    # Sessions differ in optional columns; absent cells read as "" not NaN.
    df = pd.concat(frames, ignore_index=True).fillna("")
    missing = set(df[UID_COL]) - set(gold[UID_COL])
    if missing:
        raise SystemExit(f"{len(missing)} mentions have no gold entry — stale gold file?")
    return df.merge(gold, on=UID_COL, how="left"), kb_col


def _print_comparison(cmp: dict[str, dict]) -> None:
    hdr = (f"{'cond':6}{'n':>5}{'retrieval':>11}{'human':>8}{'AI':>8}{'agree':>8}"
           f"{'AI-only':>9}{'human-only':>12}{'hint k':>8}")
    print("\nHuman vs AI (paired, same mentions)")
    print(hdr)
    print("-" * len(hdr))
    for c, s in cmp.items():
        if not s["n"]:
            print(f"{c:6}{0:>5}   (no overlapping answers; {s['ai_missing']} AI missing)")
            continue
        k = "n/a" if s["hint_kappa"] is None else f"{s['hint_kappa']:.2f}"
        print(f"{c:6}{s['n']:>5}{s['retrieval_acc1']:>10.1f}%{s['human_acc1']:>7.1f}%"
              f"{s['ai_acc1']:>7.1f}%{s['agreement']:>7.1f}%{s['ai_only_right']:>9}"
              f"{s['human_only_right']:>12}{k:>8}")
        if s["ai_missing"]:
            print(f"      ({s['ai_missing']} mention(s) without an AI answer excluded)")
    print("\nAcc@1 by stated confidence")
    for c, s in cmp.items():
        for who, key in (("human", "human_by_confidence"), ("AI", "ai_by_confidence")):
            for lvl, v in (s.get(key) or {}).items():
                print(f"  {c:6}{who:7}{lvl:14}{v['n']:>4}  {v['acc1']:5.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="study2")
    ap.add_argument("--sessions-dir", type=Path, help="a copy of the server's sessions folder "
                    "(default: this repository's sessions)")
    ap.add_argument("--exclude-user", action="append", default=[], metavar="ID",
                    help="leave out this hosted user id (repeatable)")
    ap.add_argument("--json", help="also write the summary here")
    ap.add_argument("--ai-prefix", help="AI session prefix to compare with humans, "
                    "e.g. ai-openai-gpt-oss-120b-study2")
    ap.add_argument("--review-prefix", help="review-mode (mode C) session prefix to "
                    "summarise: auto-accept quality, spot-check agreement, time saved")
    args = ap.parse_args()

    df, kb_col = load(args.prefix, args.sessions_dir, args.exclude_user)
    res = summarise(df, kb_col)

    print("files read (session, annotator id, decided by a person, by a program only, "
          "same-word fills, of all)")
    for c in coverage(df, kb_col):
        print(f"  {c['session']:16}{c['user'] or '-':>5}{c['human']:>6}{c['script_only']:>6}"
              f"{c['filled']:>6}{c['mentions']:>6}")
    print()

    hdr = f"{'cond':6}{'n':>5}{'base':>8}{'human':>8}{'delta':>8}{'resc':>6}{'brok':>6}{'med s':>8}{'mins':>7}{'revis':>7}"
    print(hdr)
    print("-" * len(hdr))
    for c, s in res.items():
        if not s["n"]:
            print(f"{c:6}{0:>5}   (no usable row: {s.get('excluded_debug', 0)} annotated with gold "
                  f"visible, {s.get('script_only', 0)} set by a program only, "
                  f"{s.get('unknown_top1', 0)} without a known first candidate)")
            continue
        print(f"{c:6}{s['n']:>5}{s['baseline_acc1']:>7.1f}%{s['human_acc1']:>7.1f}%"
              f"{s['delta']:>+7.1f}{s['rescued']:>6}{s['broken']:>6}"
              f"{(s['median_secs'] or 0):>8.1f}{(s['total_mins'] or 0):>7.1f}"
              f"{s['revisit_rate']:>6.0f}%")
    print("\nbase/human = Acc@1 of retrieval top-1 vs the annotator's final answer,")
    print("over the same mentions. resc = baseline wrong -> human right; brok = the reverse.\n")
    for c, s in res.items():
        if s.get("methods"):
            print(f"{c}: {s['methods']}")
    pct = lambda v: "n/a" if v is None else f"{v:.1f}%"  # noqa: E731
    for c, s in res.items():
        if not s["n"]:
            continue
        print(f"\n{c}: of {s['rescued']} rescued and {s['broken']} broken, Auto-match's concept was kept "
              f"in {s['rescued_by_graph']} and {s['broken_by_graph']}")
        print(f"  set by a program only: {s['script_only']}; Acc@1 of all {s['n_final']} final answers "
              f"{pct(s['final_acc1'])}; first candidate unknown: {s['unknown_top1']}")
        print(f"  correct concept on the list: {pct(s['offered_share'])} (Acc@1 {pct(s['acc1_offered'])}, "
              f"otherwise {pct(s['acc1_not_offered'])})")
        print(f"  median work time {s['median_work_secs'] or 0:.1f} s without search and document view; "
              f"away from the page {s['away_mins']:.1f} min; search failed {s['search_failed']}; "
              f"changed after the first decision {s['changed_later']}")

    for c, s in res.items():
        if "by_hint" not in s:
            continue
        print(f"\n{c} feedback ({s['feedback_missing']} decision(s) without feedback)")
        for k, v in sorted(s["by_hint"].items(), key=lambda kv: -kv[1]["n"]):
            print(f"  hint {k:24}{v['n']:>4}  human Acc@1 {v['human_acc1']:5.1f}%")
        for k, v in s["by_confidence"].items():
            print(f"  conf {k:24}{v['n']:>4}  human Acc@1 {v['human_acc1']:5.1f}%")
        if s["panels_opened"]:
            print(f"  panels opened: {s['panels_opened']}")

    contaminated = sum(s.get("excluded_debug", 0) for s in res.values())
    if contaminated:
        print("\n" + "!" * 72)
        print(f"!! {contaminated} row(s) EXCLUDED: annotated while debug_show_gold was on.")
        print("!! Those rows saw the answer. Turning the flag off does not clean them —")
        print("!! clear the affected sessions and re-annotate before reporting numbers.")
        for c, s in res.items():
            if s.get("excluded_debug"):
                print(f"!!   {c}: {s['excluded_debug']} excluded, {s['n']} usable")
        print("!" * 72)

    if args.ai_prefix:
        ai_df, _ = load(args.ai_prefix, args.sessions_dir)
        cmp = compare_human_ai(df, ai_df, kb_col)
        _print_comparison(cmp)
        res = {**res, "human_vs_ai": cmp}

    if args.review_prefix:
        rev_df, rev_kb = load(args.review_prefix, args.sessions_dir)
        rev = summarise_review(rev_df, rev_kb)
        _print_review(rev)
        res = {**res, "review": rev}

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
