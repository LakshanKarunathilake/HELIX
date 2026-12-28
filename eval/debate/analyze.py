"""Join the logged decisions with gold and score them. The only reader of gold.

One population per track: the mentions that every complete method (and the primary pair)
decided. A method that covers under 90% of the mentions (a partial run) does not shrink
it, and its row is marked. Tests treat the document, not the mention, as the unit:
repeats of a text share one model answer and are not independent.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from eltool.llm_annotator import NIL

from .data import Snapshot, id_parts, read_jsonl
from .llm import iter_log

PRIMARY = ("same-views:g1:debate", "same-views:g1:vote")
PIN, MARGIN = 0.90, 0.02
COMPUTED = ("search", "exact-type", "rule")    # no model calls, no confidence
FULL_COVERAGE = 0.9


def correct(answer: str, gold: set[str]) -> bool:
    return answer != NIL and bool(id_parts(answer) & gold)


def mcnemar_p(fixed: int, broke: int) -> float:
    """Exact two-sided binomial test on the discordant pairs."""
    n = fixed + broke
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(fixed, broke) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def sign_flip_p(diffs: dict[str, list[int]]) -> float:
    """Exact two-sided paired randomisation test with the document as the unit: how
    likely is a total difference this large if each document's sign were a coin toss?"""
    nets = [abs(sum(d)) for d in diffs.values() if sum(d)]
    observed = abs(sum(sum(d) for d in diffs.values()))
    if not nets or not observed:
        return 1.0
    ways = {0: 1}
    for net in nets:
        step: dict[int, int] = {}
        for total, count in ways.items():
            for value in (total + net, total - net):
                step[value] = step.get(value, 0) + count
        ways = step
    return sum(c for total, c in ways.items() if abs(total) >= observed) / 2 ** len(nets)


def exact_type_picks(snapshot: Snapshot) -> dict[str, str]:
    """The first candidate holding the mention's given type exactly, else the first one.
    Shows how much of a model's gain the given type alone explains."""
    picks = {}
    for mid, m in snapshot.mentions.items():
        match = [c for c in m["cands"] if m.get("type") in c.get("type_names", ())]
        picks[mid] = (match or m["cands"] or [{"id": NIL}])[0]["id"]
    return picks


def holm(p: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - rank) * value))
        out[name] = running
    return out


def bootstrap(diffs: dict[str, list[int]], seed: int, draws: int = 2000) -> list[float]:
    """95% interval of the accuracy difference (points), resampling documents."""
    docs = [(sum(d), len(d)) for _, d in sorted(diffs.items()) if d]
    if not docs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = [docs[rng.randrange(len(docs))] for _ in docs]
        means.append(100 * sum(s for s, _ in sample) / sum(n for _, n in sample))
    means.sort()
    return [means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]]


def ece(pairs: list[tuple[float, bool]], bins: int = 10) -> float:
    """Expected calibration error of (confidence, was correct)."""
    if not pairs:
        return 0.0
    grouped: dict[int, list] = {}
    for conf, ok in pairs:
        grouped.setdefault(min(bins - 1, int(conf * bins)), []).append((conf, ok))
    return sum(abs(sum(c for c, _ in g) - sum(ok for _, ok in g)) for g in grouped.values()) \
        / len(pairs)


class _Edges:
    """The relations of one document, shaped as the tool's graph client expects."""

    def __init__(self, relations: dict):
        self.relations = relations

    def _edges_among(self, ids):
        wanted = set(ids)
        return [pair for pair in self.relations if pair[0] in wanted and pair[1] in wanted]


def rule_picks(snapshot: Snapshot) -> dict[str, str]:
    """The tool's own graph rule (Neo4jGraphClient.optimize_selection), offline."""
    from eltool.graph_client import Neo4jGraphClient

    picks = {}
    for doc, mids in snapshot.by_doc.items():
        rows = [snapshot.mentions[m] for m in mids]
        result = Neo4jGraphClient.optimize_selection(
            _Edges(snapshot.relations.get(doc, {})),
            [(i, [(c["id"], c["score"]) for c in m["cands"]]) for i, m in enumerate(rows)],
            pin_threshold=PIN, switch_margin=MARGIN,
            # as the paper's offline rule: a repeat is recognised by its long form too
            labels={i: m.get("expanded") or m["text"] for i, m in enumerate(rows)})
        for i, mid in enumerate(mids):
            picks[mid] = result["selections"].get(str(i), NIL)
    return picks


def _pct(n: int, d: int) -> float:
    return 100 * n / d if d else 0.0


def analyze_track(snapshot: Snapshot, gold: dict[str, set], decisions: list[dict],
                  calls: dict[str, dict], seed: int) -> dict:
    ids = snapshot.order
    reachable = {m: any(id_parts(c["id"]) & gold[m] for c in snapshot.mentions[m]["cands"])
                 for m in ids}
    methods: dict[str, dict[str, dict]] = {}
    for d in decisions:
        methods.setdefault(d["method"], {})[d["id"]] = d
    methods["search"] = {m: {"answer": (snapshot.mentions[m]["cands"] or [{"id": NIL}])[0]["id"],
                             "calls": []} for m in ids}
    methods["rule"] = {m: {"answer": a, "calls": []} for m, a in rule_picks(snapshot).items()}
    methods["exact-type"] = {m: {"answer": a, "calls": []}
                             for m, a in exact_type_picks(snapshot).items()}
    right = {name: {m: correct(d["answer"], gold[m]) for m, d in got.items()}
             for name, got in methods.items()}

    population = set(ids)
    for name, got in methods.items():
        if name in PRIMARY or len(got) >= FULL_COVERAGE * len(ids):
            population &= set(got)

    scores = {}
    for name, got in sorted(methods.items()):
        on = [m for m in ids if m in got and m in population]
        nil = [m for m in on if got[m]["answer"] == NIL]
        reach = [m for m in on if reachable[m]]
        used = [[calls.get(k, {}) for k in got[m]["calls"]] for m in on]
        scores[name] = {
            "partial": len(on) < len(population),
            "distinct_calls": len({k for m in on for k in got[m]["calls"]}),
            "n": len(on), "acc1": _pct(sum(right[name][m] for m in on), len(on)),
            "n_reachable": len(reach),
            "acc1_reachable": _pct(sum(right[name][m] for m in reach), len(reach)),
            "nil_share": _pct(len(nil), len(on)),
            "nil_on_unreachable": _pct(sum(not reachable[m] for m in nil), len(nil)),
            "ece": None if name in COMPUTED else
            ece([(got[m]["confidence"], right[name][m]) for m in on]),
            "calls_per_mention": sum(len(u) for u in used) / len(on) if on else 0.0,
            "tokens_per_mention": round(sum(
                (c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0)
                for u in used for c in u) / len(on)) if on else 0,
            "seconds_per_mention": sum(c.get("latency_s") or 0 for u in used for c in u)
            / len(on) if on else 0.0}

    def compare(a: str, b: str) -> dict | None:
        if a not in methods or b not in methods:
            return None
        shared = [m for m in ids
                  if m in population and m in methods[a] and m in methods[b]]
        fixed = sum(right[a][m] and not right[b][m] for m in shared)
        broke = sum(right[b][m] and not right[a][m] for m in shared)
        diffs: dict[str, list[int]] = {}
        for m in shared:
            diffs.setdefault(snapshot.mentions[m]["doc"], []).append(
                int(right[a][m]) - int(right[b][m]))
        return {"a": a, "b": b, "n": len(shared), "p": sign_flip_p(diffs),
                "documents": len(diffs),
                "distinct_texts": len({(snapshot.mentions[m]["doc"], snapshot.mentions[m]["text"])
                                       for m in shared}),
                "acc_a": _pct(sum(right[a][m] for m in shared), len(shared)),
                "acc_b": _pct(sum(right[b][m] for m in shared), len(shared)),
                "fixed": fixed, "broke": broke, "p_mcnemar": mcnemar_p(fixed, broke),
                "ci95": bootstrap(diffs, seed)}

    pairs = {"primary": PRIMARY,
             "debate_vs_judge": (PRIMARY[0], "same-views:g1:judge"),
             "debate_vs_samples": (PRIMARY[0], "same-views:g1:samples-vote"),
             "graph_on_vs_off": (PRIMARY[0], "same-views:g0:debate"),
             "rule_vs_search": ("rule", "search"),
             "samples_debate_vs_vote": ("same-samples:g1:debate", "same-samples:g1:vote")}
    for name in list(methods):
        kind, _, agent = name.partition(":")
        if kind == "graph":
            pairs[f"{name}_vs_single"] = (name, f"single:{agent}")
            pairs[f"{name}_vs_rule"] = (name, "rule")
        elif kind == "graph-top1":
            pairs[f"{name}_vs_rule"] = (name, "rule")
        elif name.endswith(":debate") and not name.startswith("same-"):
            pairs[f"{name}_vs_vote"] = (name, name[:-len("debate")] + "vote")
    comparisons = {key: got for key, (a, b) in pairs.items() if (got := compare(a, b))}

    debate = {}
    for name, got in methods.items():
        if not name.endswith(":debate"):
            continue
        rows = [d for m, d in got.items() if m in population]
        vote = right.get(name[:-len("debate")] + "vote", {})
        talked = [d for d in rows if d["basis"] != "agreed"]
        judged = [d for d in rows if d["basis"].startswith("judge")]
        debate[name] = {
            "n": len(rows),
            "agreed_at_start": sum(d["basis"] == "agreed" for d in rows),
            "agreed_in_debate": sum(d["basis"] == "debate" for d in rows),
            "rounds": {str(r): sum(d["basis"] == "debate" and
                                   len(d["trace"]["rounds"]) == r for d in rows) for r in (1, 2)},
            "judged": len(judged),
            "judge_correct": sum(right[name][d["id"]] for d in judged),
            "judge_reachable": sum(reachable[d["id"]] for d in judged),
            "judge_override": sum(d["basis"] == "judge_override" for d in judged),
            "wrong_agreement": sum(d["basis"] in ("agreed", "debate")
                                   and not right[name][d["id"]] for d in rows),
            "fixed_over_vote": sum(right[name][d["id"]] and not vote[d["id"]]
                                   for d in talked if d["id"] in vote),
            "broke_over_vote": sum(vote[d["id"]] and not right[name][d["id"]]
                                   for d in talked if d["id"] in vote)}

    graph = {}
    for name, got in methods.items():
        if not name.startswith(("graph:", "graph-top1:")):
            continue
        reviewed = [d for m, d in got.items() if "before" in d and m in population]
        graph[name] = {
            "reviewed": len(reviewed),
            "correct": sum(right[name][d["id"]] for d in reviewed),
            "rule_correct": sum(right["rule"][d["id"]] for d in reviewed),
            "changed": sum(d["before"] != d["answer"] for d in reviewed),
            "fixed": sum(right[name][d["id"]] and not correct(d["before"], gold[d["id"]])
                         for d in reviewed),
            "broke": sum(correct(d["before"], gold[d["id"]]) and not right[name][d["id"]]
                         for d in reviewed)}

    # if mentions the vote answered were lost by debate, count them against debate
    sensitivity = None
    if all(name in methods for name in PRIMARY):
        debate_right, vote_right = right[PRIMARY[0]], right[PRIMARY[1]]
        diffs: dict[str, list[int]] = {}
        for m in vote_right:
            diffs.setdefault(snapshot.mentions[m]["doc"], []).append(
                int(debate_right.get(m, False)) - int(vote_right[m]))
        sensitivity = {"n": len(vote_right), "lost_by_debate": len(set(vote_right) - set(debate_right)),
                       "difference": _pct(sum(map(sum, diffs.values())), len(vote_right)),
                       "p": sign_flip_p(diffs)}

    return {"mentions": len(ids), "reachable": sum(reachable.values()),
            "population": len(population),
            "population_reachable": sum(reachable[m] for m in population),
            "primary_if_losses_count_against_debate": sensitivity,
            "methods": scores, "comparisons": comparisons, "debate": debate, "graph": graph,
            "missing": {name: len(ids) - len(got) for name, got in methods.items()}}


ROWS = [("search", "Search top-1"), ("exact-type", "Search, exact type first"),
        ("rule", "Graph rule (tool)"),
        ("single:V1", "Single agent, V1"), ("single:V2", "Single agent, V2"),
        ("single:V3", "Single agent, V3"), ("graph:V1", "V1 + LLM graph step"),
        ("graph:V2", "V2 + LLM graph step"), ("graph:V3", "V3 + LLM graph step"),
        ("same-views:g0:vote", "Views, vote"), ("same-views:g0:judge", "Views, judge only"),
        ("same-views:g0:debate", "Views, debate + judge"),
        ("same-views:g1:vote", "Views + graph, vote"),
        ("same-views:g1:judge", "Views + graph, judge only"),
        ("same-views:g1:debate", "Views + graph, debate + judge"),
        ("same-views:g1:samples-vote", "Equal-calls sample vote"),
        ("same-samples:g1:vote", "Samples + graph, vote"),
        ("same-samples:g1:debate", "Samples + graph, debate + judge")]
TRACK_NAMES = {"medmentions": "MedMentions", "bc5cdr-chem": "BC5CDR chem.",
               "bc5cdr-dis": "BC5CDR dis."}


def latex_table(reports: dict[str, dict], split: str, holm_p: dict[str, float]) -> str:
    tracks = [t for t in TRACK_NAMES if t in reports] + [t for t in reports if t not in TRACK_NAMES]
    known = {name for name, _ in ROWS}
    extra = sorted({m for r in reports.values() for m in r["methods"]
                    if m not in known and not m.startswith("graph-top1:")})
    note = ("" if split == "test"
            else " \\textbf{Measured on the development set --- not for the paper.}")
    ps = "; ".join(f"{TRACK_NAMES.get(t, t)} $p={holm_p[t]:.3g}$" for t in tracks if t in holm_p)
    sizes = "; ".join(f"{TRACK_NAMES.get(t, t)} {reports[t]['population']} of "
                      f"{reports[t]['mentions']}" for t in tracks)
    if split == "test" and any(r["population"] < 0.995 * r["mentions"] for r in reports.values()):
        note += " \\textbf{INCOMPLETE RUN --- rerun failed calls before using.}"
    lines = [
        "\\begin{table}[t]",
        "\\caption{LLM-only annotation: \\accone{} on MedMentions and BC5CDR, with the model "
        f"calls each mention's decision rests on. Mentions scored: {sizes}. Debate against vote, "
        f"paired randomisation test over documents, Holm-corrected: {ps}. "
        f"$\\dagger$: partial run, fewer mentions.{note}}}",
        "\\label{tab:debate}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "rr" * len(tracks) + "}", "\\toprule",
        "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{TRACK_NAMES.get(t, t)}}}"
                                 for t in tracks) + " \\\\",
        " & " + " & ".join(["\\accone{} & calls"] * len(tracks)) + " \\\\", "\\midrule"]
    for name, label in ROWS + [(m, m.replace("_", "\\_")) for m in extra]:
        cells = []
        for t in tracks:
            s = reports[t]["methods"].get(name)
            mark = "$\\dagger$" if s and s.get("partial") else ""
            cells.append(f"{s['acc1']:.1f}{mark} & {s['calls_per_mention']:.1f}"
                         if s and s["n"] else "-- & --")
        if any(c != "-- & --" for c in cells):
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    lines.append("Reachable (ceiling) & " + " & ".join(
        f"{_pct(reports[t]['population_reachable'], reports[t]['population']):.1f} & --"
        for t in tracks) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def call_costs(path: Path) -> tuple[dict[str, dict], int]:
    """({key: tokens and latency of its answer}, failed attempts), without the prompts."""
    calls: dict[str, dict] = {}
    failed = 0
    for r in iter_log(path):
        failed += bool(r.get("error"))
        if r.get("answer"):
            calls[r["key"]] = {k: r.get(k) for k in
                               ("prompt_tokens", "completion_tokens", "latency_s")}
    return calls, failed


def main(snapshots: list[str], run_dir: str, seed: int) -> int:
    reports, splits = {}, set()
    for folder in map(Path, snapshots):
        out = Path(run_dir) / folder.name
        if not (out / "decisions.jsonl").exists():
            print(f"[{folder.name}] no decisions yet; skipped")
            continue
        snap = Snapshot.load(folder)
        frozen = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if frozen["snapshot"] != snap.digest():
            raise SystemExit(f"{out} was not run on this snapshot")
        gold = {g["id"]: set(g["gold"]) for g in read_jsonl(folder / "gold.jsonl")}
        calls, failed = call_costs(out / "calls.jsonl")
        track, _, split = folder.name.rpartition(".")
        splits.add(split)
        report = analyze_track(snap, gold, read_jsonl(out / "decisions.jsonl"), calls, seed)
        report["failed_attempts"] = failed
        reports[track] = report
    if not reports:
        raise SystemExit("nothing to analyze")
    if len(splits) > 1:
        raise SystemExit("do not mix dev and test snapshots in one report")
    holm_p = holm({t: r["comparisons"]["primary"]["p"] for t, r in reports.items()
                   if "primary" in r["comparisons"]})
    root = Path(run_dir)
    split = splits.pop()
    (root / "report.json").write_text(json.dumps(
        {"split": split, "primary_holm_p": holm_p, "tracks": reports}, indent=1),
        encoding="utf-8")
    (root / "tab-debate.tex").write_text(latex_table(reports, split, holm_p), encoding="utf-8")
    for track, r in reports.items():
        print(f"\n=== {track} {split}: {r['population']} of {r['mentions']} mentions scored, "
              f"{_pct(r['population_reachable'], r['population']):.1f}% reachable ===")
        if r["population"] < r["mentions"]:
            print(f"  WARNING: {r['mentions'] - r['population']} mentions are missing an answer; "
                  "run again to retry the failed calls")
        for name, s in r["methods"].items():
            print(f"  {name:32} n={s['n']:5}  Acc@1 {s['acc1']:5.1f}  reachable "
                  f"{s['acc1_reachable']:5.1f}  calls {s['calls_per_mention']:4.1f}  "
                  f"missing {r['missing'][name]}")
        c = r["comparisons"].get("primary")
        if c:
            print(f"  primary: debate {c['acc_a']:.2f} vs vote {c['acc_b']:.2f} on {c['n']} "
                  f"(+{c['fixed']} / -{c['broke']}), p={c['p']:.3g}, Holm {holm_p[track]:.3g}, "
                  f"95% CI {c['ci95'][0]:+.2f}..{c['ci95'][1]:+.2f}")
    print(f"\nwrote {root / 'report.json'} and {root / 'tab-debate.tex'}")
    return 0
