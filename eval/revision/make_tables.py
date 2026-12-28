"""LaTeX tables and pgfplots figures of the revision, from results/*.json only.

    python -m eval.revision.make_tables                 -> eval/out/revision/tex/
    python -m eval.revision.make_tables --rehearsal     -> eval/out/revision/tex/rehearsal/, simulated model answers,
                                                           every caption stamped SIMULATED
    python -m eval.revision.make_tables --compile       also builds check.pdf with tectonic and one PNG per page

Tables 1, 3, 4, 5 and Figs. 2 to 6. A missing input gives a framed "waits for ..." box, never a number.
Figures: 119 mm wide, vector, no title inside; search #0072B2, graph #009E73, LLM #D55E00, baselines grey.
"""
from __future__ import annotations

import argparse
import functools
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from eval.revision import core

TEX = core.OUT / "tex"
CORPORA = (("medmentions", "MedMentions"), ("bc5cdr-chem", "BC5CDR-chemical"), ("bc5cdr-dis", "BC5CDR-disease"))
T_NAME = {"random": "random order", "names": "most names", "degree": "degree", "doclinks": "document links",
          "names_degree": "names + degree (fitted)", "names_degree_links": "names + degree + links (fitted)",
          "near_tie_rule": "near-tie graph rule"}
P_NAME = {"never": "no call", "always": "always", "tie": "exact tie", "gap02": r"gap $\le$ 0.02",
          "gap05": r"gap $\le$ 0.05", "tie_or_below90": r"tie or top $<$ 0.90"}
N_NAME = {"keep": "NIL kept", "forced": r"NIL $\to$ T"}
BIN_NAME = {"tie": "tie", "gap<=0.02": r"$\le$0.02", "0.02<gap<=0.05": "0.02--0.05", "0.05<gap<=0.10": "0.05--0.10",
            "gap>0.10": r"$>$0.10", "one candidate": "one cand."}

STYLE = r"""%% colours and plot style of the HELIX revision figures (written by eval/revision/make_tables.py)
\definecolor{hxsearch}{HTML}{0072B2}
\definecolor{hxgraph}{HTML}{009E73}
\definecolor{hxllm}{HTML}{D55E00}
\colorlet{hxbase}{black!55}
\usetikzlibrary{calc}
\usetikzlibrary{patterns}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18,
  hx/.style={width=119mm, height=55mm, font=\footnotesize, axis lines*=left, tick align=outside,
    tick label style={font=\footnotesize, black!85}, label style={font=\footnotesize, black!85},
    legend style={font=\footnotesize, draw=none, fill=none}, legend cell align=left,
    ymajorgrids, grid style={black!12}, every axis plot/.append style={line width=0.8pt}},
  hxerr/.style={error bars/y dir=both, error bars/y explicit, error bars/error bar style={line width=0.6pt}},
  hxxerr/.style={error bars/x dir=both, error bars/x explicit, error bars/error bar style={line width=0.6pt}}}
"""


class Inputs:
    """results/*.json by name; in a rehearsal the scenario files are the simulated ones."""

    def __init__(self, results: Path, scenario_dir: Path | None = None, simulate_missing: bool = False):
        self.results, self.scenario_dir, self.simulate_missing = results, scenario_dir, simulate_missing

    def get(self, name: str):
        folder = self.scenario_dir if (self.scenario_dir and name.startswith("scenarios")) else self.results
        path = folder / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text())
            if self.simulate_missing and name in SIMULATORS:
                data = SIMULATORS[name](data)
            return data
        return SIMULATORS[name]({}) if self.simulate_missing and name in SIMULATORS else None


# -- small helpers ------------------------------------------------------------------------------------------------------

def f(x, d: int = 2) -> str:
    return "--" if x is None else f"{x:.{d}f}"


def thousands(x) -> str:
    return "--" if x is None else f"{int(round(x)):,}"


def iv(c, d: int = 2) -> str:
    return "--" if not c else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def signed(x, d: int = 2) -> str:
    return "--" if x is None else f"{x:+.{d}f}"


def pval(p) -> str:
    if p is None:
        return "--"
    return f"{p:.2g}" if p >= 1e-3 else r"$<$0.001"


def dig(data, *keys):
    for k in keys:
        if not isinstance(data, dict) or k not in data:
            return None
        data = data[k]
    return data


def caption(text: str, sim: bool) -> str:
    return (r"\textbf{SIMULATED: rehearsal values, not results.} " if sim else "") + text


def waiting(kind: str, label: str, text: str, sim: bool, why: str) -> str:
    env = "table" if kind == "table" else "figure"
    box = rf"\fbox{{\parbox{{110mm}}{{\centering\footnotesize waits for {why}}}}}"
    cap = rf"\caption{{{caption(text, sim)}}}"
    return (f"\\begin{{{env}}}[tbp]\n\\centering\n" + (cap + "\n" + box if env == "table" else box + "\n" + cap) +
            f"\n\\label{{{label}}}\n\\end{{{env}}}\n")


def scenario(c: dict) -> str:
    return f"{T_NAME[c['T']]}; {P_NAME[c['P']]}; {N_NAME[c['N']]}"


# -- Table 1: corpora and knowledge bases -------------------------------------------------------------------------------

def table1(inp: Inputs, sim: bool) -> str:
    inv = inp.get("inventory")
    text = ("Corpora and knowledge bases. Counts are over all mentions of each split; shares of test mentions; "
            "concepts with updated identifiers unless marked old.")
    if not inv or "corpora" not in inv:
        return waiting("table", "tab:corpora", text, sim, "results/inventory.json")
    c, g, ix = inv["corpora"], inv.get("generalisation", {}), inv.get("indexes", {})
    kb = {"medmentions": "umls", "bc5cdr-dis": "mesh", "bc5cdr-chem": "mesh"}
    row = lambda label, fn: label + " & " + " & ".join(fn(d) for d, _ in CORPORA) + r" \\"
    lines = [row(f"Mentions, {s}", lambda d, s=s: thousands(dig(c, d, s, "mentions"))) for s in core.SPLITS]
    lines += [row(f"Documents, {s}", lambda d, s=s: thousands(dig(c, d, s, "documents"))) for s in core.SPLITS]
    lines += [row("Distinct concepts, test", lambda d: thousands(dig(c, d, "test", "concepts_updated"))),
              row("Mentions per document, median", lambda d: f(dig(c, d, "test", "mentions_per_document", "median"), 0)),
              row(r"Concept not in train (\%)", lambda d: f(dig(g, d, "test", "concept_not_in_train"), 1)),
              row(r"Wording not in train (\%)", lambda d: f(dig(g, d, "test", "wording_not_in_train"), 1)),
              row(r"Long form of an abbreviation (\%)", lambda d: f(dig(c, d, "test", "abbreviation_long_form_share"), 1)),
              row(r"Gold concept in the index, old ids (\%)",
                  lambda d: f(dig(ix, kb[d], "gold_coverage", d, "test", "mentions_old_ids"), 1)),
              row(r"Gold concept in the index, updated ids (\%)",
                  lambda d: f(dig(ix, kb[d], "gold_coverage", d, "test", "mentions_updated_ids"), 1)),
              row(r"Gold concept has exactly this name (\%)",
                  lambda d: f(dig(ix, kb[d], "ambiguity", d, "test", "text", "gold_has_exact_name"), 1)),
              row(r"Text matches two or more concepts (\%)",
                  lambda d: f(dig(ix, kb[d], "ambiguity", d, "test", "text", "matches_two_or_more"), 1))]
    k = lambda name, *keys: dig(ix, name, "index", *keys)
    gr = inv.get("graph", {})
    kbrow = lambda label, fn: label + " & " + " & ".join(fn(x) for x in ("umls", "mesh")) + r" \\"
    npc = lambda x: "{}, {}, {}, {}".format(*(f(k(x, "names_per_concept", s), 2 if s == "mean" else 0)
                                              for s in ("mean", "median", "p95", "max")))
    deg = {"umls": dig(gr, "umls", "degree"), "mesh": dig(gr, "mesh", "degree_induced")}
    links = {"umls": (dig(gr, "umls", "linked_concepts"), dig(gr, "umls", "distinct_links")),
             "mesh": (dig(gr, "mesh", "induced", "linked_concepts"), dig(gr, "mesh", "induced", "distinct_links"))}
    lines2 = [kbrow("Concepts / names", lambda x: f"{thousands(k(x, 'concepts'))} / {thousands(k(x, 'names'))}"),
              kbrow("Names per concept: mean, median, 95th pct., max", npc),
              kbrow(r"Concepts with one name (\%)", lambda x: f(k(x, "one_name_share"), 1)),
              kbrow(r"Names shared by several concepts (\%)", lambda x: f(k(x, "shared_string_share"), 2)),
              kbrow("Graph: linked concepts / distinct links",
                    lambda x: f"{thousands(links[x][0])} / {thousands(links[x][1])}"),
              kbrow("Links per concept: mean, median, 95th pct., max",
                    lambda x: "--" if not deg[x] else "{}, {}, {}, {}".format(
                        f(deg[x]["mean"], 1), f(deg[x]["median"], 0), f(deg[x]["p95"], 0), thousands(deg[x]["max"])))]
    head = " & ".join(n for _, n in CORPORA)
    return (r"\begin{table}[tbp]" "\n" r"\centering\footnotesize" "\n"
            rf"\caption{{{caption(text + ' MeSH graph: links among MeSH concepts through their UMLS concepts (MRREL 2025AA).', sim)}}}" "\n"
            r"\label{tab:corpora}" "\n" r"\begin{tabular}{@{}lrrr@{}}" "\n" r"\toprule" "\n"
            rf" & {head} \\" "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\midrule" "\n"
            r"Knowledge base & UMLS 2025AA & MeSH & \\" "\n" r"\midrule" "\n" +
            "\n".join(x.replace(r" \\", r" & \\") for x in lines2) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
            r"\end{table}" "\n")


# -- Table 3: retrieval step by step ------------------------------------------------------------------------------------

STEPS = ("partial search, no type", "partial search, type after", "full search, no type", "full search, inside type",
         "full search, inside type, long form (strong lists)")


def table3(inp: Inputs, sim: bool) -> str:
    r = inp.get("retrieval")
    text = ("Retrieval step by step, from today's search to the strong lists. Acc@1 and Acc@10 "
            "(\\%), all mentions, updated ids, ties in random order (expected value).")
    if not r or not r.get("R1_R2"):
        return waiting("table", "tab:retrieval", text, sim, "results/retrieval.json (R1\\_R2)")
    find = lambda d, s, step: next((e for e in r["R1_R2"] if e.get("dataset") == d and e.get("split") == s and
                                    e.get("setting") == step and e.get("ids") == "updated"), {})
    lines = []
    for split in ("dev", "test"):
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{split}}}}} \\")
        for step in STEPS:
            cells = [f"{f(find(d, split, step).get('acc1'))} & {f(find(d, split, step).get('acc10'))}" for d, _ in CORPORA]
            lines.append(f"{step.replace('(strong lists)', '').strip(', ')} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in CORPORA)
    return (r"\begin{table}[tbp]" "\n" r"\centering\footnotesize" "\n" rf"\caption{{{caption(text, sim)}}}" "\n"
            r"\label{tab:retrieval}" "\n" r"\begin{tabular}{@{}lrrrrrr@{}}" "\n" r"\toprule" "\n"
            rf" & {head} \\" "\n" r"\cmidrule(l){2-3}\cmidrule(l){4-5}\cmidrule(l){6-7}" "\n"
            r"Setting & Acc@1 & Acc@10 & Acc@1 & Acc@10 & Acc@1 & Acc@10 \\" "\n" r"\midrule" "\n" +
            "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")


# -- Table 4: graph evidence --------------------------------------------------------------------------------------------

def table4(inp: Inputs, sim: bool) -> str:
    g = inp.get("graph")
    text = ("Graph evidence against simpler choices: difference in Acc@1 (points, updated ids) with a 95\\% interval "
            "from resampling documents and a sign-flip p over documents. Fixed, broken and wrong to another wrong "
            "are counted where both methods give one answer per mention.")
    if not g or not any(s in g for s in ("dev", "test")):
        return waiting("table", "tab:graph", text, sim, "results/graph.json (dev, test)")
    rows = [("MedMentions", "document links $-$ random", ("e1_medmentions", "stats", "doclinks_vs_random")),
            ("MedMentions", "document links $-$ other-document links", ("e1_medmentions", "stats", "doclinks_vs_otherdoc_links")),
            ("MedMentions", "names + degree + links $-$ names + degree", ("e3_medmentions", "stats", "links_vs_names_degree")),
            ("MedMentions", "same, links on a random graph instead", ("e3_medmentions", "stats", "links_vs_randomgraph")),
            ("MedMentions", "near-tie rule $-$ first candidate", ("near_ties", "medmentions", "vs_first")),
            ("BC5CDR-dis.", "near-tie rule $-$ first candidate", ("near_ties", "bc5cdr-dis", "vs_first")),
            ("BC5CDR-chem.", "near-tie rule $-$ first candidate", ("near_ties", "bc5cdr-chem", "vs_first"))]
    lines = []
    for split in ("dev", "test"):
        if split not in g:
            lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{split}: waits for results/graph.json}}}} \\")
            continue
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{split}}}}} \\")
        for corpus, label, keys in rows:
            s = dig(g[split], *keys) or {}
            cnt = lambda k: thousands(s[k]) if k in s else "--"
            lines.append(f"{corpus} & {label} & {cnt('fixed')} & {cnt('broken')} & {cnt('wrong_to_other_wrong')} & "
                         f"{signed(s.get('difference'))} & {iv(s.get('ci95'))} & {pval(s.get('p'))}" + r" \\")
    holm = dig(g, "test", "family_B", "holm")
    note = ("" if not holm else " Family B, Holm-adjusted p on test: " +
            "; ".join(f"{k.replace('_', ' ')} {pval(v)}" for k, v in holm.items()) + ".")
    return (r"\begin{table}[tbp]" "\n" r"\centering\footnotesize" "\n" rf"\caption{{{caption(text + note, sim)}}}" "\n"
            r"\label{tab:graph}" "\n" r"\begin{tabular}{@{}llrrrrrr@{}}" "\n" r"\toprule" "\n"
            r"Corpus & Comparison & Fixed & Broken & W$\to$W & Net & 95\% interval & p \\" "\n" r"\midrule" "\n" +
            "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")


# -- Table 5: selective calls -------------------------------------------------------------------------------------------

def table5(inp: Inputs, sim: bool) -> str:
    runs = [(label, inp.get(name)) for label, name in (("Qwen3.8-27B", "scenarios.test"),
                                                       ("MedGemma 2 26B", "scenarios.test.medgemma"))]
    runs = [(label, r) for label, r in runs if r]
    text = ("Selective calls on test: accuracy and cost of each choice. Acc@1 (\\%, updated ids; old ids in "
            "parentheses) with a 95\\% document interval; distinct requests and tokens per mention (repeated prompts "
            "count once); share of mentions sent. Without a call, ties are in random order (expected value). "
            "Best and common scenarios were chosen on dev.")
    if not runs:
        return waiting("table", "tab:llm", text, sim, "results/scenarios.test.json")
    lines = []
    for model, res in runs:
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{model}}}}} \\")
        for d, name in CORPORA:
            c = dig(res, "corpora", d)
            if not c:
                continue
            rr = c["rows"]
            alone = res["selection"].get("best_tiebreaker_alone", {}).get(d)
            show = [("Search, ties at random", rr["search, ties at random"]),
                    (f"Best tie-breaker alone ({T_NAME.get(alone, '?')})", rr.get("best tie-breaker alone (dev)")),
                    ("Always call", rr["always (random, NIL kept)"]),
                    (f"Best scenario: {scenario(rr['best scenario'])}", rr["best scenario"]),
                    (f"Common scenario: {scenario(rr['common scenario'])}", rr["common scenario"])]
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\quad\emph{{{name}}}}} \\")
            for label, m in show:
                if not m:
                    continue
                lines.append(f"\\hangindent=1em {label} & {f(m['acc'])} ({f(m['acc_old'])}) & {iv(m.get('ci95'))} & "
                             f"{f(m['requests_per_mention'], 3)} & {f(m['sent_share'], 1)} & "
                             f"{thousands(m['prompt_tokens_per_mention'])} & {f(m['output_tokens_per_mention'], 1)}" + r" \\")
            a = res["family_a"].get(d)
            if a:
                lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\quad\footnotesize\emph{{Common $-$ always with the same T and N:}} "
                             rf"{signed(a['difference'])} points {iv(a['ci95'])}, Holm p {pval(a['p_holm'])}, "
                             rf"non-inferior at 0.5 points: {'yes' if a['non_inferior'] else 'no'}}} \\")
    return (r"\begin{table*}[tbp]" "\n" r"\centering\footnotesize\setlength{\tabcolsep}{4pt}" "\n" rf"\caption{{{caption(text, sim)}}}" "\n"
            r"\label{tab:llm}" "\n" r"\begin{tabular}{@{}p{58mm}rrrrrr@{}}" "\n" r"\toprule" "\n"
            r"Method & Acc@1 & 95\% interval & Requests & Sent (\%) & Prompt tok. & Output tok. \\" "\n"
            r" & & & per mention & & per mention & per mention \\" "\n" r"\midrule" "\n" +
            "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table*}" "\n")


# -- figures ------------------------------------------------------------------------------------------------------------

def figure(body: str, text: str, label: str, sim: bool) -> str:
    stamp = (r"\node[anchor=south east, font=\footnotesize\bfseries, text=red!70!black] at (current bounding box.north east)"
             r" {SIMULATED};" "\n") if sim else ""
    return (r"\begin{figure}[tbp]" "\n" r"\centering" "\n" r"\begin{tikzpicture}" "\n" + body + stamp +
            r"\end{tikzpicture}" "\n" rf"\caption{{{caption(text, sim)}}}" "\n" rf"\label{{{label}}}" "\n" r"\end{figure}" "\n")


def fig2(inp: Inputs, sim: bool) -> str:
    inv, ds = inp.get("inventory"), inp.get("dictionary_size")
    text = ("Few names are ambiguous, but many mentions are. (a) Test mentions by the number of concepts that have "
            "exactly the mention's text as a name (\\% of mentions); names shared by two or more concepts: "
            "{u}\\% of UMLS names, {m}\\% of MeSH names. (b) MedMentions dev Acc@1 against dictionary size, mean of "
            "three samples (bars: lowest and highest), gold concepts always included (diagnostic); open mark: a dictionary "
            "of 250,000 concepts that holds every concept sharing a name with a gold concept; updated ids, ties at random.")
    amb = lambda d: dig(inv, "indexes", "umls" if d == "medmentions" else "mesh", "ambiguity", d, "test", "text", "bins")
    if not inv or not all(amb(d) for d, _ in CORPORA):
        return waiting("figure", "fig:ambiguity", text.format(u="?", m="?"), sim, "results/inventory.json (ambiguity)")
    text = text.format(u=f(dig(inv, "indexes", "umls", "index", "shared_string_share"), 1),
                       m=f(dig(inv, "indexes", "mesh", "index", "shared_string_share"), 2))
    bins = list(amb("medmentions"))
    marks = ("*", "square*", "triangle*")
    shades = ("black!80", "black!50", "black!25")
    a = [r"\begin{axis}[hx, name=a, width=62mm, height=52mm, ybar=0.5pt, bar width=3.2pt, ymin=0, ymax=100,"
         rf" symbolic x coords={{{','.join(bins)}}}, xtick=data, ylabel={{Test mentions (\%)}},"
         r" xlabel={Concepts with exactly this name}, legend style={at={(0.5,-0.36)}, anchor=north},"
         r" legend image code/.code={\draw[#1] (0cm,-0.6ex) rectangle (1.6ex,0.6ex);},"
         r" title style={font=\footnotesize}, title={(a)}]"]
    for (d, name), shade in zip(CORPORA, shades):
        coords = " ".join(f"({b},{amb(d)[b]:.1f})" for b in bins)
        a.append(rf"\addplot[fill={shade}, draw=none] coordinates {{{coords}}};" "\n" rf"\addlegendentry{{{name}}}")
    a.append(r"\end{axis}")
    e4 = [e for e in (ds or {}).get("E4", []) if e.get("ids") == "updated"]
    if not any(e.get("added") == "random" for e in e4):
        b = [r"\node[anchor=west, draw, font=\footnotesize, text width=45mm, align=center] at ($(a.east)+(12mm,0)$)"
             r" {(b) waits for results/dictionary\_size.json};"]
    else:
        b = [r"\begin{axis}[hx, at={($(a.east)+(15mm,0)$)}, anchor=west, width=62mm, height=52mm, xmode=log,"
             r" xlabel={Concepts in the dictionary}, ylabel={Acc@1 (\%)}, title={(b)}, title style={font=\footnotesize},"
             r" ymin=50, ymax=80, xtick={50000,250000,1000000,3274027}, xticklabels={50k,250k,1M,3.3M}, xminorticks=false,"
             r" legend style={at={(0.5,-0.36)}, anchor=north}]"]
        for added, typed, style, label in (
                ("random", True, "mark=square*, dashed, mark options={solid}", "inside the type"),
                ("random", False, "mark=*, solid", "no type"),
                ("sharing a name with a gold concept first", False, "only marks, mark=o", "no type, shared names first")):
            by = {}
            for e in e4:
                if e.get("inside_type") == typed and e.get("added") == added:
                    by.setdefault(e["size"], []).append(e["acc1"])
            pts = []
            for size in sorted(by):
                v = by[size]
                mean = sum(v) / len(v)
                pts.append(f"({size},{mean:.2f}) += (0,{max(v) - mean:.2f}) -= (0,{mean - min(v):.2f})")
            if pts:
                b.append(rf"\addplot[color=hxsearch, {style}, mark size=1.7pt, hxerr] coordinates {{{' '.join(pts)}}};"
                         rf"\addlegendentry{{{label}}}")
        b.append(r"\end{axis}")
    return figure("\n".join(a + b) + "\n", text, "fig:ambiguity", sim)


def fig3(inp: Inputs, sim: bool) -> str:
    r = inp.get("retrieval")
    text = ("Recall at $k$ by search, MedMentions test (\\% of mentions with a correct concept in the first $k$; "
            "updated ids; ties at random); dashed lines without the type, solid with it, the thick line for the strong lists.")
    if not r or not r.get("R1_R2"):
        return waiting("figure", "fig:recall", text, sim, "results/retrieval.json (R1\\_R2)")
    looks = ("color=black!45, mark=o, dashed", "color=black!70, mark=square*, solid", "color=hxsearch!60, mark=triangle, dashed",
             "color=hxsearch!60, mark=diamond*, solid", "color=hxsearch, mark=*, solid, line width=1.5pt")
    a = [r"\begin{axis}[hx, width=66mm, height=54mm, xmode=log, xlabel={$k$}, ylabel={Recall at $k$ (\%)},"
         r" xtick={1,2,5,10,20,50,100}, xticklabels={1,2,5,10,20,50,100}, ymin=40, ymax=100, ytick={40,60,80,100},"
         r" legend style={at={(1.02,0.0)}, anchor=south west, font=\footnotesize}]"]
    for step, look in zip(STEPS, looks):
        e = next((e for e in r["R1_R2"] if e.get("dataset") == "medmentions" and e.get("split") == "test"
                  and e.get("setting") == step and e.get("ids") == "updated"), None)
        if e:
            pts = " ".join(f"({k},{v:.2f})" for k, v in sorted(e["recall"].items(), key=lambda kv: int(kv[0])))
            a.append(rf"\addplot[{look}, mark options={{solid}}, mark size=1.5pt] coordinates {{{pts}}};"
                     "\n" rf"\addlegendentry{{{step.replace(', long form (strong lists)', ', long form')}}}")
    a.append(r"\end{axis}")
    return figure("\n".join(a) + "\n", text, "fig:recall", sim)


def fig_rank(inp: Inputs, sim: bool) -> str:
    r = inp.get("retrieval")
    text = ("Where the correct concept ends up: its rank on the strong lists, test (\\% of mentions; ties by "
            "expected value); not in the first 100 includes concepts that the type excludes; the MedMentions bar is the "
            "thick line of the recall figure read at $k=1$, $10$ and $100$.")
    if not r or not r.get("R3"):
        return waiting("figure", "fig:rank", text, sim, "results/retrieval.json (R3)")
    # where the correct concept ends up, as % of all test mentions on the strong lists; ranks by expected value of ties.
    # "not in the first 100" includes concepts that the type excludes (never in the list).
    segs = (("first", "ranked first", "fill=hxsearch, draw=white", "white", False),        # one hue, lighter with depth:
            ("2_10", "ranked 2 to 10", "fill=hxsearch!60, draw=white", "black", False),     # the same list as the thick
            ("11_100", "ranked 11 to 100", "fill=hxsearch!32, draw=white", "black", False),  # line of Fig. 3
            ("beyond", "not in the first 100", "fill=hxsearch!13, draw=hxsearch!45", "black", False),
            ("index", "not in the index", "fill=white, draw=hxsearch!45", "black", False))
    st = inp.get("steps.test") or {}
    got = {}
    for d, _ in CORPORA:
        e = next((e for e in r["R3"] if e.get("dataset") == d and e.get("split") == "test" and e.get("lists") == "strong"), None)
        a1 = dig(st, d, "strong")
        if e and a1:
            m, a1 = e["missed_pct_of_mentions"], a1[0]
            v = {"first": a1, "2_10": e["acc10"] - a1, "11_100": m["ranked_11_100"],
                 "beyond": m["not_in_first_100"] + m["removed_by_type"] + m.get("partial_search_missed", 0),
                 "index": m["not_in_index"]}
            assert abs(sum(v.values()) - 100) < 0.05, (d, v)
            got[d] = v
    b = [r"\begin{axis}[hx, width=98mm, height=36mm, clip=false,"
         r" xbar stacked, bar width=8pt, xmin=0, xmax=100, xlabel={\% of the test mentions},"
         rf" symbolic y coords={{{','.join(n for _, n in CORPORA)}}}, ytick=data, ymajorgrids=false, xmajorgrids,"
         r" legend style={at={(0.5,-0.62)}, anchor=north, legend columns=3}, enlarge y limits=0.3]"]
    for key, label, shade, _, _ in segs:
        pts = " ".join(f"({got[d][key]:.2f},{name})" for d, name in CORPORA if d in got)
        b.append(rf"\addplot[{shade}] coordinates {{{pts}}};" "\n" rf"\addlegendentry{{{label}}}")
    labels = []  # drawn after the bars, so they stay on top of fills and patterns
    for d, name in CORPORA:
        x = 0.0
        for key, _, _, ink, boxed in segs:
            w = got.get(d, {}).get(key, 0)
            if w >= 4:
                box = ", fill=white, inner sep=0.6pt" if boxed else ""
                labels.append(rf"\node[font=\tiny, text={ink}{box}] at (axis cs:{x + w / 2:.2f},{name}) {{{w:.1f}}};")
            x += w
    b[0] = b[0][:-1] + ", after end axis/.code={" + " ".join(labels) + "}]"
    b.append(r"\end{axis}")
    return figure("\n".join(b) + "\n", text, "fig:rank", sim)


FIG4 = (("otherdoc_links", "other-document links", "hxgraph", "pentagon*", "e1"), ("doclinks", "document links", "hxgraph", "*", "e1"),
        ("names", "most names", "hxbase", "square*", "e1"), ("degree", "degree", "hxbase", "diamond*", "e1"),
        ("names_degree", "names + degree (fitted)", "hxbase", "triangle*", "e3"),
        ("names_degree_links", "names + degree + links (fitted)", "hxgraph", "triangle*", "e3"))


@functools.lru_cache(maxsize=None)
def _mm_rows(split: str) -> list[dict]:
    return core.load("medmentions", split)


@functools.lru_cache(maxsize=None)
def fitted_vs_random(results: str, split: str, key: str) -> dict | None:
    """A fitted tie-breaker against random order, by document, from results/tiebreak_picks.medmentions.<split>.json: the
    pick of every mention (ties the model leaves open are one seeded draw) against the expected value of random order.
    None without the picks file."""
    path = Path(results) / f"tiebreak_picks.medmentions.{split}.json"
    if not path.exists():
        return None
    rows, picks = _mm_rows(split), json.loads(path.read_text())
    mine = {r["id"]: float(core.correct(picks[r["id"]][key], r["gold"])) for r in rows}
    rand = {r["id"]: core.expected_pick(r, lambda c: 0) for r in rows}
    return core.compare_values(rows, mine, rand)


def fig4(inp: Inputs, sim: bool) -> str:
    g = inp.get("graph")
    text = ("{message} MedMentions, strong lists, all mentions: "
            "Acc@1 minus Acc@1 with ties in random order (points, updated ids), dev (open) and test (filled), with 95\\% "
            "document intervals; other ties at random. The two fitted models are scored from their saved picks "
            "(ties they leave open are one seeded draw), so their points can differ from the expected values in the graph table in the "
            "second decimal.")
    if not g or not any(dig(g, s, "e1_medmentions") for s in ("dev", "test")):
        return waiting("figure", "fig:ties", text.format(message="Tie-breakers."), sim,
                       "results/graph.json (e1\\_medmentions, e3\\_medmentions)")
    split = "test" if dig(g, "test", "e1_medmentions") else "dev"
    acc = lambda k: dig(g, split, "e1_medmentions", "methods", k, "acc_updated") or dig(g, split, "e3_medmentions", "models", k, "acc_updated")
    priors = max((acc(k) for k in ("names", "degree", "names_degree") if acc(k) is not None), default=None)
    links = acc("doclinks")
    text = text.format(message="Simple concept priors break ties better than document links." if priors is not None and
                       links is not None and priors > links else "Document links break ties at least as well as simple concept priors.")
    labels = [lab for _, lab, *_ in FIG4]
    body = [r"\begin{axis}[hx, scale only axis, width=72mm, height=50mm, xlabel={Acc@1 $-$ random order (points)}, ymin=0.5, ymax=" + str(len(FIG4) + 0.5) +
            r", ytick={" + ",".join(str(i + 1) for i in range(len(FIG4))) + r"}, yticklabels={" + ",".join(labels) +
            r"}, ymajorgrids=false, xmajorgrids]"]
    body.append(r"\draw[black!60] (axis cs:0,0.5) -- (axis cs:0," + f"{len(FIG4) + 0.5});")
    for split, dy, fill in (("dev", 0.15, "white"), ("test", -0.15, None)):
        if split not in g:
            continue
        base = dig(g, split, "e1_medmentions", "methods", "random", "acc_updated")
        for i, (key, label, color, mark, src) in enumerate(FIG4, 1):
            if src == "e1":
                s = dig(g, split, "e1_medmentions", "stats", f"{key}_vs_random")
                acc = dig(g, split, "e1_medmentions", "methods", key, "acc_updated")
            else:
                s = dig(g, split, "e3_medmentions", "stats", f"{key}_vs_random") or \
                    (None if sim else fitted_vs_random(str(inp.results), split, key))
                acc = dig(g, split, "e3_medmentions", "models", key, "acc_updated")
            if acc is None or base is None:
                continue
            d = s["difference"] if s else acc - base
            err = rf" += ({s['ci95'][1] - d:.3f},0) -= ({d - s['ci95'][0]:.3f},0)" if s else ""
            m = (mark.replace("*", "") or "o") if fill else mark
            body.append(rf"\addplot[only marks, color={color}, mark={m}, mark size=2pt, hxxerr{', mark options={fill=white}' if fill else ''}]"
                        rf" coordinates {{({d:.3f},{i + dy}){err}}};")
    body.append(r"\end{axis}")
    return figure("\n".join(body) + "\n", text, "fig:ties", sim)


def fig5(inp: Inputs, sim: bool) -> str:
    dev, test = inp.get("scenarios.dev"), inp.get("scenarios.test")
    text = ("{message} Acc@1 of one call to the model (NIL kept) minus "
            "Acc@1 with ties in random order, by the gap between the first two scores (points, updated ids), dev (open) "
            "and test (filled), with 95\\% document intervals; under each label the mentions in the group on test, then dev. "
            "Against degree: see the results file.")
    if not test and not dev:
        return waiting("figure", "fig:gap", text.format(message="Gain of the LLM by gap."), sim,
                       "results/scenarios.dev.json / scenarios.test.json")
    gains = dig(test or dev, "corpora", "medmentions", "gain_by_gap") or {}
    close = [gains[b]["llm_minus_random"] for b in ("tie", "gap<=0.02") if dig(gains, b, "n")]
    far = dig(gains, "gap>0.10", "llm_minus_random")
    close = sum(close) / len(close) if close else None
    text = text.format(message="Gain of the LLM by gap." if close is None or far is None else
                       "The LLM helps when the first two scores are close and hurts when they are far apart."
                       if close > 0 > far else "The LLM helps more when the first two scores are close." if close > far
                       else "The gain of the LLM does not shrink as the gap between the first two scores grows.")
    body = [r"\begin{groupplot}[group style={group size=1 by 3, vertical sep=20mm}, hx, height=40mm,"
            r" ylabel={LLM $-$ random (points)}, xmin=-0.5, xmax=5.5, xtick={0,...,5},"
            r" xticklabel style={align=center}, extra y ticks={0}, extra y tick style={grid style={black!60}}]"]
    from eval.revision.scenarios import BINS
    used = [b for b in BINS if any(dig(x, "corpora", d, "gain_by_gap", b, "n") for x in (dev, test) for d, _ in CORPORA)]
    body[0] = body[0].replace("xmax=5.5, xtick={0,...,5}", f"xmax={len(used) - 0.5}, xtick={{0,...,{len(used) - 1}}}")
    for d, name in (("medmentions", "MedMentions"), ("bc5cdr-dis", "BC5CDR-disease"), ("bc5cdr-chem", "BC5CDR-chemical")):
        gd = dig(dev, "corpora", d, "gain_by_gap") or {}
        gt = dig(test, "corpora", d, "gain_by_gap") or {}
        ticks = ",".join("{" + BIN_NAME[b] + r"\\" + thousands(dig(gt, b, "n")) + r"\\" + thousands(dig(gd, b, "n")) + "}"
                         for b in used)
        body.append(rf"\nextgroupplot[title={{{name}}}, title style={{font=\footnotesize, yshift=-1ex}}, xticklabels={{{ticks}}}]")
        for gains, dx, opts in ((gd, -0.12, "mark=o, mark options={fill=white}"), (gt, 0.12, "mark=*")):
            pts = []
            for i, b in enumerate(used):
                e = gains.get(b, {})
                if e.get("n"):
                    y, (lo, hi) = e["llm_minus_random"], e["ci95_random"]
                    pts.append(f"({i + dx:.2f},{y:.2f}) += (0,{hi - y:.2f}) -= (0,{y - lo:.2f})")
            if pts:
                body.append(rf"\addplot[only marks, color=hxllm, {opts}, mark size=1.8pt, hxerr] coordinates {{{' '.join(pts)}}};")
    body.append(r"\end{groupplot}")
    return figure("\n".join(body) + "\n", text, "fig:gap", sim)


def frontier(points: list[tuple]) -> list[tuple]:
    """Points no other point beats on both fewer requests and higher accuracy, by requests."""
    best, out = -1.0, []
    for x, y, *rest in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            out.append((x, y, *rest))
            best = y
    return out


def fig6(inp: Inputs, sim: bool) -> str:
    test = inp.get("scenarios.test")
    text = ("{message} Test Acc@1 (\\%, updated ids) "
            "against distinct requests per mention for each call policy, with the tie-breaker and NIL handling of the "
            "common scenario; the line joins the choices that no other beats on both; at zero requests, search with "
            "ties at random (blue) and degree (grey). Bars: 95\\% document intervals.")
    if not test:
        return waiting("figure", "fig:cost", text.format(message="Accuracy against requests."), sim,
                       "results/scenarios.test.json")
    fa = [dig(test, "family_a", d, "non_inferior") for d in ("medmentions", "bc5cdr-dis")]
    text = text.format(message="Selective calls reach the accuracy of calling always with fewer requests." if all(fa)
                       else "Fewer requests cost accuracy on at least one corpus.")
    marks = {"tie": "triangle*", "gap02": "square*", "gap05": "pentagon*", "tie_or_below90": "diamond*", "always": "*"}
    body = [r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=15mm}, hx, width=58mm, height=55mm,"
            r" xlabel={Distinct requests per mention}, ylabel={Acc@1 (\%)}]"]
    for k, (d, name) in enumerate((("medmentions", "MedMentions"), ("bc5cdr-dis", "BC5CDR-disease"))):
        c = dig(test, "corpora", d)
        if not c:
            continue
        legend = (r", legend style={at={(1.1,-0.3)}, anchor=north, legend columns=4, /tikz/every even column/.append"
                  r" style={column sep=2mm}}") if k == 0 else ""
        body.append(rf"\nextgroupplot[title={{{name}}}, title style={{font=\footnotesize}}{legend}]")
        curve = [(m["requests_per_mention"], m["acc"], m["P"], m.get("ci95")) for m in c["policy_curve_common"] if m["P"] != "never"]
        body.append(r"\addplot[color=hxllm, no marks, forget plot] coordinates {" +
                    " ".join(f"({x:.4f},{y:.2f})" for x, y, *_ in frontier(curve)) + "};")
        for x, y, p, ci in sorted(curve, key=lambda q: list(marks).index(q[2])):
            err = f" += (0,{ci[1] - y:.2f}) -= (0,{y - ci[0]:.2f})" if ci else ""
            body.append(rf"\addplot[only marks, color=hxllm, mark={marks[p]}, mark size=2pt, hxerr] coordinates {{({x:.4f},{y:.2f}){err}}};")
            if k == 0:
                body.append(rf"\addlegendentry{{{P_NAME[p]}}}")
        for key, color, mark, label in (("search, ties at random", "hxsearch", "square", "search, ties at random"),
                                        ("degree alone", "hxbase", "diamond", "degree, no call")):
            m = c["rows"].get(key)
            if m:
                ci = m.get("ci95")
                err = f" += (0,{ci[1] - m['acc']:.2f}) -= (0,{m['acc'] - ci[0]:.2f})" if ci else ""
                body.append(rf"\addplot[only marks, color={color}, mark={mark}, mark size=2.2pt, line width=1pt, hxerr]"
                            rf" coordinates {{(0,{m['acc']:.2f}){err}}};")
                if k == 0:
                    body.append(rf"\addlegendentry{{{label}}}")
    body.append(r"\end{groupplot}")
    return figure("\n".join(body) + "\n", text, "fig:cost", sim)


PARTS = {"table1": table1, "table3": table3, "table4": table4, "table5": table5,
         "fig2": fig2, "fig3": fig3, "fig_rank": fig_rank, "fig4": fig4, "fig5": fig5, "fig6": fig6}

CHECK = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage{booktabs,xcolor,pgfplots}
\input{style.tex}
\begin{document}
%s
\end{document}
"""


# -- rehearsal stand-ins for inputs other agents have not written yet (same keys as their code writes) ---------------------

def _rng(name):
    return random.Random(f"rehearsal|{name}")


def sim_retrieval(data: dict) -> dict:
    if data.get("R1_R2") and data.get("R3"):
        return data
    rng, R1, R3 = _rng("retrieval"), [], []
    KS = (1, 2, 3, 5, 10, 20, 50, 100)
    REASONS = ("not_in_index", "removed_by_type", "partial_search_missed", "ranked_11_100", "not_in_first_100")
    for d, _ in CORPORA:
        for split in ("dev", "test"):
            for i, step in enumerate(STEPS):
                a1 = 50 + 8 * i + rng.random()
                R1.append({"dataset": d, "split": split, "setting": step, "ids": "updated", "acc1": a1, "acc10": min(99.0, a1 + 12),
                           "recall": {str(k): min(99.0, a1 + 12 * (k ** 0.35 - 1)) for k in KS}})
            R3.append({"dataset": d, "split": split, "lists": "strong", "ids": "updated",
                       "missed_mentions": {r: rng.randint(50, 900) if r != "partial_search_missed" else 0 for r in REASONS}})
    return {**data, "R1_R2": R1, "R3": R3}


def sim_dictionary(data: dict) -> dict:
    if data.get("E4"):
        return data
    rng, E4 = _rng("dictionary"), []
    for size in (50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 3_274_027):
        for seed in range(3):
            for typed in (False, True):
                E4.append({"size": size, "seed": seed, "added": "random", "inside_type": typed, "ids": "updated",
                           "acc1": 85 - 5 * (size / 1e6) ** 0.5 + 4 * typed + rng.random()})
    return {**data, "E4": E4}


def sim_graph(data: dict) -> dict:
    rng = _rng("graph")
    stat = lambda diff: {"difference": diff, "ci95": [diff - 0.4, diff + 0.4], "p": 0.01, "fixed": rng.randint(50, 300),
                         "broken": rng.randint(50, 300), "wrong_to_other_wrong": rng.randint(0, 40)}
    for split in ("dev", "test"):
        if split in data:
            continue
        meth = {k: {"acc_updated": 65 + v} for k, v in (("random", 0), ("names", 1.2), ("degree", 2.4), ("doclinks", 0.9),
                                                        ("otherdoc_links", 0.2))}
        data[split] = {"e1_medmentions": {"methods": meth, "stats": {f"{k}_vs_random": stat(v["acc_updated"] - 65)
                                                                    for k, v in meth.items() if k != "random"}
                                          | {"doclinks_vs_otherdoc_links": stat(0.7)}},
                       "e3_medmentions": {"models": {"names_degree": {"acc_updated": 67.8}, "names_degree_links": {"acc_updated": 67.9}},
                                          "stats": {"links_vs_names_degree": stat(0.1), "links_vs_randomgraph": stat(0.05)}},
                       "near_ties": {d: {"vs_first": stat(0.3)} for d, _ in CORPORA}}
        if split == "test":
            data[split]["family_B"] = {"holm": {"medmentions_ties_names_degree_links_vs_names_degree": 0.4,
                                                "medmentions_ties_doclinks_vs_random": 0.01, "bc5cdr-dis_near_tie_rule_vs_first": 0.2}}
    return data


SIMULATORS = {"retrieval": sim_retrieval, "dictionary_size": sim_dictionary, "graph": sim_graph}


def write(out: Path, inp: Inputs, sim: bool) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "style.tex").write_text(STYLE)
    for name, fn in PARTS.items():
        (out / f"{name}.tex").write_text(fn(inp, sim))
    (out / "check.tex").write_text(CHECK % "\n\\clearpage\n".join(rf"\input{{{n}.tex}}" for n in PARTS))
    return list(PARTS)


def compile_check(out: Path, name: str = "check") -> Path:
    """tectonic in a scratch folder on ``<name>.tex``, then the PDF and one PNG per page back into ``out``."""
    tmp = Path(tempfile.mkdtemp(prefix="tex-"))
    try:
        for p in out.glob("*.tex"):
            shutil.copy(p, tmp / p.name)
        done = subprocess.run(["tectonic", "-X", "compile", f"{name}.tex"], cwd=tmp, capture_output=True, text=True)
        if done.returncode:
            raise SystemExit("tectonic failed:\n" + "\n".join(l for l in done.stderr.splitlines() if "error" in l.lower()
                                                               or l.startswith("!"))[-3000:])
        shutil.copy(tmp / f"{name}.pdf", out / f"{name}.pdf")
        for old in out.glob(f"{name}-*.png"):
            old.unlink()
        subprocess.run(["pdftoppm", "-png", "-r", "110", str(out / f"{name}.pdf"), str(out / name)], check=True)
    finally:
        shutil.rmtree(tmp)
    return out / f"{name}.pdf"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--results", type=Path, default=core.OUT / "results")
    a = ap.parse_args(argv)
    if a.rehearsal:
        out = TEX / "rehearsal"
        inp = Inputs(a.results, scenario_dir=out / "inputs", simulate_missing=True)
    else:
        out, inp = TEX, Inputs(a.results)
    print("wrote", ", ".join(write(out, inp, a.rehearsal)), "to", out)
    if a.compile:
        print("compiled", compile_check(out))


if __name__ == "__main__":
    main()
