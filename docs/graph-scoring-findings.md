# Graph scoring: what actually helps (2026-11-09)

Offline study of the graph step, run on the type-scoped / abbreviation-expanded
candidate pools (`eval/run_hint_analysis.py`) with UMLS 2025AA MRREL as the graph.
2025AA has no SIB rows. An audit of all graph paths followed:
docs/graph-audit-2026-11-09.md. Everything is training-free: a mention gives text, span and type only.

Reproduce (needs the cached pools in `eval/out/typescope/`, no servers):

```bash
export UMLS_META=".../2025AA/META" SEMGROUPS=".../SemGroups.txt"
python eval/run_graph_scoring.py score --dataset medmentions --split dev   # grid + isolation
python eval/run_graph_scoring.py cross --split dev                         # BC5CDR chem <-> disease
```

## 1. An earlier negative result was a bug

`relation_fn(kind="any")` in `run_hint_analysis.py` returned True for **unrelated** pairs
(an empty relation set passed `kinds == "any" or ...`). So every "graph any",
"deg-norm" and "gold-anchor ceiling" number from that script was wrong. The RO/hier
rules were correct. Fixed, with a regression test. Corrected numbers on dev, base pool:

| | before fix | after fix |
|---|---|---|
| MedMentions, graph any near-tie 0.02 | 56.37 (−246) | **58.96 (+814, p≈1e-75)** |
| Disease, same rule | 73.51 (−14) | 74.17 (+14, p=0.08) |
| Gold anchors prefer gold over the top-1 (share of fixable mentions, MedMentions) | 1.7% | 26.7% |

"Raw link counts hurt everywhere, even with gold anchors" is **not true**. They hurt
only when nothing limits which candidates the graph may move (no gate).

## 2. Headline: the rule now in `optimize_selection`

**Rule:**
- An exact dense tie at the top is always re-ranked by the graph.
- Otherwise the graph acts only when the top-1 score is below 0.90, and only among
  candidates within 0.02 of it.
- Graph support = number of distinct anchor concepts linked. Anchors are the other
  mentions' top-1s; mentions with the same text are excluded.
- A candidate needs strictly more support than the top-1 to win.

Baseline below is the abbreviation-expanded pool. Fixed / broken counts are against
that baseline; p-values are exact McNemar.

| Full index | dev | test |
|---|---|---|
| MedMentions | 60.54 → **62.52** (+1351 / −541) | 59.79 → **61.86** (+1254 / −420) |
| BC5CDR disease | 77.46 → **78.03** (+32 / −8, p=2e-4) | 78.75 → 78.98 (+20 / −10, p=0.10) |
| BC5CDR chemical | 91.04 → 90.99 (+0 / −3) | 88.44 → 88.50 (+3 / −0) |

Running the real `Neo4jGraphClient.optimize_selection`, with MRREL standing in for
Neo4j, gives on dev: MedMentions 62.88, disease 77.91, chemical 90.99. The tool code
does what was measured.

**Overlap with the names tie-break.** On MedMentions, the existing "abbrev + ties: more
KB names" rule (63.86 dev / 63.17 test) solves mostly the same problem:
- Graph alone is weaker than names alone.
- Graph on top of names adds only +0.21 on dev (p=0.004) and +0.10 on test (p=0.12).
- BC5CDR has no exact ties, so the names rule does nothing there and the graph gain stands.

The names tie-break is not in the tool yet; it needs KB name counts per candidate.

## 3. What each suggestion turned out to be worth

| Suggestion | Result | Adopted? |
|---|---|---|
| Tighter gate (switch margin) | **Decisive.** δ=0.10, the old default, loses on every dataset and split (MedMentions −906, disease −241, chemical −163 net). δ=0.02 or less is safe. | yes: default 0.02 |
| Confidence pin must not block exact ties | **Decisive on MedMentions.** All 2,345 graph changes at δ=0 are exact ties; 2,132 have a top score ≥ 0.90. The old pin took +849 down to −10. | yes |
| Trusted anchors only | Slightly worse than all predicted anchors (MedMentions dev +742 vs +817) | no |
| Human-accepted anchors (gold of earlier mentions) | Worse than predicted anchors (+501 vs +817). Even full gold anchors (+660) don't beat them. | no special treatment |
| Same-text mentions not anchoring each other | Part of every positive configuration above | yes |
| Hub weighting (Adamic-Adar / degree) | Slightly better against plain abbrev on MedMentions dev (+858 vs +817), but worse on top of names on test (−51 vs +15 net at δ=0.01) | no |
| Drop structural relations (AQ/QB) | No effect: those links never occur between candidates | no |
| Drop hierarchy (PAR/CHD/RB/RN) or RO-only | Loses about a third of the gain (MedMentions +817 → +560 / +538) | no |
| Cross-track anchors (chemical ↔ disease) | 47% of documents have ≥1 linked gold chem–dis pair, mostly may_treat, contraindicated_with, may_prevent. But only 8% of gold pairs are linked. Re-ranking is inconsistent (disease dev −7 to −20, test +12 to +41, depending on δ). | no |
| Isolated top-1 as an error flag | Isolated picks are much less accurate (MedMentions 57 vs 77, disease 70 vs 87 Acc@1), but the dense score explains most of that. Penalising isolated picks lifts error-ranking AUROC only a little: MedMentions 0.741 → 0.752 (test 0.766 → 0.773); disease 0.835 → 0.848 (0.857 with cross-track anchors; test 0.837 → 0.840 / 0.852). | UI hint only (already shown) |

## 4. Not verified

- **Live Neo4j graphs.** Neo4j wasn't running. Graphs built the tool's way were tested
  offline instead (see docs/graph-audit-2026-11-09.md):
  - UMLS 2025AA has no SIB rows, so "SIB dropped" above was a no-op.
  - On the tool-style UMLS graph, MedMentions keeps about 80% of the gain (dev 60.54 → 62.36).
  - On the tool-style MeSH graph, the disease gain disappears unless sibling/qualifier
    edges are excluded: `rel_exclude: [sibling, allowed_qualifier, can_be_qualified_by]`.
- **Existing sessions.** Saved session configs keep `graph_switch_margin: 0.10`. Only
  new sessions get 0.02; the paper's Table 3 sessions are unchanged. To apply the new
  margin to a session, edit its config.
- **The old optimiser on the same data.** The table in §2 compares against retrieval.
  The old optimiser is approximated by the δ=0.10 / pin-blocked rows, not rerun as is.

## Files

- `eval/run_graph_scoring.py`: grid (relations × weighting × anchors × δ), isolation
  analysis, cross-track analysis; results in `eval/out/typescope/*.graphscore.json`.
- `eval/run_hint_analysis.py`: `prepare()` factored out (outputs byte-identical); `relation_fn` bug fixed.
- `eltool/graph_client.py`: `optimize_selection` now implements the rule in §2; `labels=` parameter added.
- `api/main.py`, `eltool/config.py`: pass mention labels; default `graph_switch_margin` 0.10 → 0.02.
- Tests: `tests/test_graph_scoring.py`, `tests/test_graph_optimize.py`, a regression test in `tests/test_hint_analysis.py`.

## 5. Follow-up studies (December 2026)

Exploratory work after §1–4. **Nothing here is in the tool or the paper yet.** Unless a table
says "test", numbers are development-split Acc@1 on the same abbreviation-expanded top-10 pools
as §2. Development data has now been reused several times, so freeze any method before its one
test run.

### 5.1 Which items go in the paper (to decide)

| Item | Evidence so far | Paper? |
|---|---|---|
| Name tie-break as a comparison row (§2, §5.4) | dev and test | to decide |
| Document memory in the graph step (§5.4) | dev only, throwaway code | to decide |
| Supervised re-ranker as a separate comparison (§5.2) | dev only | to decide |
| Candidate-list ceiling against published results (§5.5) | our test top-10; published figures unverified | to decide |
| State that LLM experiments saw only broad, undirected relations (§5.3) | code | to decide |
| State that type scoping assumes the correct semantic type (§5.6) | setup | to decide |

### 5.2 Supervised re-ranker instead of the rule

Gradient-boosted trees (`HistGradientBoostingClassifier`) score each of the 10 candidates.
Settings chosen by document-grouped cross-validation on train; dev scored once per arm. Train and
dev share no documents. **It needs labelled data, so it is not training-free.** It does not read
the sentence context.

| Dev Acc@1 | MedMentions | Disease | Chemical |
|---|---|---|---|
| Search | 60.54 | 77.46 | 91.04 |
| Graph rule | 62.52 | 78.03 | 90.99 |
| A: text and score features, no graph | 69.90 | 84.06 | 91.82 |
| B: A + graph features | 69.88 | 84.63 | 91.74 |
| C1: B, anchors from another document | 70.01 | 84.79 | 91.76 |
| C2: B, relation names shuffled | 69.88 | 84.60 | 91.76 |
| B+: B + mention-text memory and name similarity | 70.65 | 84.91 | 91.84 |
| R: A, overridden where the rule changes the pick | 68.92 | 83.99 | 91.63 |
| Acc@10 (ceiling) | 77.83 | 89.71 | 92.21 |

| Difference, points [95% document bootstrap] | MedMentions | Disease | Chemical |
|---|---|---|---|
| A − rule | +7.38 [6.79, 7.96] | +6.03 [4.56, 7.57] | +0.83 [0.37, 1.37] |
| B+ − rule | +8.13 [7.51, 8.75] | +6.88 [5.49, 8.32] | +0.85 [0.40, 1.39] |
| B − A (graph features) | −0.02 [−0.25, 0.22] | +0.57 [−0.19, 1.42] | −0.08 [−0.18, 0.00] |
| B − C1 (right vs wrong document) | −0.13 [−0.32, 0.06] | −0.17 [−0.91, 0.61] | −0.02 [−0.06, 0.00] |

- **Graph features add nothing reliable.** The pre-set threshold for going further with a trained
  graph model (B − A of at least +1.0 on MedMentions and disease) was **not met**.
- Most of the gain is on concepts seen in training. On unseen concepts: MedMentions search 58.51,
  A 60.19, B+ 60.32; disease search 82.27, A 79.00, B+ 79.78 (worse than search).
- Only one-step relations were measured; multi-step paths and a graph neural network were not tried.

### 5.3 Relation names and "meaningful" relations

- The analysis cache (`run_hint_analysis.load_kb`) keeps only MRREL's REL code, not RELA, and
  merges the two directions. The LLM debate experiments reused it, so the model saw broad,
  undirected relations only. The tool's graph builder keeps RELA and direction.
- The tool's rule ignores relation type unless `rel_include` / `rel_exclude` is set.
- A first-pass hand-picked filter for "meaningful" relation names did **not** clean the signal on
  full dev. "Helps" = a wrong top-1 whose gold candidate has more links; "misleads" = a right top-1
  out-linked by another candidate.

| helps / misleads | all links | meaningful only |
|---|---|---|
| MedMentions | 2,998 / 7,935 | 1,653 / 5,253 |
| BC5CDR chemical | 36 / 468 | 29 / 243 |
| BC5CDR disease | 161 / 1,138 | 170 / 1,295 |
| Chemical + disease together | 277 / 1,979 | 272 / 1,955 |

The filter itself has not been reviewed by a domain expert.

### 5.4 Document memory (idea from LongBEL)

Training-free: reuse what the system already answered elsewhere in the same document. Because
search ignores context, identically written mentions already get identical answers (78% of repeated
MedMentions concepts, 95% for chemicals), so memory can only help differently written ones.

An upper bound that uses gold to know which mentions co-refer: MedMentions could gain 3.05 points
by reordering the top 10 and 4.69 more by adding candidates missing from it (disease 2.65 + 1.30,
chemical 0.74 + 2.83). Real methods get less.

**First version** (same-concept support, plus borrowing from a longer mention), stacked on the
graph rule without the name tie-break: MedMentions 63.23, disease 77.98, chemical 91.04.

**Second version.** Variants were listed before running and chosen on train; two designs were then
scored once each on dev.

| Dev Acc@1 | MedMentions | Disease | Chemical |
|---|---|---|---|
| Graph rule | 62.52 | 78.03 | 90.99 |
| Name tie-break alone | 63.86 | 77.46 | 91.04 |
| Name tie-break + graph | 64.07 | 78.03 | 90.99 |
| + memory, cautious | 64.77 | 77.91 | 91.08 |
| + memory, pooled candidates | **65.43** | 77.72 | 91.18 |

- *Cautious:* same-concept support after the graph step, then a weak mention (top score below 0.90)
  borrows from a confident longer mention with the same last word, or from a higher-scoring mention
  with the same words up to plurals.
- *Pooled:* same-concept support, then a weak mention merges the candidate lists of mentions whose
  words contain or are contained in its own (same type) and takes the highest summed score.

| Against name tie-break + graph, points [95% document bootstrap] | cautious | pooled |
|---|---|---|
| MedMentions | +0.70 [0.47, 0.93] | +1.36 [1.04, 1.69] |
| Disease | −0.12 [−0.40, 0.15] | −0.31 [−1.07, 0.44] |
| Chemical | +0.09 [−0.24, 0.43] | +0.19 [−0.17, 0.56] |

- Only MedMentions gains reliably. Pooling lowered disease on both train and dev.
- Suggested setting if one is needed for all datasets: **cautious**.
- Document-level (collective) linking is established work; cite it rather than claim it as new.

### 5.5 Published results and our candidate-list ceiling

Top-1 accuracy with gold mention spans. Read from the papers' extracted text in a quick search,
not a literature review; **check the tables before citing.** Protocols differ (knowledge-base
version, candidate filtering, scoring of ambiguous matches), so these are **not like-for-like**:
SapBERT alone ranges from 50.3 to 65.6 across three papers.

| Published | MedMentions ST21pv | BC5CDR |
|---|---|---|
| LongBEL, 2026 preprint (four-run ensemble / single 8B) | 80.6 / 79.3 | – |
| ArboEL, as re-run by LongBEL / by Kartchner et al. | 76.9 / 74.7 | 92.1 combined (Kartchner) |
| ANGEL | 73.4 | 94.7 combined |
| BELHD benchmark, best per type | – | disease 89.2; chemical 95.1 (KRISSBERT's own figure), 94.6 best re-run |

| Ours, **test** | MedMentions | Disease | Chemical |
|---|---|---|---|
| Search | 59.79 | 78.75 | 88.44 |
| Graph rule | 61.86 | 78.98 | 88.50 |
| Acc@10 (ceiling) | 76.64 | 91.18 | 90.25 |

On MedMentions and chemicals, even a perfect re-ranker on our top 10 would fall short of the best
published figure. These come from trained systems.

Sources: [LongBEL](https://arxiv.org/pdf/2605.13451),
[ArboEL](https://aclanthology.org/2022.naacl-main.343.pdf),
[Kartchner et al.](https://aclanthology.org/2023.emnlp-main.893.pdf),
[ANGEL](https://arxiv.org/pdf/2408.16493), [BELHD](https://arxiv.org/pdf/2401.05125).

### 5.6 What else could be borrowed (untested)

- **LongBEL as a search model:** not possible as an embedding swap. It generates the concept name
  with constrained decoding. It could be a second candidate source or re-ranker, but it is trained
  on MedMentions and needs a GPU and a model download. In its own MedMentions comparison, SapBERT
  (65.6) already beats CODER (62.9) and BERGAMOT (60.9) as context-free encoders.
- **LongBEL's gains** (8B model, MedMentions): 75.0 → 79.3 overall; full-document context alone
  78.6, memory alone 79.0; the gain is on recurring concepts.
- **Rewrite weak mentions before search** (could raise the ceiling). A
  [2026 study](https://academic.oup.com/bioinformatics/article/42/2/btag011/8426181) reports
  SapBERT 81.4 → 92.9 on BC5CDR chemicals and 71.0 → 74.0 on disease, on differently filtered test
  sets with lower baselines than ours. Taken from a page summary; verify.
- **Give the LLM the earlier decisions** in the document, as a new arm.
- **Call the LLM only on weak or repeated mentions**, to cut cost (LongBEL's own future work).
- **Merge rankings** from search, rule and LLM (reciprocal rank fusion).
- **Type labels:** LongBEL and our type scoping both assume the correct type is known. LongBEL
  reports 4.0–4.8 points from this on MedMentions.

### 5.7 Files

All under `eval/out/trained-graph/` (git-ignored, UMLS-derived, local only):

- `rerank.py`, `breakdown.py`, `*.rerank.json`, `*.rerank.log`: §5.2.
- `meaningful/`: §5.3.
- `memory-spike/`: `memory_dev.py` and `stack_dev.py` (first version), `memory2.py` and
  `compose.py` (second version). §5.4. Throwaway code without tests.
