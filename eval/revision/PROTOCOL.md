# Protocol for the journal revision experiments

Frozen 2026-12-16, before the new test lists were built. Changes after this point go in the log at the end, with the reason.

## What had already been seen
Test results on the *old* lists (partial search, newest-first ties) were seen before this protocol, including a replay of
call policies. The thresholds in the grid below were suggested by them. No result on the new test lists had been seen.

## Fixed rules
1. **Lists ("strong lists").** Query = the abbreviation's long form if the document defines one, else the mention text. Full
   search among names of the mention's given type. Up to 300 names, one entry per concept (its best name).
2. **Ties.** Scores within 1e-6 of the first score of a group are tied. Tied concepts get a seeded random order (sha256 of
   seed, document, query, type, concept id; seed 20261216). The shuffle happens **before** the cut to ten candidates.
   Accuracy of any method without a model is the **expected value** over all tie orders, not one draw.
3. **Identifiers.** Old MeSH ids are updated with `mesh_old_to_new_final.json` (NLM concept number, then NLM label), retired UMLS
   ids with single `SY` merges in MRCUI. Main results use updated ids; the old scoring is reported beside them, never mixed.
4. **Counting.** Every mention of the split counts. Empty list = wrong. Model answer missing after retries = wrong, and reported.
5. **Unit of analysis.** The document. Paired sign-flip test over documents; 95% interval from resampling documents
   (10,000 draws, seed 20261216). Holm within each family.
6. **Train** fits weights, **dev** chooses, **test** is scored once per method.
7. Gold files never leave the Mac.

## Scenarios (see the grid in REVISION-PLAN.md, section 11)
- **Tie-breaker T:** random; most names; most distinct graph neighbours (degree); document links then random;
  names + degree weights fitted on train; those weights + document links; near-tie graph rule (Alg. 1) with degree on ties.
- **Call policy P:** never; always; exact tie; gap <= 0.02; gap <= 0.05; tied or top score < 0.90.
  The gap is first minus second score after merging names into concepts. An exact tie has gap 0. One candidate = no call.
- **NIL handling N:** keep the model's NIL; or use T's pick when the model says NIL ("forced answer": every scored mention has
  a concept, so this is a benchmark setting).
- **Model:** Qwen3.8-27B, one call, prompt V1, temperature 0. MedGemma 2 26B repeats the test run.
- "Oldest concept" is a diagnostic only. It exploits the age of the annotation and can never be selected.

## Selection on dev
For each corpus: take all T x P x N, find the best dev Acc@1, keep those within 0.10 points of it, and choose the one with the fewest
distinct requests (then the simpler T in the order above). This is the corpus's **best scenario**.
The **common scenario** is chosen the same way on the mean dev Acc@1 of the three corpora.

## Tests on test
- **Family A (primary, 3 tests):** common scenario against "always call" with the same T and N, one test per corpus. Also report
  non-inferiority with a margin of 0.5 points (lower end of the 95% interval above -0.5).
- **Family B (graph, 3 tests):** MedMentions ties, fitted names + degree + document links against names + degree; MedMentions
  ties, document links against random; BC5CDR-disease, near-tie graph rule against the first candidate.
- Everything else is descriptive: intervals, no claims of significance.

## Log of changes
- 2026-12-16 16:10, clarifications after the independent review (no rule changed, no model answer for the new lists existed yet):
  - Lists also stop at 100 concepts. This touches only recall at 100.
  - "Every mention" means every mention with a gold concept. BC5CDR mentions annotated -1 were never in the lists (dev 43 chemical, 16 disease; test 30 and 61).
  - The long form replaces every short form defined in the document inside the mention text, not only mentions that are one abbreviation.
  - Extra sensitivity result: ten of the 75 MeSH updates lead to a descriptor in which the old concept is not the preferred one, three of them broader
    (Botox, mycophenolate mofetil, primary open-angle glaucoma). Main scoring keeps them, because the descriptor is the current identifier. Results without the ten, and without the three, are reported once.
  - Report the accuracy of the one seeded tie order that models see next to the expected value.
- 2026-12-16 16:25, details fixed before any answer of run A was scored:
  - Selection, if still tied after "fewest requests, then simpler T": higher dev Acc@1, then P in the order above, then keeping NIL.
  - Common scenario: accuracy is the plain mean of the three corpora; requests are summed over them, so MedMentions weighs most in the cost.
  - Ties that a tie-breaker other than random leaves open use the seeded order (one draw). Effect on MedMentions dev: -0.03 (names), +0.01 (degree).
  - A never-answered mention counts as one request. A NIL against a wrong first candidate counts as "wrong to another wrong".
- 2026-12-18 00:32, choice made on dev (run A, no rule changed, runs B and C not yet copied to the Mac or scored):
  - MedMentions: random ties, call when tied or top score < 0.90, forced answer (dev 72.17, 10,158 requests).
  - BC5CDR disease: near-tie graph rule, call when gap <= 0.05, forced answer (dev 83.68, 468 requests).
  - BC5CDR chemical: random ties, call when tied or top score < 0.90, NIL kept (dev 96.74, 115 requests).
  - Common scenario: random ties, call when tied or top score < 0.90, forced answer (mean dev 84.19, 10,901 requests).
  - File `results/scenarios.selected.json`, checksum 7b44c85c378bec73b51467a47d3778c4466556c12f9bb27ba05d28b53e8c2ea6; recomputed with separate code (`scripts/check_selection.py`).
