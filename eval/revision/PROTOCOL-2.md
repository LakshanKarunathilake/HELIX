# Protocol, round 2: methods trained on the annotated training split

Written 2026-12-18, before any ranker was trained on the DGX and before any new method was scored on test. Round 1 (`PROTOCOL.md`) is finished
and its results do not change. Reason for round 2: the trained re-ranker had never been run on the strong lists or combined with the language model.

## Already seen
- Development results of the tree re-ranker on the strong lists, alone and with the saved answers of run A (`explore/`, 18 Dec). They suggested the margin rule below.
- Test results of round 1 (search, tie-breakers, call policies). No test result of any trained method on the strong lists.

## Fixed rules (as round 1 unless stated)
1. Strong lists, updated identifiers, seeded tie order, every mention counts, document as unit.
2. Train fits, dev chooses, test is scored once.
3. **Changed rule 7:** answers of the **training** split may be copied to the DGX, because a ranker cannot be trained without them. Dev and test answers stay on the Mac.
4. One method for all three corpora: one set of settings, no per-corpus choice in the main result.

## Methods
- **Tree re-ranker (T):** gradient-boosted trees over the first 30 candidates; features of score, ties, names, degree, document links, training frequency and wording
  (`scripts/rerank_strong.py`). Settings by cross-validation on train.
- **Sentence ranker (S):** a cross-encoder that reads the mention in its sentence and one candidate (name, closest name, types, other names, definition). Trained jointly on the three
  training splits, softmax over the reference concept and sampled wrong candidates of the first 30. It never sees the retrieval score or rank. Base models: BiomedBERT-base and
  BioLinkBERT-base; the better one on dev is used.
- **Blend (T+S):** log-probabilities added with one weight a in {0, 0.1, ..., 1} for all corpora.
- **Language model:** Qwen, prompt V1, called when the first two probabilities of the ranker differ by less than t in {0, 0.1, 0.2, 0.3}. It sees (i) the first ten of retrieval (saved answers)
  or (ii) the first ten of the ranker (new run). NIL is replaced by the ranker's first choice, or kept.

## Choice on dev
Mean Acc@1 of the three corpora over all combinations; keep those within 0.10 points of the best; take the one with the fewest requests, then the simpler one
(T, S, T+S; lists of retrieval before lists of the ranker; NIL replaced before kept).

## Test, once
- **Family C (3 tests, Holm):** the chosen method against the best scenario of round 1 on each corpus, sign-flip over documents, 95% interval.
- Descriptive: each part alone, requests, concepts and wordings seen or not seen in training, number of training documents needed (dev).
- Reported as trained methods, in a table apart from the methods without training.

## Log
- 2026-12-18 01:52, before any score of a sentence ranker existed:
  - "Probabilities of the ranker": for T the classifier's own probability of each candidate; for S and T+S a softmax over the candidates of the mention.
  - Because a softmax gives other margins than T, t is taken from {0, 0.1, 0.2, 0.3, 0.4, 0.5} for every ranker.
  - T is fitted once; dev and test predictions come from the same fit (MedMentions dev 75.10; the exploratory fit gave 75.03).
  - Lists of the ranker (ii) are run only for the ranker chosen with the saved answers (i), for mentions with a margin below 0.5, if that run is expected to take less than four hours per split.
- 2026-12-18 02:04, before any sentence-ranker score: bug fixed in the tree re-ranker's input. Candidates that enter the first 30 only through the tie order had no names loaded (about 17 of 3.7 million
  values). T was refitted for all corpora with the names present.
- 2026-12-18 11:36, after both sentence rankers were scored on dev and before any answer on the ranker's lists existed:
  - First choice with the saved answers (`round2/first.json`, sha b2bda3d0): blend T+S, BiomedBERT, a = 0.6, model called below a margin of 0.1, lists of retrieval, NIL replaced
    (dev 77.32 / 91.44 / 96.63, mean 88.46, 1,258 requests; best mean 88.54; 14 settings within 0.10). Without the model the same blend has mean 88.42, which is 0.12 below the best.
  - Lists (ii) are built from this ranker for margins below 0.5: dev 5,160 mentions, test 5,370. Expected time well under four hours per split, so the run is made.
  - The test lists are built and answered now as well, to save a wait; they are built from the ranker alone and hold no answers. The test answers of the model are copied to the
    Mac only after the final choice on dev is locked (`round2/selected.json`), as in round 1.
- 2026-12-18 13:27, FINAL CHOICE ON DEV, before any round-2 method was scored on test:
  - Run on the ranker's lists (dev): 4,815 requests, all answered, none outside the list (two server restarts, nothing lost). Checksums equal on both machines.
  - `round2/selected.json` (checksum fc35c4ad, file sha f53722ad): blend T+S, BiomedBERT, a = 0.6, model called below a margin of 0.1, lists of retrieval, NIL replaced.
    Dev 77.32 / 91.44 / 96.63, mean 88.46, 1,258 requests (best mean 88.54; 24 settings within 0.10). The same choice as the first one.
  - The ranker's lists gave 88.47 at the same margin with 1,549 requests, and at most 88.51 (margin 0.3, 3,295 requests): no gain worth the requests.
  - Recomputed with separate code (`scripts/check_r2.py dev`): all 241 settings equal in accuracy and requests, same choice.
  - The chosen method needs only the saved answers of run B. The run on the ranker's test lists is therefore stopped and its answers are never copied or scored.
