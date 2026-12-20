# What a study session stores for each mention

A session with a `study_condition` (and without `review_mode`) writes these columns beside the annotation, in
`annotated.csv` or, on a server with accounts, `annotations/<user id>.csv`. The server's
decision log also keeps every save with its time, its author (a person or Auto-match) and the
old and new value. `eval/analyze_study.py` reads both kinds of file.

**The first human decision.** Written once, at the first save a person makes; later saves do not
change it.

| Column | Meaning |
|---|---|
| `_method` | How it was decided, see below |
| `_first_id`, `_first_saved_at` | The concept chosen, and when (UTC) |
| `_trigger` | What saved it: `next`, `prev`, `countdown`, `document_view` (old screen); `next`, `countdown`, `document_check` (new screen, 2.0.0) |
| `_top1_id`, `_selected_rank` | The search's first candidate, and the rank of the chosen one |
| `_candidates` | The list on screen, in order: `[[id, score], ...]`; `[]` when the search found nothing, empty when not known; cut from the end at 4,096 characters |
| `_elapsed_ms` | Time on the mention, including the next three |
| `_search_ms`, `_search_failed` | Wait for the list; 1 if the search gave an error |
| `_docview_ms` | Document view open (old screen only; the new screen shows the document beside the mention) |
| `_away_ms` | Page hidden or not in focus (an outside look-up counts here) |
| `_condition`, `_debug_gold_shown` | Condition; 1 if the gold answer was visible |
| `_llm_id`, `_llm_confidence` | What the LLM suggested (condition C4 only) |
| `_panels`, `_hint`, `_confidence` | Panels opened, main reason, confidence (`collect_feedback`) |

**What happened around it.**

| Column | Meaning |
|---|---|
| `_auto_match_id` | The concept Auto-match had stored before any human decision |
| `_last_method` | Label of the latest change by a person, or `same_word` when a same-word fill copied the head's pick (see `_filled_from` in `docs/annotation-flow-v2-columns.md`); empty on a row only Auto-match or Auto-annotate has set (`_method` says so), and Auto-match after a person's decision sets `auto_match` |
| `_revisions` | Number of later saves by the annotator |

**Labels in `_method`.** `auto_accept`: the countdown ran out. `user_accept`: Next (Save & next on the new
screen) was pressed on the suggestion (the search's, the prepared one, the LLM's or a script's), nothing changed. `graph_accept`: kept the concept that Auto-match had put in place of
the search's first. `user_confirm`: chose the search's first candidate themselves (on the new screen: the pick that was
pre-selected).
`user_override`: chose another concept. `manual_entry`: typed an ID. `nil`: no concept fits.
`auto_match` and `auto_annotate`: only a program has set this mention; no person has decided it. A
same-word fill leaves `_method` empty until a person saves the row; that save is its first decision.

Not recorded by the tool: the annotator's background, training, consent and workload.
