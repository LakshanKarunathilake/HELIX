# Annotation flow v2: new columns, files and settings

This note lists what the annotation flow v2 adds to a session's files and
configuration, and how `eval/analyze_study.py` treats it. It describes what the
code does.

## Same-word fills

With `same_word_fill` on, saving the first mention of a word in a document can
copy the pick to the other mentions of that word in the same document. A copy is
called a fill. A fill is not a decision by the annotator.

A save fills only when all of these hold (`save_row` in `api/main.py`, with
`eltool/same_word.py`):

- `same_word_fill` is not `off` and the session has a `doc_id_col`;
- the session has exactly one KB;
- the request asks for it (`fill_same_word`, sent by the new view; the old view
  never sends it);
- the saved row is a head: the first row, in row order, of its document with that
  word (same text after lower-casing and turning runs of non-alphanumerics into
  one space; rows with an empty document id or word are their own head);
- the saved value is not empty.

Then each repeat of the head (`same_word.repeats`) is written if `fill_targets`
allows it: its KB value is empty, or it was itself filled (`_filled_from` set).
A row a person saved, an Auto-match row and a row saved before this build are
never written.

### Output column `_filled_from`

Defined as `FILLED_FROM_COL` in `eltool/store.py`. It exists in the output layer
only when `same_word_fill` is not `off` and the session has a `doc_id_col`.

| Value | Meaning |
|---|---|
| row index (text) | The row was filled. The number is the 0-based row index of the head, the mention whose pick was copied. |
| empty | The row was not filled, or a person has since decided it. |

When a fill is written, `save_row` in `api/main.py` also writes the KB value, the
`annotator` column and, in a study session, `_condition`. It never writes
`_method`, `_elapsed_ms`, `_selected_rank`, `_top1_id` or `_revisions`.

A person saving a filled row with a changed value, or with a split, clears
`_filled_from` in the same write that stores the value. Saving a filled row with
the same value changes nothing and writes no log entry.

Each fill is written to the decision log with actor `auto_annotate`, action
`batch` and method `same_word`.

## Suggestion columns

Defined as `SUGGESTION_PROVENANCE_COLS` in `eltool/store.py`. They are written in
study and review sessions that have a `suggestions_file`. They are frozen at the
row's first save.

| Column | Content |
|---|---|
| `_suggested_id` | The prepared suggestion's `suggested_id` that was shown. |
| `_suggestion_source` | The suggestion's `source` value. |
| `_ai_status` | The live answer's state when the mention opened, sent by the screen (see below). Any other value is stored as empty. |
| `_ai_pick` | The model's stored pick for the row at the time of the save, if it had answered (`ready`). |

`_ai_status` values:

| Value | Meaning |
|---|---|
| `none` | When the mention opened, the model had not been asked about the row (or a busy server did not take it), and no answer was shown before the save. |
| `pending` | When the mention opened, the question was queued or being asked ("AI is checking…"), and no answer was shown before the save. |
| `ready` | The answer was ready when the mention opened, so it was shown from the start (on the mention screen, its final pick is what was pre-selected). |
| `unavailable` | When the mention opened, the model could not be reached ("The AI could not be reached; the ranker's suggestion stands."), and no answer was shown before the save. |
| `ready_late` | The answer was not ready when the mention opened (`none`, `pending` or `unavailable`) but arrived and was shown on screen, with "Use this" when it differed, before the save. On the mention screen the pre-selection stayed the rankers' pick. |
| empty | No AI note on the row (not a near tie, no prepared file, C1), or a save from the old view. |

The mention screen and the document check send it the same way. Whether the
annotator saw the model's answer before deciding: `_ai_status` is
`ready` or `ready_late`. Do not infer it from `_ai_pick`: that is the stored
answer at the time of the save, and it is filled in also when the answer arrived
after the screen last asked for it (it polls every 3 seconds), so the person
never saw it.

A suggestion is recorded only if it was shown. The columns are empty for
condition C1 and when auto-select is off. A save from the old view (`/v1`, which
shows neither the suggestion nor the AI answer and sends no `preselected_id`)
records no `_suggested_id`, `_suggestion_source` or `_ai_pick`; the new view
always sends `preselected_id` (empty when nothing was pre-selected).

## `ai_answers.csv`

One file per session, in the session folder (`eltool/session.py`
`ai_answers_path`), with one line per row that was asked. It is rewritten whole
through a temporary file and `os.replace`. Fields come from `AiAnswer` in
`eltool/near_tie.py`.

| Column | Content |
|---|---|
| `row_idx` | Row index in the input. |
| `status` | `ready` or `unavailable`. |
| `ai_pick` | A candidate id, or NIL. |
| `ai_hint` | The model's hint. |
| `ai_confidence` | The model's confidence. |
| `ai_rationale` | The model's rationale. |
| `model` | The model that answered. |
| `asked_at` | When the request was made. |
| `ms` | Time the request took, in milliseconds. |
| `attempts` | Number of attempts made for the row. |

## `checks/<user_id>.csv`

The end-of-document check record (`eltool/checks.py`, `CHECK_COLS`). The path is
`sessions/<name>/checks/<user_id>.csv`, or `checks/shared.csv` when sign-in is
off. It is kept apart from the layer files. There is one row per document. The
list columns hold row indices joined by `|`. Times are ISO 8601 UTC strings and
are empty when not set.

| Column | Content |
|---|---|
| `doc_id` | The document. |
| `opened_at` | When the check screen was first opened. |
| `finished_at` | When "Finish document" was last pressed. |
| `flagged` | Rows listed under "To check" when the check was opened. |
| `opened` | Rows the annotator opened in the check. |
| `looks_right` | Rows marked "Looks right". |
| `changed` | Rows the annotator changed in the check. |

## Settings

All six are fields of the session config in `eltool/config.py`. None is in
`ALLOWED_FIELDS` of `eltool/selfservice.py`, so self-service owners cannot set
them. They are set by an administrator.

| Setting | Default | Meaning |
|---|---|---|
| `suggestions_file` | none | Plain file name inside the session folder (no path parts, no leading dot) of the prepared suggestions. |
| `same_word_fill` | `skip` | `skip` fills repeats of the same word in a document; `off` does not. |
| `document_check` | `true` | Whether the required end-of-document check is used. |
| `check_unsure_quantile` | 0.25 | Between 0 and 1. A suggestion whose `confidence` is at or below this quantile of all confidences in the prepared file is marked unsure. |
| `near_tie_llm` | `false` | Whether the session's model is asked live on near-tie mentions. |
| `near_tie_margin` | 0.1 | At least 0. A suggestion counts as a near tie when its `margin` is below this value and it has an `llm_request`. |

## Prepared suggestions file

Read by `eltool/suggestions.py`. Only the columns below are read. Any other
column, a gold column included, is ignored and never returned. A file that does
not match the input gives no suggestions and is logged.

| Column | Required | Content |
|---|---|---|
| `row_idx` | yes | Row index in the input. |
| `mention_uid` | yes | Must match the input row's `mention_uid`. |
| `suggested_id` | yes | The suggested concept id. |
| `suggested_name` | no | Its name. |
| `suggested_type` | no | Its type. |
| `confidence` | no | A number. |
| `margin` | no | A number. |
| `llm_request` | no | JSON object with `system` (string), `user` (string), `ids` (non-empty list of strings) and `schema` (object). |
| `source` | no | Where the suggestion came from. It is copied to `_suggestion_source`. |

## How the analysis treats filled rows

`summarise(df, kb_col)` in `eval/analyze_study.py` takes a row as filled when its
`_filled_from` is non-empty (the column is optional). After the debug-gold
exclusion, filled rows are removed from every decision metric: `n`, accuracies,
times, ranks, revisit rate and `methods`. `compare_human_ai` (the paired
human-vs-AI comparison) leaves filled rows out of the human side in the same way,
so they count neither in `n` nor in `ai_missing`. Each `summarise` condition
entry also holds:

| Key | Content |
|---|---|
| `filled` | Number of filled rows (0 when the column is absent). |
| `filled_acc1` | Accuracy of the filled rows against gold, or None when there are none. |
| `suggestion_accepted` | Share of decision rows whose value equals their `_suggested_id`; None when the column is absent or empty on every row. Rows with an empty suggestion count in the denominator. |

A condition whose annotated rows are all filled still gets an entry, with `n` 0,
the accuracy, time and rank values None, `rescued`, `broken` and `revisit_rate`
0, and `filled` and `filled_acc1` set.
