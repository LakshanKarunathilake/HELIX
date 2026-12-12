# Open sign-up and self-service sessions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let any verified Google account sign in without an invite and create, run and delete up to 3 sessions of its own, each calling the owner's own search server, Neo4j graph and LLM, while admins keep unlimited sessions and everything else stays as it is.

**Architecture:** A `session_owners` table marks a session as self-service. Everything that protects or limits such a session keys off that row (never off the sign-up setting), through an `OutboundPolicy` that the API passes to the KB, graph and LLM clients. The existing admin routes are reused: their `require_admin` dependency is replaced by role-aware dependencies, and a server-side field allow-list decides what a non-admin may set. The two setup guides ship as repository Markdown and as in-app Help pages.

**Tech Stack:** Python 3.11, FastAPI, SQLite (`helix.db`), pytest; React 18 + TypeScript + Vite (no JS test runner: web tasks are checked with `npm run build` and the manual checks in Task 15); `requests`, `httpx`, the `openai` SDK and the `neo4j` driver (already used).

**Spec:** [`docs/superpowers/specs/2026-12-12-self-service-sessions-design.md`](../specs/2026-12-12-self-service-sessions-design.md) (approved by the owner, with its UI sketches and the two guides in `docs/guides/`). Section numbers below (§) are that document's.

## Global Constraints

- Settings, read from the environment on every call (defaults): `HELIX_OPEN_SIGNUP` off; `HELIX_MAX_ACCOUNTS` 200; `HELIX_SELF_MAX_SESSIONS` 3 (non-admins only; admins exempt); `HELIX_SELF_MAX_UPLOAD_MB` 5; `HELIX_SELF_MAX_ROWS` 5000; `HELIX_SELF_MAX_CONTEXT_MB` 10; `HELIX_SELF_TESTS_PER_HOUR` 20; `HELIX_SELF_CALLS_PER_HOUR` 20000; `HELIX_SELF_PARALLEL_CALLS` 8; `HELIX_SELF_MAX_RESPONSE_KB` 2048; `HELIX_SIGNUP_SESSIONS` empty.
- `HELIX_OPEN_SIGNUP` gates only account creation without an invite and creation of new self-service sessions (§5.1). With it off and no `session_owners` rows, every path behaves exactly as today, and **every existing test passes unchanged**.
- Self-service session names are `u<owner id>-<slug>`: slug characters `[a-z0-9_-]`, at most 40 characters (§5.3). Existing `SLUG_RE` must still accept them.
- Quota refusal text: `You already have {n} of {max} sessions. Delete one to create another.` Admins are never counted or refused.
- Self-service outbound rules (§5.6): KB and LLM URLs public `https` only; Neo4j `neo4j+s`, `bolt+s`, `neo4j+ssc`, `bolt+ssc` only; `HELIX_URL_ALLOWLIST` ignored; the server's `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` and `HELIX_LLM_ENV_KEY_BASE_URL` never used; LLM re-ranking needs the session's own key; the OpenAI-compatible provider needs a base URL; existing timeouts stay (KB 15 s, LLM 30 s); redirects are not followed.
- Delete rule (§5.8): an owner may delete a self-service session only if every logged decision and adjudication in it is the owner's own; then those rows go with it. Otherwise refuse with `Ask an admin to delete this session`.
- Role rules: a new account is an `annotator` with no memberships except the sessions in `HELIX_SIGNUP_SESSIONS` that exist; reviewers cannot create sessions; owners cannot review.
- No new Python dependency. The web may add one Markdown renderer (`react-markdown`, no raw HTML).
- The owner has not asked for commits yet: at each **Commit** step, stage the files and ask before committing.
- Run the whole suite (`python3 -m pytest -q`) at the end of every backend task; the baseline must stay green.

## Review Focus

1. Two simultaneous "create session" requests from one person with 2 sessions already: exactly one succeeds (Task 6).
2. Session names that are empty, all symbols, non-ASCII, 80 characters, `../x`, or already used by the same person: refused or normalised with a clear message, never a path outside the sessions folder (Task 3).
3. Odd uploads at the cap: a BOM, a wrong delimiter, a header-only file, duplicate column names, exactly 5 MB, one byte over, a zip bomb in the context zip (Task 7).
4. A deactivated or demoted owner: their sessions stay on disk and counted, and they cannot use them; an admin can still open and delete them (Task 8).
5. A pending upload made by one person used by another, or left behind after a failure (Task 7).

---

## File structure

| File | Responsibility |
| --- | --- |
| `eltool/selfservice.py` (new) | settings, name helpers, field allow-list |
| `eltool/outbound.py` (new) | `OutboundPolicy`, `policy_for(session_name)` |
| `eltool/limits.py` (new) | per-person call, parallel and test limits |
| `eltool/pinning.py` (new) | checked-address connections for `requests`, httpx and Neo4j |
| `eltool/userdb.py`, `eltool/decisions.py`, `eltool/invites.py`, `eltool/auth.py` | owner table and queries, history deletion, open sign-up, access dependencies |
| `eltool/hosting.py`, `eltool/kb_client.py`, `eltool/graph_client.py`, `eltool/graph_pool.py`, `eltool/llm_reranker.py` | strict mode, policy, limits, pinning |
| `api/main.py`, `api/auth_routes.py` | routes switched to role-aware access; `/api/info`, `/api/sessions`, `/api/admin/signup` |
| `web/src/...` | Home, Login, Configure (reduced), Users, Help pages |
| `scripts/build_index_from_csv.py` (new), `deploy/kb-kit/docker-compose.yml`, `docs/guides/*.md` | the guide follow-ups (§5.10) |

---

### Task 1: Settings and the owner table

**Files:**
- Create: `eltool/selfservice.py`
- Modify: `eltool/userdb.py` (`SCHEMA_VERSION = 4`, add the table to `_SCHEMA`)
- Test: `tests/test_selfservice_settings.py`, `tests/test_session_owners.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class SelfServiceSettings` with fields `open_signup: bool, max_accounts: int, max_sessions: int, max_upload_mb: int, max_rows: int, max_context_mb: int, tests_per_hour: int, calls_per_hour: int, parallel_calls: int, max_response_kb: int, signup_sessions: tuple[str, ...]`; `settings() -> SelfServiceSettings` (reads the environment on every call; blank or non-numeric values fall back to the default).
- Produces in `userdb`: `set_owner(session_name: str, owner_id: int) -> None`, `owner_of(session_name: str) -> int | None`, `owned_sessions(user_id: int) -> list[str]`, `count_owned(user_id: int) -> int`, `count_users() -> int`, `delete_owner(session_name: str) -> None`, and `claim_session_slot(session_name: str, owner_id: int, max_sessions: int | None) -> bool` (one `BEGIN IMMEDIATE` transaction: counts the owner's sessions, refuses when `max_sessions` is not `None` and reached, otherwise inserts the owner row and the `memberships` row; returns whether it claimed).

- [ ] **Step 1: Write the failing tests.** `test_selfservice_settings.py`: `test_defaults` (empty env gives `open_signup False`, `max_sessions 3`, `max_upload_mb 5`, `max_rows 5000`, `max_context_mb 10`, `max_accounts 200`, `calls_per_hour 20000`, `parallel_calls 8`, `max_response_kb 2048`, `tests_per_hour 20`, `signup_sessions ()`); `test_env_is_read_on_each_call`; `test_bad_numbers_fall_back`; `test_signup_sessions_are_split_and_trimmed` (`" demo, other ,"` gives `("demo", "other")`). `test_session_owners.py`: `test_v3_database_is_upgraded` (create a database at `user_version` 3 by hand, call `userdb.connect()`, the table exists and old rows remain); `test_owner_roundtrip`; `test_count_owned_and_owned_sessions_are_per_user`; `test_claim_session_slot_respects_the_limit` (limit 2, third returns `False`, no rows added); `test_claim_session_slot_without_limit` (`None` always claims); `test_count_users_counts_every_row`.
- [ ] **Step 2: Run them.** `python3 -m pytest tests/test_selfservice_settings.py tests/test_session_owners.py -q`. Expected: FAIL (module and functions missing).
- [ ] **Step 3: Implement** the settings and the table (`session_owners (session_name TEXT PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES users(id), created_at TEXT NOT NULL)`, created by the existing `CREATE TABLE IF NOT EXISTS` loop so version 3 databases upgrade) and the `userdb` functions above.
- [ ] **Step 4: Run the new tests and the whole suite.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: session owners table and self-service settings`.

### Task 2: Open sign-up and the info endpoints

**Files:**
- Modify: `eltool/invites.py` (`provision`), `api/main.py` (`get_info`), `api/auth_routes.py` (new `GET /api/admin/signup`)
- Test: `tests/test_open_signup.py`

**Interfaces:**
- Consumes: `selfservice.settings()`, `userdb.count_users()`, `userdb.insert_user`.
- Produces: `provision` creates an `annotator` when there is no user and no pending invite, the setting is on, claims pass the existing checks (verified email, `google.com`) and `count_users() < max_accounts`; memberships are the existing sessions named in `signup_sessions`. `GET /api/info` adds `open_signup: bool` and `limits: {max_sessions, max_upload_mb, max_rows, max_context_mb}`. `GET /api/admin/signup` (admin only) returns `{open_signup, accounts, max_accounts, signup_sessions}`.

- [ ] **Step 1: Write the failing tests** using the fixtures in `tests/test_signin.py` (`sign_in`, `claims`, `admin`, `two_sessions`). `test_flag_off_still_refuses_new_accounts` (status 403, the existing `REFUSAL` body); `test_flag_on_creates_an_annotator` (role `annotator`, uid linked, cookie set); `test_new_account_joins_only_existing_signup_sessions` (setting `alpha,missing`: member of `alpha` only); `test_invite_wins_over_open_signup` (invite role and sessions applied, signup sessions not added); `test_account_cap_refuses_the_next_account`; `test_unverified_email_and_other_provider_stay_refused`; `test_deactivated_user_stays_refused`; `test_second_sign_in_of_a_new_account_reuses_it`; `test_info_reports_open_signup_and_limits_without_secrets`; `test_admin_signup_endpoint_is_admin_only` (annotator gets 403).
- [ ] **Step 2: Run.** `python3 -m pytest tests/test_open_signup.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** in the `row is None` branch of `provision` (a helper `_open_signup_user(conn, claims, email, uid) -> userdb.User | None` that inserts the user and memberships in one transaction), and the two endpoints.
- [ ] **Step 4: Run** the new tests, `tests/test_signin.py`, `tests/test_auth_api.py`, then the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: open sign-up behind HELIX_OPEN_SIGNUP`.

### Task 3: Names, ownership access and the session list

**Files:**
- Modify: `eltool/selfservice.py`, `eltool/auth.py`, `api/main.py` (`get_sessions`), `api/auth_routes.py` (`_user_json`)
- Test: `tests/test_selfservice_access.py`

**Interfaces:**
- Produces in `selfservice`: `session_name_for(owner_id: int, display: str) -> str` (lower-cases, maps other characters to `-`, trims `-`/`_`, at most 40 characters, raises `ValueError("Enter a session name")` when nothing is left); `display_name(name: str) -> str` (strips a leading `u<digits>-`).
- Produces in `auth`: `creator_access(request: Request) -> userdb.User | None` (signed in, role `admin` or `annotator`, else 403 `Reviewers cannot create sessions`; auth off returns `None`); `session_owner_access(name: str, request: Request) -> userdb.User | None` (admin, or the user with the `session_owners` row for `name`; anyone else gets 404 `Session not found`, whether or not the session exists; auth off returns `None`).
- `GET /api/sessions` keeps `sessions` and adds `owned: list[str]`, `quota: {used, max} | null` (`null` for admins) and, for admins only, `owners: {session_name: owner_email}`. `_user_json` adds `owned_sessions: int`.

- [ ] **Step 1: Write the failing tests.** Names: `test_name_is_prefixed_and_slugged` (`session_name_for(7, "My Notes!")` is `u7-my-notes`), `test_name_is_capped_at_40_characters_of_slug`, `test_empty_or_symbol_only_name_is_refused`, `test_dotdot_and_slashes_cannot_escape` (`"../x"` gives `u7-x`, no `/` or `..`), `test_prefixed_name_matches_slug_re`, `test_display_name_strips_the_prefix`. Access: `test_owner_and_admin_pass_owner_access`, `test_other_user_gets_404_for_existing_and_missing_sessions_alike`, `test_reviewer_cannot_create`, `test_annotator_and_admin_may_create`. List: `test_sessions_list_marks_owned_and_quota` (annotator: `owned` has the session, `quota == {"used": 1, "max": 3}`), `test_admin_quota_is_null`, `test_users_list_counts_owned_sessions`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the helpers and the two dependencies; extend the two endpoints without removing existing keys.
- [ ] **Step 4: Run** new tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: self-service names, owner access, session list quota`.

### Task 4: The field allow-list

**Files:**
- Modify: `eltool/selfservice.py`
- Test: `tests/test_selfservice_fields.py`

**Interfaces:**
- Produces: `clamp_for_self_service(body: dict, *, owner_name: str) -> dict` returning only the allowed fields of §5.5 (data; `kbs[]` with `name, endpoint_url, method, top_k, request_template, response_path, id_field, label_field, score_field, headers, enable_dense, enable_lexical`; behaviour; `enable_graph` and `graph`; the LLM fields), plus the forced values: `annotator = owner_name`, `study_condition = ""`, `review_mode = False`, `collect_feedback = False`, `debug_show_gold = False`, `llm_cache_only = False`, `context_folder = None`. It never copies `input_path`, `session_name`, `owner_id` or any unknown key. Raises `ValueError` when no KB is given (`Add your own search server`).

- [ ] **Step 1: Write the failing tests:** `test_unknown_and_admin_only_fields_are_dropped` (body with `study_condition: "A"`, `review_mode: True`, `collect_feedback: True`, `debug_show_gold: True`, `llm_cache_only: True`, `context_folder: "/etc"`, `owner_id: 1`, `input_path: "/x"`, `junk: 1` yields none of them except forced values), `test_allowed_fields_pass_through`, `test_kb_extra_keys_are_dropped`, `test_a_kb_is_required`, `test_annotator_is_the_owner_name`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** as an explicit allow-list of constants (`ALLOWED_FIELDS`, `KB_FIELDS`), not a deny-list.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: self-service field allow-list`.

### Task 5: Strict outbound rules and no server keys

**Files:**
- Create: `eltool/outbound.py`
- Modify: `eltool/hosting.py`, `eltool/llm_reranker.py`, `eltool/kb_client.py`, `eltool/graph_client.py`, `eltool/graph_pool.py`, `api/main.py` (`_check_hosted_urls`, `_get_reranker`, every `KBClient(`, `fetch_entity(`, `resolve_graph_client(` call site)
- Test: `tests/test_selfservice_outbound.py`

**Interfaces:**
- Produces in `outbound`: `@dataclass(frozen=True) class OutboundPolicy: strict: bool = False; owner_id: int | None = None`; `ADMIN = OutboundPolicy()`; `policy_for(session_name: str) -> OutboundPolicy` (strict with the owner id when a `session_owners` row exists, else `ADMIN`).
- `hosting.check_outbound_url(url: str, *, strict: bool = False) -> str` and `check_neo4j_uri(uri: str, *, strict: bool = False) -> str`: with `strict`, `HELIX_URL_ALLOWLIST` is not consulted and the public-address and scheme rules apply whether or not hosted mode is on.
- `LLMReranker(..., allow_server_key: bool = True)`; with `False`, `_default_key` returns `None` and a missing key raises `LLMRerankError("Add your API key to turn on re-ranking")`; `_get_reranker(..., policy: OutboundPolicy = ADMIN)`.
- `KBClient(cfg, timeout=15.0, policy=ADMIN)`, `fetch_entity(cfg, entity_id, timeout=10.0, policy=ADMIN)`, `GraphClientPool.get(conn, policy=ADMIN)` (the pool key includes `policy.strict`, so a strict client is never shared with an admin one), `Neo4jGraphClient.from_connection(conn, policy=ADMIN)`; `_check_hosted_urls(cfg, policy=ADMIN)`.

- [ ] **Step 1: Write the failing tests** (monkeypatch `socket.getaddrinfo`): `test_strict_ignores_the_allowlist` (`kb:8765` in `HELIX_URL_ALLOWLIST` passes for `ADMIN`, refused when strict), `test_strict_refuses_http_private_loopback_and_dgx_tunnel_address` (`172.17.0.1:8000`), `test_strict_refuses_unencrypted_neo4j`, `test_strict_accepts_public_https_and_neo4j_plus_s`, `test_admin_behaviour_is_unchanged`, `test_server_keys_are_never_used_for_self_service` (all of `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` set, and `HELIX_LLM_ENV_KEY_BASE_URL` equal to the session's base URL: a self-service reranker still has no key and raises the "Add your API key" error), `test_openai_compatible_needs_a_base_url`, `test_policy_for_reads_the_owner_row`, `test_save_time_check_uses_strict_for_self_service` (through the route in Task 6, so this test is completed there).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the policy, the `strict` parameters and pass `policy_for(name)` at every call site that loads a session by name (candidates, auto-annotate, entity lookup, graph candidates/document/optimize/optimize-all, debug-gold lookup, re-rank).
- [ ] **Step 4: Run** the new tests, `tests/test_hosting.py`, `tests/test_kb_client_guard.py`, `tests/test_graph_connection.py`, `tests/test_llm_reranker_core.py`, then the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: strict outbound rules for self-service sessions`.

### Task 6: Create a self-service session

**Files:**
- Modify: `api/main.py` (`create_session`, `CreateSessionRequest` use), `api/auth_routes.py` if needed
- Test: `tests/test_selfservice_create.py`

**Interfaces:**
- Consumes: `creator_access`, `selfservice.clamp_for_self_service`, `session_name_for`, `userdb.claim_session_slot`, `OutboundPolicy`.
- Produces: `POST /api/sessions/parse-file` now depends on `creator_access` (its limits come in Task 7). `POST /api/sessions` now depends on `creator_access`. For an admin it is unchanged. For an annotator, when `HELIX_OPEN_SIGNUP` is on: `session_name` is a display name, the stored name is `session_name_for(user.id, session_name)`, the body goes through `clamp_for_self_service`, outbound checks use a strict policy, the slot is claimed first (`claim_session_slot(name, user.id, max_sessions)`), and any failure after the claim removes the owner and membership rows and the folder. Response `{"session_name": <stored name>}`. With the setting off, a non-admin gets 403 `Administrators only` as today. Quota refusal is HTTP 409 with the Global Constraints text.

- [ ] **Step 1: Write the failing tests** (upload through `/api/sessions/parse-file` as the annotator): `test_annotator_creates_a_session_with_a_prefixed_name`, `test_owner_row_and_membership_exist`, `test_forced_fields_ignore_the_body`, `test_flag_off_refuses_a_non_admin`, `test_fourth_session_is_refused_with_the_message` (status 409, text exact), `test_admin_can_create_more_than_three_and_is_never_counted`, `test_two_simultaneous_creates_with_two_owned_yield_one_success` (threads, a barrier; exactly one 200), `test_failure_after_the_claim_releases_the_slot` (force `SessionConfig` validation to fail; `count_owned` unchanged), `test_internal_address_in_the_body_is_refused_for_self_service` (`http://kb:8765/query` with the allow-list set, and `neo4j://` graph), `test_llm_rerank_without_key_is_refused_at_save`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the branch in `create_session`; keep the admin code path byte-for-byte equivalent in behaviour.
- [ ] **Step 4: Run** new tests, `tests/test_hosted_confinement.py`, `tests/test_security_hardening.py`, the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: create self-service sessions`.

### Task 7: Upload limits and pending uploads

**Files:**
- Modify: `api/main.py` (`parse_file`, `upload_context`, `_TMP` handling), `eltool/context_upload.py` if its limits are not parameterised
- Test: `tests/test_selfservice_uploads.py`

**Interfaces:**
- Produces: `POST /api/sessions/parse-file` depends on `creator_access`. For non-admins it stops reading at `max_upload_mb` (HTTP 413 `That file is over {n} MB. Split it or remove columns you don't need.`), rejects more than `max_rows` rows (413) and an unreadable or header-only file (400), and deletes its temp file on any failure. The temp file name is bound to the uploader (the file name starts with the user id, or a small record beside it) so only that user can create a session from it (400 `Uploaded file not found — please re-upload.` for anyone else); a user keeps at most 3 pending temp files, and files older than 1 hour are removed when `parse-file` runs. Context zip upload (`POST /api/sessions/{name}/context`, owner or admin) uses `max_context_mb` for non-admin owners; other zip limits as today.

- [ ] **Step 1: Write the failing tests:** `test_file_at_the_limit_passes_and_one_byte_over_is_413`, `test_too_many_rows_is_413`, `test_header_only_and_binary_files_are_400_and_leave_no_temp_file`, `test_bom_and_semicolon_delimiter_files_parse`, `test_duplicate_column_names_are_handled` (the preview lists them without a 500), `test_a_pending_upload_cannot_be_used_by_another_user`, `test_stale_pending_uploads_are_removed`, `test_at_most_three_pending_uploads_per_user`, `test_context_zip_over_the_owner_limit_is_413`, `test_zip_bomb_is_refused`, `test_admin_upload_limits_are_unchanged`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the chunked read with the cap and the binding; keep admin behaviour as is.
- [ ] **Step 4: Run** new tests, `tests/test_context_upload.py`, the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: upload limits for self-service sessions`.

### Task 8: Owner routes: edit, context, delete, test

**Files:**
- Modify: `api/main.py` (`update_session`, `upload_context`, `delete_session`, `test_kb`, `test_graph`), `eltool/decisions.py`, `eltool/limits.py` (create here with `check_test_rate`)
- Test: `tests/test_selfservice_owner_routes.py`

**Interfaces:**
- Produces in `decisions`: `only_user_logged(session_name: str, user_id: int) -> bool` (true when every decision and adjudication row for the session was made by that user, also when there are none) and `delete_history(session_name: str) -> None` (deletes both tables' rows for the name; called only after `only_user_logged`).
- Produces in `limits`: `class LimitExceeded(Exception)` and `check_test_rate(user_id: int) -> None` (raises when the person has made `tests_per_hour` KB or graph tests in the past hour); `reset_for_tests() -> None`.
- Routes: `PUT /api/sessions/{name}`, `POST /api/sessions/{name}/context` and `DELETE /api/sessions/{name}` depend on `session_owner_access`; for a self-service session an owner's PUT body goes through `clamp_for_self_service` and strict checks and `merge_secrets` still applies; an admin editing any session keeps today's behaviour. `POST /api/kb/test` and `POST /api/graph/test` depend on `creator_access`; for non-admins they use a strict policy, count against `check_test_rate` (HTTP 429 `Too many connection tests. Try again later.`), and a named `session_name` requires the caller to own it or be an admin. Delete: owner of a self-service session: allowed when `only_user_logged(name, owner)`; then `delete_history`, memberships, owner row and folder go in one `_WRITE_LOCK` section; otherwise 409 `Ask an admin to delete this session`. Admin sessions and admin deletes keep the existing refusal once decisions exist. These routes work with `HELIX_OPEN_SIGNUP` off (they key on the owner row).

- [ ] **Step 1: Write the failing tests:** `test_owner_can_edit_and_other_user_gets_404`, `test_owner_edit_ignores_forbidden_fields`, `test_stored_secret_is_not_sent_to_a_changed_address`, `test_owner_deletes_a_session_with_only_their_own_decisions` (nothing of it remains: folder, memberships, owner row, decisions, adjudications; `count_owned` drops), `test_delete_is_refused_when_another_user_logged_work` (409 text exact, nothing removed), `test_admin_made_session_with_decisions_still_cannot_be_deleted`, `test_flag_off_owner_routes_still_work`, `test_deactivated_owner_cannot_use_routes_but_admin_can_delete` (Review Focus 4), `test_test_routes_refuse_internal_addresses_for_non_admins`, `test_test_rate_limit_returns_429_after_the_limit_and_resets_for_others`, `test_test_with_session_name_needs_ownership`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the dependencies, the two `decisions` functions and the limiter's test-rate part.
- [ ] **Step 4: Run** new tests, `tests/test_admin_users.py`, `tests/test_decisions.py`, `tests/test_decision_integrity.py`, the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: owner routes for self-service sessions`.

### Task 9: Call volume limits

**Files:**
- Modify: `eltool/limits.py`, `eltool/kb_client.py`, `eltool/graph_client.py`, `eltool/llm_reranker.py`, `api/main.py` (the loops in auto-annotate, `rows/batch`, graph optimise)
- Test: `tests/test_selfservice_limits.py`

**Interfaces:**
- Produces in `limits`: `count_call(owner_id: int) -> None` (raises `LimitExceeded("Too many requests to your search server, graph or LLM. Try again in an hour.")` past `calls_per_hour`, counted per owner over a sliding hour); `call_slot(owner_id: int) -> ContextManager[None]` (at most `parallel_calls` at once; extra callers wait up to 5 s, then raise `LimitExceeded`). Used only when `policy.strict`. KB, graph and LLM clients call both before each outbound request. Replies are read only up to `max_response_kb` (KB and LLM: stream and stop; error `The reply from your server was too large.`). Routes with no per-call error channel (auto-annotate, `rows/batch`, graph optimise) turn `LimitExceeded` into HTTP 429; candidate and graph routes keep their existing per-call error strings.

- [ ] **Step 1: Write the failing tests:** `test_hour_limit_blocks_the_next_call_for_that_owner_only`, `test_sliding_window_frees_calls_after_an_hour` (injectable clock), `test_parallel_limit_makes_extra_callers_wait_then_fail`, `test_admin_calls_are_not_counted`, `test_oversized_reply_is_refused` (KB server stub returning 3 MB), `test_auto_annotate_returns_429_when_the_limit_is_hit`, `test_graph_and_llm_calls_are_counted`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the sliding-window counter and semaphore map (in-process, one worker as today) and wire them in.
- [ ] **Step 4: Run** new tests, `tests/test_kb_search.py`, `tests/test_graph_optimize_api.py`, `tests/test_llm_reranker_core.py`, the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: per-person outbound call limits`.

### Task 10: Pin the checked address for KB and LLM calls

**Files:**
- Create: `eltool/pinning.py`
- Modify: `eltool/kb_client.py`, `eltool/llm_reranker.py`
- Test: `tests/test_selfservice_pinning.py`

**Interfaces:**
- Produces: `resolve_checked(host: str, port: int, *, strict: bool) -> list[str]` (resolve once, require every returned address public, raise `UnsafeURLError`); `pinned_requests_session(url: str) -> requests.Session` and `pinned_httpx_client(base_url: str, timeout: float) -> httpx.Client`, each connecting to one checked address while TLS certificate and host-name verification use the original host name and no redirects are followed. Strict policies use them for `KBClient.query`, `fetch_entity` and the OpenAI-compatible client; admin calls are unchanged.

- [ ] **Step 1: Write the failing tests** (no network; monkeypatch `socket.getaddrinfo` to count calls and answer public then private, and capture the address passed to the socket connect and the `server_hostname` passed to TLS): `test_a_second_private_answer_is_never_connected_to` (KB and LLM), `test_connection_goes_to_the_checked_address_with_the_original_server_name`, `test_a_name_that_resolves_to_any_private_address_is_refused`, `test_admin_calls_resolve_as_before`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the helpers (suggested: a `requests` transport adapter and an httpx transport that dial the checked IP and set `server_hostname`; the builder chooses the mechanism, but verification must stay on).
- [ ] **Step 4: Run** the new tests and the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: pin checked addresses for KB and LLM calls`.

### Task 11: Pin the checked address for Neo4j

**Files:**
- Modify: `eltool/pinning.py`, `eltool/graph_client.py`
- Test: `tests/test_selfservice_pinning_neo4j.py`

**Interfaces:**
- Produces: `neo4j_driver_pinned(uri: str, auth: tuple[str, str], **kwargs)` returning a driver whose connections go to a checked address while the certificate is verified against the original host name (for `+s` addresses; for `+ssc` addresses the existing no-verification behaviour is kept). `Neo4jGraphClient._driver_lazy` uses it when the policy is strict. If the driver cannot do this without weakening verification, raise `GraphError("Could not verify this connection")` and **stop the task and report to the owner** (spec §5.6 item 4); do not skip or weaken it.

- [ ] **Step 1: Write the failing tests** (stub the driver's socket layer): `test_second_private_answer_is_never_connected_to`, `test_tls_name_check_uses_the_original_host`, `test_plus_ssc_keeps_its_existing_behaviour`, `test_admin_driver_is_unchanged`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** (suggested: the driver's `resolver` hook with checked addresses, then confirm in a test against the real driver's connection code that the name check is not skipped).
- [ ] **Step 4: Run** the new tests and the whole suite. Expected: PASS, or the stop-and-report above.
- [ ] **Step 5: Commit** `feat: pin checked addresses for Neo4j connections`.

### Task 12: Web: sign-in line, Home and routes

**Files:**
- Modify: `web/src/api/client.ts`, `web/src/types/index.ts`, `web/src/pages/Login.tsx`, `web/src/pages/Home.tsx`, `web/src/App.tsx`, `web/src/components/NavBar.tsx`

**Interfaces:**
- Consumes: `GET /api/info` (`open_signup`, `limits`), `GET /api/sessions` (`sessions`, `owned`, `quota`).
- Produces: `Login` shows "New here? Signing in with Google creates your account." only when `open_signup`. `Home`: **New session** and "N of M sessions used" for admins (no quota text) and annotators (never reviewers); tags "Own" and "Shared"; the empty state "Start your first session" with a link to the Setup guides; the `/configure` and `/configure/:sessionName` routes allow `admin` and `annotator` (a `creatorOrOwner` guard); session names are shown without the `u<id>-` prefix for non-admins, and admins also see the owner when the API gives it.

- [ ] **Step 1: Write the type changes first** (`SessionList`, `Info` with the new fields) so the build fails where the screens use them.
- [ ] **Step 2: Run** `cd web && npm run build`. Expected: FAIL on the new types.
- [ ] **Step 3: Implement** the Login line, Home changes and routes as above (matching the Home and Login sketches in the spec's UI review).
- [ ] **Step 4: Run** `cd web && npm run build`. Expected: PASS (tsc and vite).
- [ ] **Step 5: Commit** `feat(web): home quota, own and shared tags, new-session access`.

### Task 13: Web: reduced Configure, errors, Users additions, Help pages

**Files:**
- Modify: `web/src/pages/Configure.tsx`, `web/src/pages/Users.tsx`, `web/src/App.tsx`, `docker/Dockerfile.web`, `web/vite.config.ts`, `web/package.json`
- Create: `web/src/pages/Help.tsx`

**Interfaces:**
- Consumes: `GET /api/admin/signup`, `owned_sessions` in the users list, the API error texts from Tasks 6 to 9.
- Produces: `Configure` with `selfService = role !== 'admin'` shows only the sections Data, Your search server, Your graph (optional), Your LLM (optional) with the notices and links of §5.9, hides study condition, review mode, feedback, debug-gold and context folder, never offers the built-in MeSH option, shows inline errors from 400/409/413/429 replies on the field they name where the text names one, and "Test connections". `Users` shows the open sign-up banner ("Open sign-up is on · N of M accounts · new accounts join: …") and an "Own sessions" column. `Help` at `/help/:guide` (`search-server` or `neo4j`, signed-in users) renders `docs/guides/search-server-setup.md` and `docs/guides/neo4j-setup.md` as Markdown without raw HTML; both the Vite build and `docker/Dockerfile.web` must have the files available.

- [ ] **Step 1: Add the failing build check:** import the two guide files in `Help.tsx` and route to it before the files are wired into the Docker build; run `docker build -f docker/Dockerfile.web .` from the repository root. Expected: FAIL (guides missing from the image).
- [ ] **Step 2: Implement** the Configure reduction (a prop-driven view over the existing form state; the admin view must render exactly as before), the Users additions, the Help page and the Docker/Vite changes.
- [ ] **Step 3: Run** `cd web && npm run build` and the Docker build above. Expected: PASS.
- [ ] **Step 4: Check by eye** with `npm run dev` against a local API in auth mode (`HELIX_AUTH=1`, `HELIX_HOSTED=1`): log in as admin and as annotator, compare with the UI sketches in the spec review, and open both Help pages.
- [ ] **Step 5: Commit** `feat(web): self-service configure form, users banner, help pages`.

### Task 14: Guide follow-ups: optional adapter and CSV index builder

**Files:**
- Modify: `deploy/kb-kit/docker-compose.yml`, `deploy/kb-kit/README.md`, `docs/guides/search-server-setup.md`
- Create: `scripts/build_index_from_csv.py`
- Test: `tests/test_build_index_from_csv.py`, `tests/test_container_files.py` (kit check)

**Interfaces:**
- Produces: `build_index_from_csv(csv_path: Path, out_prefix: Path, *, id_column: str, name_column: str, alias_column: str | None, embed: Callable[[list[str]], np.ndarray], delimiter: str = ",") -> dict` writing `<prefix>.faiss`, `<prefix>_metadata.pkl`, `<prefix>_config.json` in the format of `scripts/build_demo_index.py` (reuse its `build_index`; records use the same keys; aliases split on `|`), plus a `main()` with `--csv --out --id-column --name-column [--alias-column]`. The kit's `docker-compose.yml` sets `KB_ADAPTER_PATH` and mounts the adapter folder only when `ADAPTER_HOST_DIR` is set (a compose variable default of an empty mount that does not force adapter mode; the builder picks the mechanism and proves it in the test).

- [ ] **Step 1: Write the failing tests:** `test_csv_with_aliases_builds_loadable_files` (a fake `embed`, three terms, loads with `SAPBERTIndexSearcher`-style reading: same row order as vectors), `test_missing_id_or_empty_name_rows_are_skipped_and_reported`, `test_duplicate_ids_share_one_entity`, `test_semicolon_delimiter`, `test_kit_without_adapter_does_not_set_the_adapter_path`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the builder and the kit change.
- [ ] **Step 4: Run** the new tests, `tests/test_build_demo_index.py`, `tests/test_container_files.py`, the whole suite. Expected: PASS.
- [ ] **Step 5: Update the guide:** replace the workaround note and Option B's planned-helper paragraph in `docs/guides/search-server-setup.md` with the real command and the optional adapter; check every path and link in both guides resolves (`grep` each relative link).
- [ ] **Step 6: Commit** `feat: optional adapter in the KB kit and a CSV index builder`.

### Task 15: Roll out and verify on JABWOT

**Files:**
- Modify: `deploy/hosted/docker-compose.yml` and `deploy/hosted/.env.example` (pass the new settings, off by default), `deploy/hosted/README.md` (a short "Open sign-up" section), `SERVER-NOTES.md` on the server (not in the repository)

- [ ] **Step 1: Whole-branch checks.** `python3 -m pytest -q` (all green), `cd web && npm run build`, `docker build -f docker/Dockerfile.web .`.
- [ ] **Step 2: Ask the owner to review the branch and merge it.** The server tracks the branch the owner names; do not deploy unreviewed code.
- [ ] **Step 3: Deploy with the setting off** (`git -C code pull`, `./hc build && ./hc up -d`, from `/mnt/exssd1/share/lakshan/HELIX`). Check: `./hc ps` healthy, an existing sign-in works, the demo session opens, and a brand-new Google account is still refused.
- [ ] **Step 4: Turn it on** in `config/.env` and `config/docker-compose.server.yml`: `HELIX_OPEN_SIGNUP=1`, `HELIX_SIGNUP_SESSIONS=demo`, the limits at their defaults; `./hc up -d api`.
- [ ] **Step 5: Live check with two Google accounts** (the owner types the sign-ins): the second account signs in uninvited and lands on Home with `demo` and "0 of 3 used"; creates a session pointing at a public KB; annotates a few rows; exports its own CSV; confirms the first account cannot see that session; deletes it; creates a fourth to see the refusal after three. Check that an internal address (`http://kb:8765/query`) is refused in its form.
- [ ] **Step 6: Rollback check:** unset `HELIX_OPEN_SIGNUP`, `./hc up -d api`: a new account is refused again and the second account's existing sessions still open.
- [ ] **Step 7: Update `SERVER-NOTES.md` and the memory index** with the new settings and the rollback line.
