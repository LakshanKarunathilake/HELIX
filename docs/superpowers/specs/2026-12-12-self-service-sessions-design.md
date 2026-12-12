# Open sign-up and self-service sessions — design

Date: 2026-12-12 · Owner: Lakshan Karunathilake · Status: draft, waiting for the owner's approval

## 1. Intent

Today only an admin can bring someone into HELIX (an invite) and only an admin can create a
session. The owner wants the hosted server at `https://helix.lodac.nii.ac.jp` to be open: **anyone
with a Google account can sign in, and each person can make and annotate their own sessions**,
with their own search server, their own Neo4j graph and their own LLM, while other people's
annotation work stays separate and private.

Why (the owner's words): people should be able to "join" and "create their own annotations while
others are annotating", using their own graph and LLM, which "we are calling". HELIX stays the
host of the app logic only; the services it calls belong to the user.

This design **supersedes three choices of the user-management design**
([`2026-11-25-user-management-design.md`](2026-11-25-user-management-design.md)): its anti-goal
"any Google account being able to sign in", its non-goal "self-service sign-up", and its non-goal
"per-user LLM or KB credentials". Everything else in it stays (roles, private layers, decision
log, review). It also overturns an accepted risk of the bring-your-own design
([`2026-11-08-hosted-byo-connections-design.md`](2026-11-08-hosted-byo-connections-design.md)
§4): DNS rebinding was tolerated because a gate limited who could try. With open sign-up that
gate is gone (§6).

## 2. What exists today

* **Sign-in** (`eltool/invites.py::provision`, `api/auth_routes.py`): a Google account signs in
  only if it already has a `users` row or a pending invite; otherwise `NotAuthorised("not_invited")`.
  The ID token must have a verified email and the `google.com` provider.
* **Roles** are global (`admin`, `reviewer`, `annotator`). A membership (`memberships` table)
  grants access to a named session. Non-admins list and open only member sessions; anything else
  is a 404.
* **Session creation and configuration are admin-only**: `POST /api/sessions/parse-file`,
  `POST /api/sessions`, `PUT /api/sessions/{name}`, `POST /api/sessions/{name}/context`,
  `DELETE /api/sessions/{name}`, `POST /api/kb/test`, `POST /api/graph/test` all depend on
  `require_admin`; the web routes `/configure*` are admin-only too.
* **A session can already hold its own connections**: `kbs[]` (endpoint, headers, templates),
  `graph` (uri, user, password, schema), and `llm_provider`, `llm_base_url`, `llm_model`,
  `llm_api_key`. These are write-only secrets (`eltool/secrets.py`): masked on read, kept on a
  blank save only while the address is unchanged.
* **The outbound guard** (`eltool/hosting.py`): in hosted mode KB and LLM URLs must be `https`
  and resolve to public addresses; Neo4j URIs must be encrypted (`neo4j+s`, `bolt+s`, `+ssc`);
  URLs with `@`, backslashes or ambiguous parsing are refused; redirects are not followed. The
  server's `HELIX_URL_ALLOWLIST` (here: `kb:8765`, `neo4j:7687` and the DGX tunnel
  `172.17.0.1:8000`) bypasses all of it.
* **Server keys**: with the OpenAI-compatible provider and a blank session key, the reranker
  falls back to the server's `OPENAI_API_KEY`, but only for the one base URL in
  `HELIX_LLM_ENV_KEY_BASE_URL` (`eltool/llm_reranker.py`).
* **Sessions share one global name space** (`session_dir(name)`, a slug), and create returns 409
  when the name exists.
* **Uploads**: `parse-file` reads the whole upload into memory with no size limit (nginx allows
  60 MB); the context zip has caps (50 MB upload, member and size limits).
* **A session has no owner**, only members. Deleting is refused once the decision log has any
  entry for the session.

## 3. Goals, non-goals, anti-goals

**Goals**
1. Any Google account with a verified email can sign in and gets an **annotator** account at once.
2. A signed-in person can create, edit and delete **their own sessions**: upload a CSV, name the
   label column, optionally upload a zip of context texts, and point the session at their own
   search server, graph and LLM. A non-admin account may own **at most 3 sessions at a time** and
   must delete one to make another; **admins have no limit** and are not counted.
   Two setup guides (§5.10) tell people how to run their own FAISS search server and Neo4j graph.
3. A person sees and opens only the sessions they own, plus the shared admin-made sessions they
   are added to. Admins see everything. Nobody else can see that someone's session exists. (An
   admin can still add a member to a self-service session through the existing admin tools; §5.8
   says what that means for deleting.)
4. A person annotates their own sessions, and shared sessions such as `demo`, in their own
   private layer as today, and downloads their own annotations. New accounts are added to the
   shared sessions named in `HELIX_SIGNUP_SESSIONS` (§5.1) so they do not start with an empty
   list.
5. Open sign-up is **off by default** and is switched on and off with one setting.
6. Abuse is bounded: per-person and server-wide limits, no access to the server's internal
   services or keys, no way to read another person's data.

**Non-goals**
* Sharing a self-made session with other people (the owner chose: only owner and admins).
* Letting a self-service owner review or adjudicate (the reviewer role stays admin-granted); the
  owner downloads their own annotations.
* A built-in search server for self-service sessions (the owner chose: **their own only**). The
  server's MeSH search and graph stay available to admin sessions such as `demo`.
* Emailing anyone; sign-in providers other than Google; approval queues.
* Encrypting stored keys at rest (see §6).

**Anti-goals** (a failure even if it technically works)
* Any self-service session being able to reach `kb`, `neo4j`, `caddy`, the DGX tunnel, other
  hosts on the lab's private network, or the server's cloud-metadata style addresses.
* The server's own LLM keys being sent to an address a user chose, in any code path.
* One person reading, changing, deleting or guessing the existence of another person's session,
  annotations, decisions, keys or uploads.
* Changing behaviour while the setting is off: invite-only, admin-only creation, exactly as today
  (all existing tests still pass unchanged).

## 4. Approaches considered

**How a person sets up a session** (chosen by the owner: *reuse the Configure form with limited
fields*).
* *Reuse Configure, server accepts an allow-list of fields* (chosen). One screen and one code
  path. The safety comes from a server-side allow-list, not from the form hiding fields.
* *A new simple form.* Rejected by the owner: two forms to keep in step.
* *Reuse Configure and clamp unsafe fields by deny-list.* Rejected: one forgotten field is a hole.

**Which search server** (chosen by the owner: *their own only*): every self-service session names
its own search server. Considered and rejected: own or built-in, built-in only.

**Who may join** (chosen by the owner: *any Google account*), without an approval step.

**Limits** (owner chose: caps on sessions and upload size). The owner first also asked for
"built-in search and graph only" and "no LLM re-ranking", then replaced them with "their own graph
and LLM", so those two are dropped. Cost-bearing LLM calls go to the person's own endpoint with
their own key.

**Where ownership is stored.**
* *A `session_owners` table in `helix.db`* (chosen). Not editable through a session's settings
  body, and cheap to query for quotas.
* *An `owner_id` field in `session.json`.* Rejected: the PUT body is merged into the config, so a
  crafted body could claim or release ownership.

## 5. Design

### 5.1 Settings

All read from the environment on each call, like the existing hosted switches.

| Setting | Default | Meaning |
|---|---|---|
| `HELIX_OPEN_SIGNUP` | off | `1` lets a new verified Google account create its own annotator account |
| `HELIX_MAX_ACCOUNTS` | 200 | open sign-up stops creating accounts at this many users in total |
| `HELIX_SELF_MAX_SESSIONS` | 3 | sessions one non-admin account may own at once; admins are exempt |
| `HELIX_SELF_MAX_UPLOAD_MB` | 5 | input CSV size |
| `HELIX_SELF_MAX_ROWS` | 5000 | rows in the input CSV |
| `HELIX_SELF_MAX_CONTEXT_MB` | 10 | context zip size |
| `HELIX_SELF_TESTS_PER_HOUR` | 20 | connection tests (KB, graph) per person per hour |
| `HELIX_SELF_CALLS_PER_HOUR` | 20000 | calls from the server to a person's own KB, graph and LLM, per person per hour |
| `HELIX_SELF_PARALLEL_CALLS` | 8 | requests of one person that may be talking to their own hosts at the same moment |
| `HELIX_SELF_MAX_RESPONSE_KB` | 2048 | the most the server reads from one reply of a person's KB, graph or LLM |
| `HELIX_SIGNUP_SESSIONS` | empty | comma-separated admin-made sessions a new open-sign-up account is added to (e.g. `demo`) |

The numbers are the author's proposal (§9).

**What the setting controls.** `HELIX_OPEN_SIGNUP` gates only two things: creating an account
without an invite (§5.2) and creating a new self-service session (§5.4). Everything that protects
or serves an *existing* self-service session is keyed on its `session_owners` row, not on the
setting: the owner can still open, edit, upload to, test and delete it, and the field allow-list
(§5.5), outbound rules (§5.6) and limits (§5.7) keep applying to it. Turning the setting off
therefore stops newcomers and new sessions and leaves what exists working, exactly as §5.11
says. With the setting off and no `session_owners` rows, every path behaves as today.

### 5.2 Sign-up

In `provision`, when there is no user for the uid or the email and no pending invite: if
`HELIX_OPEN_SIGNUP=1`, the claims pass the existing checks (verified email, `google.com`), and the
account count is below `HELIX_MAX_ACCOUNTS`, insert a user with role `annotator` and no
memberships except the sessions named in `HELIX_SIGNUP_SESSIONS` that exist (a missing name is
skipped). Otherwise refuse with the same generic message as today. A pending invite still wins:
it applies its role and sessions, and the signup sessions are not added on top. A deactivated user stays refused. `GET /api/info` adds
`open_signup` and the limits, so the web app can say so.

### 5.3 Ownership and names

New table `session_owners (session_name TEXT PRIMARY KEY, owner_id INTEGER NOT NULL REFERENCES
users(id), created_at TEXT NOT NULL)`; schema version 4, with a migration that creates it.

A self-service session is stored as `u<owner id>-<slug>`: the owner types a name, the server
slugs it (`[a-z0-9_-]`, at most 40 characters) and prefixes it. Two people can both choose "test"
and never collide, and a 409 can only be about the person's own sessions. The owner is also added
to `memberships`, so every existing membership check keeps working. The web app shows the name
without the prefix to its owner; admins see the full name and the owner.

A session **is self-service** exactly when it has a `session_owners` row. Admin-created sessions
have none and behave as today.

### 5.4 Who may do what

| | admin | owner of the session | other signed-in user |
|---|---|---|---|
| Create a session (within the limits) | ✔ (as today) | ✔ (an annotator or admin may; a reviewer may not) | same |
| Upload CSV, upload context zip, edit settings, delete | any session | own sessions | ✗ (404) |
| Test a KB or graph connection | ✔ | ✔ (rate limited) | ✔ for their own new session |
| See, open, annotate, download own annotations | ✔ | ✔ | ✗ (404) |
| Review, adjudicate, final export, metrics, decision log | ✔ | ✗ | ✗ |
| List sessions | all | own and member | own and member |

The existing access dependencies (`session_access`, `annotator_access`) are reused; a new
`session_owner_access` dependency (owner or admin) guards the configure and delete routes, and the
create route allows any signed-in non-reviewer. Every other admin-only route stays admin-only.

### 5.5 What a self-service session may set

The server, not the form, decides. For a self-service create or update it takes only these fields
from the request and ignores the rest:

* data: `delimiter`, `label_column`, `info_columns`, `doc_id_col`, `span_col`, `entity_type_col`
* search servers `kbs[]`: `name`, `endpoint_url`, `method`, `top_k`, `request_template`,
  `response_path`, `id_field`, `label_field`, `score_field`, `headers`, `enable_dense`,
  `enable_lexical`; at least one KB is required
* behaviour: `auto_select_secs`, `score_tie_threshold`, `enable_auto_select`
* graph: `enable_graph`, `graph` (uri, user, password, schema), `graph_pin_threshold`,
  `graph_switch_margin`
* LLM: `enable_llm_rerank`, `llm_provider`, `llm_base_url`, `llm_model`, `llm_top_n`,
  `llm_prompt`, `llm_api_key`

Forced by the server: `annotator` = the owner's name; `context_folder` = the session's own
uploaded context folder (a path is never accepted); `study_condition` = empty; `review_mode`,
`collect_feedback`, `debug_show_gold` = false; `llm_cache_only` = false; `input_path` fixed at
creation as today.

### 5.6 Outbound rules for self-service sessions

Applied wherever the server contacts a session's KB, graph or LLM: when saving, when testing, and
at call time.

1. **No allow-list.** `HELIX_URL_ALLOWLIST` is not consulted. Only public `https` KB and LLM
   URLs and encrypted Neo4j URIs pass; private, loopback, link-local and reserved addresses are
   refused (existing `_require_public`). Self-service sessions therefore cannot reach `kb`,
   `neo4j`, `caddy` or the DGX tunnel.
2. **No server keys.** The reranker uses only the session's own `llm_api_key`. The
   `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` fallback and `HELIX_LLM_ENV_KEY_BASE_URL` are skipped.
   Re-ranking enabled with no key is a save-time error ("add your API key"). The OpenAI-compatible
   provider requires a base URL.
3. **No stored secret to a new address.** Unchanged from `eltool/secrets.py`.
4. **Pin the resolved address, for all three clients** (the owner's decision): resolve the host
   once, check every address it returns, and connect to a checked address instead of resolving
   again, which closes the DNS rebinding window. The outbound clients are separate (`requests` in
   `eltool/kb_client.py`, the Neo4j driver in `eltool/graph_client.py`, the OpenAI SDK and httpx in
   `eltool/llm_reranker.py`), so each gets its own pinning and its own tests. Pinning must keep
   TLS certificate and host-name verification against the original host name (for the Neo4j
   driver too). If the builder finds that Neo4j cannot be pinned without weakening that
   verification, the build stops and comes back to the owner for a decision; it does not ship an
   unverified connection and does not silently drop Neo4j pinning. Pinning applies to
   self-service sessions; admin sessions keep the existing guard.
5. **Bounded volume.** Calls from the server to a person's own hosts are counted per person
   (`HELIX_SELF_CALLS_PER_HOUR`, `HELIX_SELF_PARALLEL_CALLS`), covering candidate search, graph,
   LLM, auto-annotate, batch saves that fetch candidates, and graph optimisation. Past a limit the
   request fails with a clear message. Replies are read only up to `HELIX_SELF_MAX_RESPONSE_KB`
   and the existing timeouts (15 s KB, 30 s LLM) stay.

### 5.7 Quotas and uploads

* On create: refuse with a clear message ("You already have 3 of 3 sessions. Delete one to
  create another.") when a non-admin already owns `HELIX_SELF_MAX_SESSIONS`. The count is of
  sessions with that person's `session_owners` row, so deleting one frees a place. Admins are
  never counted or refused, and sessions an admin makes through the admin path have no owner row.
* `parse-file`: stop reading the upload at `HELIX_SELF_MAX_UPLOAD_MB`, reject more than
  `HELIX_SELF_MAX_ROWS` rows, and delete the temporary file on any failure. Each person may have
  a few pending temporary files at most, and leftovers older than an hour are removed.
* Context zip: `HELIX_SELF_MAX_CONTEXT_MB`, other zip limits as today.
* Connection tests: `HELIX_SELF_TESTS_PER_HOUR` per person, so the server cannot be used as a
  scanner. A test that names a `session_name` (to reuse a stored secret) requires the caller to be
  that session's owner or an admin.
* A pending upload is bound to the person who made it; only that person can create a session
  from it.
* The account cap counts every user row, however created.
* nginx: unchanged (60 MB body limit stays above the application limits).

### 5.8 Deleting

An owner may delete their own session even when it has logged decisions, **provided every logged
decision and adjudication in it was made by the owner**: the server then removes the session
folder, its memberships, its owner row, and those decisions and adjudications. This adds the
first delete path to `eltool/decisions.py` (until now deliberately append-only); it is one narrow
function that deletes only rows of one session name whose user is the owner, and it runs inside
the same lock as the delete. If anyone else (another member, or an admin who annotated or
adjudicated there) has logged work in the session, the delete is refused with "Ask an admin to
delete this session"; admins delete under the existing admin rule (refused once decisions exist,
so an admin who wants it gone first removes the other members' history by other means, which is
out of scope). Admin-made sessions keep the existing rule.

### 5.9 Web app

* **Login page:** with open sign-up on, a line under the button: "New here? Signing in with Google
  creates your account." Refusal wording is unchanged.
* **Home:** every signed-in annotator sees **New session** (today admins only) and "N of 3 sessions
  used". Sessions show an "Own" or "Shared" tag; admins also see the owner's email.
* **Configure** (reused): for non-admins it shows the data, search server, behaviour, graph and
  LLM sections only. A notice on the LLM and graph sections: "Your key and password are stored on
  this server and used only for your sessions." The search server section links to the KB contract
  (`docs/kb-contract.md`) and kit (`deploy/kb-kit/`). The built-in MeSH option is not offered.
  Study condition, review mode, feedback, debug-gold and context folder are not shown.
* **Users (admin):** shows whether open sign-up is on, adds an "Owned sessions" count per user.
  Deactivating a user blocks them as today.

```
Home (annotator)                                  Configure (annotator)
 Sessions                      2 of 3 used         New session
 [New session]                                      1 Data     CSV, label column, context zip
 ┌ my-notes      Own     12/200 annotated          2 Search server (yours)   URL, token, fields
 └ demo          Shared  10/56  annotated          3 Behaviour
                                                    4 Graph (optional)  bolt URL, user, password
Login                                               5 LLM (optional)    provider, URL, model, key
 Sign in with Google                                [Test connection]  [Save]
 New here? Signing in creates your account.
```

### 5.10 Setup guides (attached documents)

Because every self-service session brings its own search server and graph, two guides ship with
the feature. They are plain Markdown in the repository, written for someone who has Docker and a
terminal but has not seen HELIX's code:

* [`docs/guides/search-server-setup.md`](../../guides/search-server-setup.md): setting up the
  FAISS search API (the KB server): what it needs, building an index (MeSH diseases with the
  ready-made builder, or their own terminology), starting it from the kit, giving it a public
  https address, the values to enter in HELIX, and troubleshooting.
* [`docs/guides/neo4j-setup.md`](../../guides/neo4j-setup.md): setting up the Neo4j graph: the
  shape HELIX expects (and that ids must equal the search server's ids), where to run it, making
  it reachable over encrypted Bolt, loading data (MeSH builder, or CSVs with the loader), checking
  it, the values to enter in HELIX, and troubleshooting.

In the web app the same two files are shown as **Help pages** (`/help/search-server` and
`/help/neo4j`, sign-in required like the rest of the app), rendered from the files themselves so
there is one copy. The new session form links to them: "How to set up a search server" under the
search server section, "How to set up a graph" under the graph section, and a "Setup guides" link
on the empty Home state. The guides already link to each other and to `docs/kb-contract.md`.

Writing the guides against the code showed three gaps that become part of the build:

1. **The KB kit assumes an adapter.** `deploy/kb-kit/docker-compose.yml` always sets
   `KB_ADAPTER_PATH`, which forces adapter mode even for an index built without one (the MeSH
   index). The kit gets an optional adapter, and the note in the search server guide is removed.
2. **There is no generic index builder.** The repository builds only the MeSH index
   (`scripts/build_demo_index.py`). A small `scripts/build_index_from_csv.py` (a CSV of concept
   ids and names to the three index files) is added, with a test, and Option B of the search
   server guide is completed with its command. Without it, "their own search server" is hard for
   anyone whose terminology is not MeSH.
3. **The commands have not been run end to end.** The hosted README already says its demo steps are
   not verified on a real server. Before the feature ships, someone follows each guide on a clean
   machine and fixes what it finds; the guides carry no "verified" claim until then.

### 5.11 Rollout and rollback

Deploy with the setting off (nothing changes). Then set `HELIX_OPEN_SIGNUP=1` and the limits in
`config/.env`, pass them through `config/docker-compose.server.yml`, and `./hc up -d api`. Firebase
needs no change: Google sign-in already accepts any account, and HELIX decides. Rollback: unset
`HELIX_OPEN_SIGNUP` and `./hc up -d api`. Accounts and sessions already made keep working; only new
people are turned away again.

## 6. Constraints and risks

* Hosted mode and auth mode must both be on for any of this (`HELIX_HOSTED=1`, `HELIX_AUTH=1`);
  with auth off the feature is inert.
* One uvicorn worker and a single SQLite file: unchanged. Limits keep the load small.
* Keys and passwords are stored in plain text in each session's `session.json`, readable by
  anyone with access to the server's folder, as for admins today. Users must be told (§5.9).
* **DNS rebinding** was accepted for trusted users only. Open sign-up exposes it to anyone, so
  §5.6 item 4 closes it for KB, LLM and Neo4j connections of self-service sessions. Admin sessions
  keep the old accepted risk.
* **Outbound traffic from the lab's address**: a self-service session makes the server call public
  hosts the user names. The guard blocks internal targets; the per-person call limit, parallel
  limit and response cap (§5.6 item 5) bound the volume; the lab should still treat the host as
  sending user-directed requests, up to about 5 calls a second per person.
* **Free accounts defeat per-person limits**: one person with many Google accounts gets many
  quotas. `HELIX_MAX_ACCOUNTS` caps the total; per-address limits are not in scope.
* Disk use: bounded per person by the upload and session limits, and in total by the account cap.

## 7. Tests that must exist

* With the setting off: a new Google account is refused, admin-only routes refuse annotators.
* With it on: a new account is created as annotator; the account cap stops the next one;
  deactivated users stay refused; an invite still applies its role and sessions.
* Ownership: names are prefixed and unique per owner; another user gets 404 for a session's
  settings, rows, export and delete, whether or not it exists; admins see all.
* Field allow-list: study, review, feedback, debug, context-folder and `llm_cache_only` values in
  a request are ignored; a `session_owners` claim in the body does nothing.
* Outbound rules: allow-listed hosts (`kb:8765`, `neo4j:7687`, `172.17.0.1:8000`), private and
  loopback addresses, `http` KB URLs and unencrypted Neo4j are refused for self-service sessions
  but still work for admin sessions; the server key is never used for a self-service LLM call; a
  stored secret is not sent to a changed address.
* Quotas: session count, upload size, row count and the test rate limit; a failed upload leaves
  no temporary file; context zip limits.
* Deletion: an owner deletes a session whose only decisions are their own and nothing of it
  remains; if another user has logged work the delete is refused; admin sessions with decisions
  still refuse.
* Setting off: with `HELIX_OPEN_SIGNUP` unset, existing self-service sessions can still be opened,
  edited, tested and deleted by their owners with the same outbound rules, new accounts and new
  self-service sessions are refused, and every pre-existing test passes unchanged.
* Sign-up sessions: a new account is added to the existing sessions in `HELIX_SIGNUP_SESSIONS` and
  only those; an invite's sessions replace that list.
* Volume: the hourly and parallel call limits and the response size cap stop a person's requests
  and leave other people's untouched.
* Three-session rule: a non-admin owning 3 sessions is refused a fourth with the message in §5.7,
  can create one after deleting; an admin can create more than 3 and is never refused.
* Guides: both guide files exist and are served at `/help/search-server` and `/help/neo4j`; every
  file path and relative link named in them exists in the repository; the form links to them.
* Index builder and kit: `scripts/build_index_from_csv.py` produces three files the search server
  loads and searches; the kit starts without an adapter when none is configured.
* Rebinding: for each of the three clients, a test host that answers a public address to the
  guard's lookup and a private address on the next lookup is still refused or connected to the
  checked address only; TLS verification against the original host name still rejects a
  certificate for another name.

## 8. Left to the builder

1. Module layout and the exact dependency names (`session_owner_access` is a suggestion).
2. The migration code for schema version 4, indexes, and the temporary-file cleanup mechanism.
3. How the address is pinned in `requests`, httpx and the OpenAI SDK, and in the Neo4j driver
   (§5.6 item 4), as long as verification against the original host name is kept.
4. Wording of error messages and notices; the visual style of the new Home tags and quota line.
5. Whether `parse-file` streams to disk or reads in chunks, as long as the limit is enforced
   without loading the whole upload.

## 9. Calls made by the author (please check)

* Open sign-up is **off by default** and switched by `HELIX_OPEN_SIGNUP`, so deploying the code
  changes nothing by itself.
* New people get the **annotator** role with no memberships; reviewers and admins are still made
  by an admin.
* The numbers in §5.1 (3 sessions, 5 MB, 5,000 rows, 10 MB context, 200 accounts, 20 tests per
  hour) are proposals.
* Ownership lives in a database table, and session names are `u<id>-<slug>` so names never
  collide or leak.
* A person without a key cannot enable LLM re-ranking, and the server's keys are never used for
  self-service sessions, even to the trusted DGX model.
* The allow-list (`HELIX_URL_ALLOWLIST`) does not apply to self-service sessions at all.
* **Pinning the resolved address** covers KB, LLM and Neo4j (the owner chose the widest option,
  against the author's recommendation of KB and LLM only). If Neo4j cannot be pinned without
  weakening TLS verification, the build stops and asks the owner.
* Rollback and the setting: it gates only newcomers and new sessions; existing self-service
  sessions keep working and keep their restrictions (§5.1).
* New accounts are added to the sessions named in `HELIX_SIGNUP_SESSIONS` (suggested value:
  `demo`), so they do not land on an empty list.
* Call volume is capped per person (20,000 calls an hour, 8 in parallel, 2 MB per reply).
* An owner may delete their own session even with logged decisions, as long as all of them are
  the owner's own; those decisions go with it. Anyone else's logged work blocks the delete.
* An admin may add members to a self-service session as today; the owner cannot, and annotators
  stay blind to each other.
* The setup guides are in-app Help pages rendered from the repository files, behind sign-in.
* The generic CSV index builder and the optional adapter in the kit are added to this build
  (§5.10), because the guides cannot be honest without them.
* Reviewers cannot create sessions (they cannot annotate either).
* Owners cannot review their own sessions; they download their own annotations with Export CSV.
