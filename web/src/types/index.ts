export interface KBConfig {
  name: string
  endpoint_url: string
  method: 'GET' | 'POST'
  top_k: number
  request_template: string
  response_path: string
  id_field: string
  label_field: string
  score_field: string
  headers: string
  headers_set?: boolean   // UI-only: server holds stored headers (write-only)
  enable_dense: boolean
  enable_lexical: boolean
  search_in_type?: boolean
  expand_abbreviations?: boolean
}

export interface GraphConnection {
  uri: string
  user: string
  password: string
  password_set?: boolean   // UI-only: server holds a stored password (write-only)
  database?: string | null
  node_label: string
  id_prop: string
  rel_type: string
  rel_prop: string
  name_prop: string
  rel_include: string[]
  rel_exclude: string[]
}

export const DEFAULT_GRAPH: GraphConnection = {
  uri: '',
  user: 'neo4j',
  password: '',
  database: null,
  node_label: 'Concept',
  id_prop: 'cui',
  rel_type: 'RELATES_TO',
  rel_prop: 'rel',
  name_prop: 'concept',
  rel_include: [],
  rel_exclude: [],
}

export interface SessionConfig {
  session_name: string
  annotator: string
  input_path: string
  delimiter: string
  label_column: string
  info_columns: string[]
  kbs: KBConfig[]
  context_folder?: string | null
  doc_id_col?: string | null
  span_col?: string | null
  auto_select_secs?: number
  enable_auto_select?: boolean
  study_condition?: string
  collect_feedback?: boolean
  debug_show_gold?: boolean
  /** Input column holding each mention's gold concept id(s), "|"-separated. */
  gold_col?: string | null
  score_tie_threshold?: number
  entity_type_col?: string | null
  enable_llm_rerank?: boolean
  llm_provider?: string
  llm_base_url?: string | null
  llm_model?: string
  llm_top_n?: number
  llm_prompt?: string | null
  llm_api_key?: string | null
  llm_api_key_set?: boolean   // read-only flag from GET (key itself is masked)
  llm_cache_only?: boolean    // C4: answers come only from the prewarmed cache
  enable_graph?: boolean
  review_mode?: boolean            // mode C: the AI pre-annotates, the human works a queue
  review_spotcheck_rate?: number   // fraction of auto-eligible rows sent as spot-checks
  // Annotation flow v2 (admin-only settings)
  suggestions_file?: string | null
  same_word_fill?: 'skip' | 'off'
  document_check?: boolean
  check_unsure_quantile?: number
  near_tie_llm?: boolean
  near_tie_margin?: number
  graph?: GraphConnection | null
}

export interface LLMRerank {
  entity_id: string
  rationale: string
  confidence: number
  ranking: string[]
  model: string
  provider?: string
  cached?: boolean
  error?: string
}

export interface GraphNode {
  id: string
  name: string
  is_candidate: boolean
  degree?: number
  isolated?: boolean
}

export interface GraphEdge {
  source: string
  target: string
  rel: string
}

export interface GraphData {
  nodes: GraphNode[]
  edges: GraphEdge[]
  enabled: boolean
  error?: string
}

export interface MetricsOp {
  op: string
  count: number
  mean_ms: number
  p50_ms: number
  p95_ms: number
  max_ms: number
  total_s: number
  share: number
}

export interface MetricsInsights {
  enabled: boolean
  samples: number
  operations: MetricsOp[]
  memory: { peak_mb: number; mean_mb: number; psutil: boolean }
  throughput: { total_op_time_s: number; wall_time_s: number; mentions: number; mentions_per_s: number }
}

export interface GraphStatDoc {
  doc: string
  nodes: number
  edges: number
  query_ms: number
  iterations: number
  changed: number
  mentions: number
  edges_before: number
  edges_after: number
}

export interface GraphStats {
  count: number
  totals: { nodes: number; edges: number; query_ms: number; iterations: number }
  query_ms: { mean: number; p50: number; p95: number; max: number }
  nodes: { mean: number; p50: number; p95: number; max: number }
  docs: GraphStatDoc[]
}

export interface DocMention {
  idx: number
  label: string
  span: string
  selected: Record<string, string>   // kb name -> selected id
}

export interface DocumentMentions {
  doc_id: string
  kb_names: string[]
  mentions: DocMention[]
}

export interface Candidate {
  id: string
  label: string
  score: number | null
  matched_alias: string
  aliases: string[]
  semantic_groups: string
  semantic_types: string
  definition: string
}

export interface DocProgress {
  doc_id: string
  total: number          // pre-known number of entities in the document
  done: number
  position: number | null
  row_indices: number[]
}

/** The live model's answer on a near tie. */
export interface AiInfo {
  status: 'none' | 'pending' | 'ready' | 'unavailable'
  pick: string
  rationale: string
  final_pick: string
}

/** The ranker's prepared suggestion for a row. */
export interface Suggestion {
  id: string
  name: string
  type: string
  confidence: number | null
  source: string
  near_tie: boolean
  unsure: boolean
  ai: AiInfo | null
}

export interface CheckMention {
  idx: number
  label: string
  span: string
  selected: Record<string, string>
  filled_from: number | null
  head: number
  confidence: number | null
  near_tie: boolean
  unsure: boolean
  suggested_id: string
  ai: AiInfo | null
}

/** Stored per person and document; lists are row indexes, times ISO strings ("" = unset). */
export interface CheckRecord {
  doc_id: string
  opened_at: string
  finished_at: string
  flagged: number[]
  opened: number[]
  looks_right: number[]
  changed: number[]
}

export type CheckEvent = 'open' | 'finish' | 'looks_right' | 'opened' | 'changed'

export interface DocumentCheck {
  doc_id: string
  kb_names: string[]
  unsure_cut: number | null
  mentions: CheckMention[]
  check: CheckRecord | null
}

export interface RowData {
  idx: number
  total: number
  label: string
  label_column: string
  info: Record<string, string>
  annotations: Record<string, string>
  context_text?: string | null
  entity_span?: string | null
  doc_progress?: DocProgress | null
  /** DEBUG ONLY — present when the session sets debug_show_gold. */
  debug_gold?: string | null
  /** DEBUG ONLY — per gold component: is it in the index, and what is it? */
  debug_gold_info?: GoldReport[]
  /** Hint + confidence already recorded for this row; null = not yet. */
  feedback?: RowFeedback | null
  /** Review-mode sessions: what the queue may show for this row; null = not a queue row. */
  review?: ReviewInfo | null
  /** Review-mode sessions: the AI accepted this row on its own — read-only, never saved. */
  ai_accepted?: boolean
  /** The prepared suggestion for this row, if the session has one. */
  suggestion?: Suggestion | null
}

/** A `review` row shows the AI's pick; a `spotcheck` row deliberately shows nothing. */
export type ReviewInfo =
  | {
      route: 'review'
      llm_id: string
      label: string
      level: string          // sure | fairly_sure | unsure
      rationale: string
      reasons: string[]
    }
  | { route: 'spotcheck' }

// ── per-decision feedback (Annotation Guide Sec. 8) ───────────────────────────

export interface RowFeedback {
  hint: string
  confidence: string
}

export interface FeedbackOption {
  code: string
  label: string
}

export interface FeedbackOptions {
  hints: FeedbackOption[]
  confidence: FeedbackOption[]
}

/** UI panels whose opening is logged passively in `_panels`. */
export type PanelName = 'definition' | 'synonyms' | 'graph' | 'lookup' | 'document_review'

export interface Reflection {
  ranking: string[]
  comment: string
  submitted_at?: string
}

export interface GoldReport {
  id: string
  /** true = indexed, false = absent, null = the lookup itself failed */
  found: boolean | null
  label?: string
  semantic_groups?: string
  semantic_types?: string
  definition?: string
  n_aliases?: number
  error?: string
}


export interface Progress {
  total: number
  done: number
  resume_idx: number
  /** Review-mode sessions only: rows routed to the human (review|spotcheck), in order. */
  queue?: number[]
}

export interface ParsedFile {
  filename: string
  delimiter: string
  columns: string[]
  preview: Record<string, string>[]
  total_rows: number
  tmp_path: string
}

export const DEFAULT_KB: KBConfig = {
  name: '',
  endpoint_url: 'http://127.0.0.1:8765/query',
  method: 'POST',
  top_k: 10,
  request_template: '{"label": "{label}", "top_k": {top_k}}',
  response_path: 'results',
  id_field: 'id',
  label_field: 'label',
  score_field: 'score',
  headers: '{}',
  enable_dense: true,
  enable_lexical: false,
  search_in_type: true,
  expand_abbreviations: true,
}

// ── auth ──────────────────────────────────────────────────────────────────────

export type Role = 'admin' | 'reviewer' | 'annotator'

export interface User {
  id: number
  email: string
  name: string
  role: Role
}

/** A user as the admin Users page sees them (`/api/admin/users`). */
export interface AdminUser {
  id: number
  email: string
  name: string
  role: Role
  active: boolean
  session_names: string[]
  /** How many self-service sessions they own (counted against the per-person cap). */
  owned_sessions: number
}

/** `GET /admin/signup`: the open sign-up setting and how full the account cap is. */
export interface SignupStatus {
  open_signup: boolean
  accounts: number
  max_accounts: number
  /** The sessions a new account joins. */
  signup_sessions: string[]
}

export type InviteStatus = 'pending' | 'accepted' | 'revoked'

export interface Invite {
  id: number
  email: string
  role: Role
  session_names: string[]
  status: InviteStatus
}

export interface InviteCreated {
  invite: Invite
  sign_in_url: string
  already_registered: boolean
}

export interface FirebaseWebConfig {
  apiKey: string
  authDomain: string
  projectId: string
}

export interface AppInfo {
  hosted: boolean
  auth: boolean
  firebase: FirebaseWebConfig | null
  /** The data source attribution to show on every page; null when none is configured. */
  notice: string | null
  /** True when any verified Google account may sign in and create its own sessions. */
  open_signup: boolean
  /** What a self-service session may hold (the server's limits, for the screens to quote). */
  limits: SelfServiceLimits
}

export interface SelfServiceLimits {
  max_sessions: number
  max_upload_mb: number
  max_rows: number
  max_context_mb: number
}

/** `GET /sessions`. With auth off only `sessions` is sent. */
export interface SessionList {
  sessions: string[]
  /** The sessions the caller owns (self-service). Missing with auth off: treat as none. */
  owned?: string[]
  /** Own-session count against the cap; `null` for admins, missing with auth off. */
  quota?: { used: number; max: number } | null
  /** Admins only: session name to the owner's email. */
  owners?: Record<string, string>
}

// ── review (reviewer / admin) ─────────────────────────────────────────────────

/** A listed row's status; rows nobody has answered (`waiting`) are only counted. */
export type ReviewStatus = 'disagree' | 'single' | 'agreed' | 'changed' | 'decided'

/** How a decision was reached; the server derives it. `legacy`: saved before bases existed. */
export type Basis = 'accepted' | 'combined' | 'override' | 'bulk_agreed' | 'legacy'

/** One annotator's latest human answer, as sorted concept ids per KB. */
export interface ReviewAnswer {
  user_id: number
  user_name: string
  kb_ids: Record<string, string[]>
  /** Every KB has at least one id. */
  complete: boolean
  ts: string
}

/** A concept some annotator proposed for one KB. */
export interface ReviewOption {
  id: string
  user_ids: number[]
  /** Two or more answered and every one of them chose it. */
  preticked: boolean
}

export interface Adjudication {
  row_idx: number
  kb_values: Record<string, string>
  kb_ids: Record<string, string[]>
  note: string
  basis: Basis
  source_users: number[]
  reviewer_id: number
  reviewer_name: string
  ts: string
}

export interface ReviewRow {
  idx: number
  label: string
  doc_id: string
  status: ReviewStatus
  /** Send back with a decision; changes when an answer or the decision changes. */
  version: string
  /** Current annotators without a complete answer. */
  pending: number
  bulk_eligible: boolean
  answers: ReviewAnswer[]
  options: Record<string, ReviewOption[]>
  decision: Adjudication | null
}

export interface ReviewCounts {
  to_decide: number
  agreed: number
  decided: number
  waiting: number
}

export interface ReviewData {
  kb_names: string[]
  total: number
  has_context: boolean
  counts: ReviewCounts
  rows: ReviewRow[]
}

export interface ReviewSummary extends ReviewCounts {
  total: number
}

/** What the reviewer reads to judge one row. */
export interface ReviewRowContext {
  idx: number
  label: string
  doc_id: string
  info: Record<string, unknown>
  context_text: string | null
  entity_span: string | null
}

export type BulkSkipReason = 'out_of_range' | 'changed' | 'not_agreed' | 'pending'

export interface BulkResult {
  confirmed: number[]
  skipped: { row_idx: number; reason: BulkSkipReason }[]
}

export interface PairAgreement {
  a: number
  b: number
  n: number
  percent: number | null
  kappa: number | null
  /** Mean Jaccard overlap of the concept sets, 0-100. */
  overlap: number | null
}

export interface AgreementData {
  by_kb: Record<string, PairAgreement[]>
  excluded_script_rows: number
}
