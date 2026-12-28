import type { AdminUser, Adjudication, AgreementData, AiInfo, CheckEvent, CheckRecord, DocumentCheck, BulkResult, AppInfo, Candidate, DocumentMentions, FeedbackOptions, GraphConnection, GraphData, Invite, InviteCreated, KBConfig, LLMRerank, PanelName, ParsedFile, Progress, Reflection, ReviewData, ReviewRowContext, ReviewSummary, Role, RowData, SessionConfig, SessionList, SignupStatus, User } from '@/types'

const BASE = '/api'

// The API's request limits (api/main.py).
const MAX_CONTEXT_CHARS = 20_000
const MAX_GRAPH_IDS = 200
const MAX_DOCUMENT_CUIS = 2000

// Counted in code points, as the server does, so no character is cut in half.
const clip = (text: string, max: number) =>
  text.length <= max ? text : Array.from(text).slice(0, max).join('')

const graphIds = (ids: string[], max: number) => [...new Set(ids)].slice(0, max)

/** A 422's `detail` is a list of field errors; every other error has a string. */
const errorText = (detail: unknown): string | undefined =>
  Array.isArray(detail)
    ? detail.map(d => `${(d.loc ?? []).slice(1).join('.')}: ${d.msg}`).join('; ')
    : (detail as string | undefined)

/** A failed API call; `status` lets callers tell a 401/403 from other failures. */
export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

let unauthorizedHandler: (() => void) | null = null

/** Register what happens when any call (other than sign-in itself) comes back 401. */
export const onUnauthorized = (handler: (() => void) | null) => {
  unauthorizedHandler = handler
}

async function req<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, options)
  if (!res.ok) {
    if (res.status === 401 && path !== '/auth/session') unauthorizedHandler?.()
    const body = await res.json().catch(() => ({}))
    throw new ApiError(res.status, errorText(body.detail) ?? body.error ?? `HTTP ${res.status}`)
  }
  return res.json()
}

// ── auth ────────────────────────────────────────────────────────────────────

export const sessionLogin = (idToken: string) =>
  req<User>('/auth/session', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id_token: idToken }),
  })

export const logout = () => req<{ ok: boolean }>('/auth/logout', { method: 'POST' })

export const me = () => req<User>('/auth/me')

// ── admin: users and invitations ─────────────────────────────────────────────

const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const listUsers = () => req<AdminUser[]>('/admin/users')

export const getSignup = () => req<SignupStatus>('/admin/signup')

export const patchUser = (id: number, changes: { role?: Role; active?: boolean }) =>
  req<AdminUser>(`/admin/users/${id}`, jsonInit('PATCH', changes))

export const setUserSessions = (id: number, sessionNames: string[]) =>
  req<AdminUser>(`/admin/users/${id}/sessions`, jsonInit('PUT', { session_names: sessionNames }))

export const listInvites = () => req<Invite[]>('/admin/invites')

export const createInvite = (body: { email: string; role: Role; session_names: string[] }) =>
  req<InviteCreated>('/admin/invites', jsonInit('POST', body))

export const revokeInvite = (id: number) =>
  req<{ ok: boolean }>(`/admin/invites/${id}/revoke`, { method: 'POST' })

// ── review (reviewer / admin) ────────────────────────────────────────────────

const sessionPath = (name: string) => `/sessions/${encodeURIComponent(name)}`

export const getReview = (name: string) => req<ReviewData>(`${sessionPath(name)}/review`)

export const getReviewSummary = (name: string) =>
  req<ReviewSummary>(`${sessionPath(name)}/review/summary`)

export const getReviewRow = (name: string, idx: number) =>
  req<ReviewRowContext>(`${sessionPath(name)}/review/rows/${idx}`)

export const getAgreement = (name: string) => req<AgreementData>(`${sessionPath(name)}/agreement`)

/**
 * `kb_values` must hold exactly the session's KB names. `version` is the row's version
 * on the screen the reviewer decided from; the server refuses (409) when it moved on.
 */
export const postAdjudication = (
  name: string,
  body: { row_idx: number; kb_values: Record<string, string>; note: string; version: string },
) => req<Adjudication>(`${sessionPath(name)}/adjudications`, jsonInit('POST', body))

/** Confirm the shared answer of agreed rows; the server says why it skipped any. */
export const postBulkAdjudications = (
  name: string,
  rows: { row_idx: number; version: string }[],
) => req<BulkResult>(`${sessionPath(name)}/adjudications/bulk`, jsonInit('POST', { rows }))

/** Download link for the reviewed set (cookie-authenticated, so a plain link works). */
export const finalExportUrl = (name: string) => `${BASE}${sessionPath(name)}/export?final=1`

// ── sessions ────────────────────────────────────────────────────────────────

export const getSessions = () => req<SessionList>('/sessions')

export const getInfo = () => req<AppInfo>('/info')

export const uploadContext = (sessionName: string, file: File) => {
  const fd = new FormData()
  fd.append('file', file)
  return req<{ files: number }>(`/sessions/${encodeURIComponent(sessionName)}/context`, {
    method: 'POST',
    body: fd,
  })
}

export const parseFile = (file: File): Promise<ParsedFile> => {
  const fd = new FormData()
  fd.append('file', file)
  return req('/sessions/parse-file', { method: 'POST', body: fd })
}


export const createSession = (body: {
  session_name: string
  annotator: string
  tmp_path: string
  original_filename: string
  delimiter: string
  label_column: string
  info_columns: string[]
  kbs: KBConfig[]
  context_folder?: string | null
  doc_id_col?: string | null
  span_col?: string | null
  auto_select_secs?: number
  enable_auto_select?: boolean
  score_tie_threshold?: number
  entity_type_col?: string | null
  enable_llm_rerank?: boolean
  llm_provider?: string
  llm_base_url?: string | null
  llm_model?: string
  llm_top_n?: number
  llm_prompt?: string | null
  llm_api_key?: string | null
  llm_cache_only?: boolean
  enable_graph?: boolean
  review_mode?: boolean
  review_spotcheck_rate?: number
  graph?: GraphConnection | null
  collect_feedback?: boolean
  debug_show_gold?: boolean
  gold_col?: string | null
}) =>
  req<{ session_name: string }>('/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })

export const getSession = (name: string) =>
  req<SessionConfig>(`/sessions/${name}`)

export const updateSession = (name: string, cfg: SessionConfig) =>
  req<{ ok: boolean }>(`/sessions/${name}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cfg),
  })

export const deleteSession = (name: string) =>
  req<{ ok: boolean }>(`/sessions/${name}`, { method: 'DELETE' })

export const autoAnnotate = (name: string) =>
  req<{ annotated: number; skipped: number; total: number }>(
    `/sessions/${name}/auto-annotate`,
    { method: 'POST' },
  )

// ── progress ─────────────────────────────────────────────────────────────────

export const getProgress = (name: string) =>
  req<Progress>(`/sessions/${name}/progress`)

// ── rows ──────────────────────────────────────────────────────────────────────

export const getRow = (name: string, idx: number) =>
  req<RowData>(`/sessions/${name}/rows/${idx}`)

// Raw signals for the pilot study. The server derives the method label and
// stamps the condition, so nothing here can mislabel an arm; ignored entirely
// for sessions with no study_condition set.
export type ShownCandidate = { id: string; score: number | null }

/** The list on screen, as the server stores it (it takes at most 200). */
export const shownList = (list: { id: string; score?: number | null }[]): ShownCandidate[] =>
  list.slice(0, 200).map(c => ({ id: c.id, score: c.score ?? null }))

export type RowProvenance = {
  elapsed_ms?: number
  selected_rank?: number | null
  top1_id?: string
  user_interacted?: boolean  // the selection was changed on this visit
  manual_entry?: boolean
  // what saved the row; the new view sends next, countdown or document_check
  trigger?: 'next' | 'prev' | 'countdown' | 'document_view' | 'document_check'
  candidates?: ShownCandidate[]   // [] = the search found nothing or failed
  search_ms?: number        // wait until the list arrived, part of elapsed_ms
  search_failed?: boolean
  away_ms?: number          // page hidden or out of focus, part of elapsed_ms
  document_view_ms?: number // document view open, part of elapsed_ms
  panels?: PanelName[]      // feedback sessions only; frozen on first save
  llm_id?: string           // the LLM pick shown on the row (C4); frozen on first save
  llm_confidence?: number
  // The id the screen pre-selected ('' = none). The new view always sends it, the old
  // view never does; without it the server records no suggestion and no AI pick.
  preselected_id?: string
  ai_status_shown?: AiStatusShown
}

/** `_ai_status`: the AI answer's state when the mention opened, or `ready_late`: not
 *  ready then, but shown on screen before the save (lib/provenance.ts aiStatusForSave). */
export type AiStatusShown = AiInfo['status'] | 'ready_late'

export const saveRow = (
  name: string,
  idx: number,
  annotations: Record<string, string>,
  llm_used?: string | null,
  provenance?: RowProvenance,
  // `auto: true` marks a script-written save (the Auto-annotate modal): the
  // decision log records it as `auto_annotate`, not as a human decision.
  // `fill_same_word` / `split` are sent only when true.
  opts?: { auto?: boolean; fill_same_word?: boolean; split?: boolean },
) =>
  req<{ ok: boolean; filled?: number[]; unchanged?: boolean }>(`/sessions/${name}/rows/${idx}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ annotations, llm_used, ...provenance, ...(opts?.auto ? { auto: true } : {}),
      ...(opts?.fill_same_word ? { fill_same_word: true } : {}),
      ...(opts?.split ? { split: true } : {}),
    }),
  })

// ── annotation flow v2: live model and document check ────────────────────────

export const askAi = (name: string, idx: number) =>
  req<{ asked: number[]; pending: number[] }>(`/sessions/${name}/documents/ask-ai`, jsonInit('POST', { idx }))

export const getDocumentCheck = (name: string, idx: number) =>
  req<DocumentCheck>(`/sessions/${name}/documents/check?idx=${idx}`)

export const postCheckEvent = (name: string, body: { idx: number; event: CheckEvent; row?: number; flagged?: number[] }) =>
  req<CheckRecord>(`/sessions/${name}/documents/check`, jsonInit('POST', body))

// ── per-decision feedback (Annotation Guide Sec. 8) ───────────────────────────

/** `ai` adds the 10th hint ("The AI suggestion and its explanation"). */
export const getFeedbackOptions = (ai: boolean) =>
  req<FeedbackOptions>(`/feedback/options${ai ? '?ai=true' : ''}`)

export const saveFeedback = (name: string, idx: number, hint: string, confidence: string) =>
  req<{ ok: boolean }>(`/sessions/${name}/rows/${idx}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ hint, confidence }),
  })

export const getReflection = (name: string) =>
  req<Reflection | null>(`/sessions/${name}/reflection`)

export const saveReflection = (name: string, ranking: string[], comment: string) =>
  req<Reflection>(`/sessions/${name}/reflection`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ranking, comment }),
  })

export const saveRowsBatch = (
  name: string,
  updates: { idx: number; annotations: Record<string, string>; llm_used?: string
             candidates?: ShownCandidate[] }[],
) =>
  req<{ ok: boolean; written: number }>(`/sessions/${name}/rows/batch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ updates }),
  })

// ── candidates ────────────────────────────────────────────────────────────────

// An empty list must not read as "no concept fits" when the search server is down.
const SEARCH_FAILED = 'The search server did not answer, so its candidates are missing. '
  + 'This does not mean that no concept fits.'

/** `error` is set when the search failed, so its list is missing rather than empty. */
export const getCandidates = (
  name: string,
  label: string,
  kb_name: string,
  enable_dense: boolean,
  enable_lexical: boolean,
  context?: string | null,
  row_idx?: number,
) =>
  req<{ dense_candidates: Candidate[]; lexical_candidates: Candidate[]; llm: LLMRerank | null
         error?: string | null; retrieval_errors?: { dense?: string | null } }>(
    `/sessions/${name}/candidates`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        label, kb_name, enable_dense, enable_lexical, row_idx,
        // long documents are trimmed (the re-ranker reads only the start anyway)
        context: context == null ? context : clip(context, MAX_CONTEXT_CHARS),
      }),
    },
  ).then(r => ({ dense: r.dense_candidates, lexical: r.lexical_candidates, llm: r.llm,
                 error: r.error ?? (r.retrieval_errors?.dense ? SEARCH_FAILED : null) }))

// ── entity lookup (manual id entry) ───────────────────────────────────────────

export type EntityLookup =
  | { found: true; id: string; label: string; aliases: string[]
      semantic_groups: string; semantic_types: string; definition: string }
  | { found: false; id: string; message: string }

export const lookupEntity = (name: string, kb: string, id: string) =>
  req<EntityLookup>(
    `/sessions/${name}/kb/${encodeURIComponent(kb)}/entity/${encodeURIComponent(id)}`,
  )

// ── LLM ───────────────────────────────────────────────────────────────────────

export const getDefaultPrompt = () =>
  req<{ prompt: string }>('/llm/default-prompt').then(r => r.prompt)

// ── graph (Neo4j) ─────────────────────────────────────────────────────────────

export const getCandidateGraph = (name: string, ids: string[]) =>
  req<GraphData>(`/sessions/${name}/graph/candidates`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ids: graphIds(ids, MAX_GRAPH_IDS) }),
  })

export const getDocumentGraph = (name: string, cuis: string[]) =>
  req<GraphData>(`/sessions/${name}/graph/document`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ cuis: graphIds(cuis, MAX_DOCUMENT_CUIS) }),
  })

export const getDocumentMentions = (name: string, idx: number) =>
  req<DocumentMentions>(`/sessions/${name}/documents/mentions?idx=${idx}`)

export const listDocuments = (name: string) =>
  req<{ documents: { doc_id: string; first_idx: number; mentions: number }[] }>(
    `/sessions/${name}/documents`,
  ).then(r => r.documents)

export const optimizeAllDocuments = (name: string, skipAnnotated = true) =>
  req<{
    enabled: boolean
    documents?: number
    mentions_written?: number
    edges_before?: number
    edges_after?: number
    error?: string
  }>(`/sessions/${name}/graph/optimize-all?skip_annotated=${skipAnnotated}`, { method: 'POST' })

export const optimizeDocument = (name: string, idx: number, kb_name: string) =>
  req<{
    selections: Record<string, string>
    edges_before: number
    edges_after: number
    changed: number
    kept_saved?: number      // saved annotations the server left untouched
    retrieved?: Record<string, ShownCandidate[]>   // study sessions: the lists it chose from
    enabled: boolean
    error?: string
  }>(`/sessions/${name}/graph/optimize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ idx, kb_name }),
  })

// ── KB test ───────────────────────────────────────────────────────────────────

export const testKB = (kb_config: KBConfig, label: string, sessionName?: string) =>
  req<{ ok: boolean; candidates?: Candidate[]; error?: string }>('/kb/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ kb_config, label, session_name: sessionName ?? null }),
  })

// ── Neo4j connection test ──────────────────────────────────────────────────────

export const testGraph = (graph: GraphConnection, sessionName?: string) =>
  req<{ ok: boolean; nodes?: number; error?: string }>('/graph/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ graph, session_name: sessionName ?? null }),
  })

// ── export & per-step snapshots ────────────────────────────────────────────────

export const exportCSV = (name: string, stage?: string) => {
  const q = stage ? `?stage=${encodeURIComponent(stage)}` : ''
  window.open(`${BASE}/sessions/${name}/export${q}`, '_blank')
}

// ── performance metrics ────────────────────────────────────────────────────────

export const getMetricsStatus = () => req<{ enabled: boolean }>('/metrics/status')

export const toggleMetrics = (enabled: boolean) =>
  req<{ enabled: boolean }>('/metrics/toggle', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  })

export const getMetricsInsights = (name: string) =>
  req<import('@/types').MetricsInsights>(`/sessions/${name}/metrics/insights`)

export const resetMetrics = (name: string) =>
  req<{ ok: boolean }>(`/sessions/${name}/metrics/reset`, { method: 'POST' })

export const getGraphStats = (name: string) =>
  req<import('@/types').GraphStats>(`/sessions/${name}/graph/stats`)

export const resetGraphStats = (name: string) =>
  req<{ ok: boolean }>(`/sessions/${name}/graph/stats/reset`, { method: 'POST' })

export const exportMetrics = (name: string) =>
  window.open(`${BASE}/sessions/${name}/metrics/export`, '_blank')

export const snapshotStage = (name: string, stage: string) =>
  req<{ ok: boolean; stage: string }>(`/sessions/${name}/snapshot?stage=${encodeURIComponent(stage)}`, {
    method: 'POST',
  })

export const listSnapshots = (name: string) =>
  req<{ stages: string[] }>(`/sessions/${name}/snapshots`).then(r => r.stages)

// ── a self-service owner's edit ──────────────────────────────────────────────

/** What an owner's save sends: only the fields the server accepts from a non-admin (the
 *  server clamps the body anyway, so nothing else is sent). */
export interface OwnSessionUpdate {
  label_column: string
  info_columns: string[]
  doc_id_col: string | null
  debug_show_gold: boolean
  gold_col: string | null
  kbs: KBConfig[]
  enable_llm_rerank: boolean
  llm_provider: string
  llm_base_url: string | null
  llm_model: string
  llm_api_key: string | null
  enable_graph: boolean
  graph: GraphConnection | null
}

export const updateOwnSession = (name: string, body: OwnSessionUpdate) =>
  req<{ ok: boolean }>(`/sessions/${name}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
