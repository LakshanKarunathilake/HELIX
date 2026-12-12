import { ApiError } from '@/api/client'
import { addressMessage } from '@/lib/connectionText'

export { testMessage } from '@/lib/connectionText'

/** The fields of the self-service form an error can be shown under. */
export type FieldKey =
  | 'name' | 'file' | 'labelColumn' | 'docIdColumn' | 'goldColumn' | 'context'
  | 'kbName' | 'kbAddress' | 'kbHeaders' | 'kbDetails'
  | 'graphAddress' | 'graphUser' | 'graphPassword' | 'graphSchema'
  | 'llmBaseUrl' | 'llmModel' | 'llmKey'

export type FieldErrors = Partial<Record<FieldKey, string>>

export interface FormErrors {
  fields: FieldErrors
  /** Messages that name no field (quota, rate limit, access, anything unexpected). */
  other: string[]
  /** Replaces the banner's first line (for failures that are not a save). */
  heading?: string
}

export const NO_ERRORS: FormErrors = { fields: {}, other: [] }
export const hasErrors = (e: FormErrors) => Object.keys(e.fields).length > 0 || e.other.length > 0

const GENERIC = 'Something went wrong. Try again.'
const OFFLINE = "Couldn't reach the server. Check your connection and try again."

/** Where a `loc: message` item from the API belongs. `loc` is `kbs[0].endpoint_url` (the
 *  save-time checks) or `kbs.0.endpoint_url` (a validation error). */
function place(loc: string, text: string): [FieldKey, string] | null {
  const l = loc.replace(/\[(\d+)\]/g, '.$1')
  if (/^kbs\.\d+\.endpoint_url$/.test(l)) return ['kbAddress', addressMessage('https', text)]
  if (/^kbs\.\d+\.headers$/.test(l)) return ['kbHeaders', text]
  if (/^kbs\.\d+\.name$/.test(l)) return ['kbName', text]
  if (/^kbs(\.\d+)?(\.|$)/.test(l)) return ['kbDetails', text]
  if (l === 'graph.uri') return ['graphAddress', addressMessage('neo4j', text)]
  if (l === 'graph.user') return ['graphUser', text]
  if (l === 'graph.password') return ['graphPassword', text]
  if (/^graph(\.|$)/.test(l)) return ['graphSchema', text]
  if (l === 'llm_base_url') return ['llmBaseUrl', addressMessage('https', text)]
  if (l === 'llm_model') return ['llmModel', text]
  if (l === 'llm_api_key') return ['llmKey', text]
  if (l === 'label_column') return ['labelColumn', text]
  if (l === 'doc_id_col') return ['docIdColumn', text]
  if (l === 'gold_col') return ['goldColumn', text]
  if (l === 'session_name') return ['name', text]
  return null
}

/** Whole messages the server sends without a field prefix, and the field each one names. */
const KNOWN: [RegExp, FieldKey][] = [
  [/^Add your API key/i, 'llmKey'],
  [/Base URL/i, 'llmBaseUrl'],
  [/^Enter a session name/i, 'name'],
  [/session named/i, 'name'],
  [/^session_name must contain/i, 'name'],
  [/^Add your own search server/i, 'kbAddress'],
  [/^Select an entity-label column/i, 'labelColumn'],
]

/** Map what a failed save (400/403/409/413/429) said onto the fields it names. `where` is where
 *  the call came from: an upload's size error belongs under the file, a context zip's under the zip. */
export function mapSaveError(err: unknown, where: 'save' | 'file' | 'context' = 'save'): FormErrors {
  const out: FormErrors = { fields: {}, other: [] }
  if (!(err instanceof ApiError)) {
    // A failed fetch (offline, server down): never show the raw exception text.
    out.other.push(OFFLINE)
    return out
  }
  if (err.status >= 500) { out.other.push(GENERIC); return out }
  if (where !== 'save') {
    // Everything an upload says is about that upload.
    out.fields[where === 'file' ? 'file' : 'context'] = err.message
    return out
  }
  if (err.status === 429 || err.status === 403 || err.status === 404) {
    out.other.push(err.message)
    return out
  }
  // Several validation errors arrive as `loc: text; loc: text`; a text may hold "; " itself
  // (for example "...for your session; use https"), so only split where another `loc: ` starts.
  for (const item of err.message.split(/; (?=[A-Za-z_][\w.[\]]*: )/)) {
    const m = /^([A-Za-z_][\w.[\]]*): (.+)$/.exec(item)
    const placed = m ? place(m[1], m[2]) : null
    if (placed) { out.fields[placed[0]] ??= placed[1]; continue }
    const known = KNOWN.find(([re]) => re.test(item))
    if (known) { out.fields[known[1]] ??= item; continue }
    out.other.push(item)
  }
  return out
}
