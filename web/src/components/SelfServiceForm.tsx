import { useEffect, useRef } from 'react'
import type { ChangeEvent, ReactNode, RefObject } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight, CheckCircle2, FlaskConical, Loader2, Trash2, Upload, XCircle,
} from 'lucide-react'
import type { GraphConnection, KBConfig, ParsedFile, SelfServiceLimits } from '@/types'
import type { FieldKey, FormErrors } from '@/lib/formErrors'
import { hasErrors } from '@/lib/formErrors'

export interface TestState { ok: boolean; msg: string }

/** Everything the reduced form shows and does. The state lives in `Configure` (the same
 *  state the admin form uses); this component only draws it. */
export interface SelfServiceFormProps {
  isEdit: boolean
  title: string
  limits: SelfServiceLimits | null
  errors: FormErrors

  name: string
  onName: (v: string) => void
  parsed: ParsedFile | null
  uploading: boolean
  fileRef: RefObject<HTMLInputElement>
  onFile: (e: ChangeEvent<HTMLInputElement>) => void
  columns: string[]
  labelCol: string
  onLabelCol: (v: string) => void
  docIdCol: string
  onDocIdCol: (v: string) => void
  infoCols: string[]
  onInfoCols: (v: string[]) => void
  debugShowGold: boolean
  onDebugShowGold: (v: boolean) => void
  goldCol: string
  onGoldCol: (v: string) => void
  contextZip: File | null
  onContextZip: (f: File | null) => void
  contextMsg: string

  kb: KBConfig
  onKb: (patch: Partial<KBConfig>) => void

  enableGraph: boolean
  onEnableGraph: (v: boolean) => void
  graph: GraphConnection
  onGraph: (patch: Partial<GraphConnection>) => void

  enableLlm: boolean
  onEnableLlm: (v: boolean) => void
  llmProvider: string
  onLlmProvider: (v: string) => void
  llmBaseUrl: string
  onLlmBaseUrl: (v: string) => void
  llmModel: string
  onLlmModel: (v: string) => void
  llmApiKey: string
  onLlmApiKey: (v: string) => void
  llmApiKeySet: boolean

  tests: { kb?: TestState; graph?: TestState }
  testNotice: string
  testing: boolean
  onTest: () => void
  saving: boolean
  onSave: () => void
  deleting: boolean
  onDelete: () => void
}

const KEY_NOTICE = 'Your key and password are stored on this server and used only for your sessions.'

function Section({ n, title, children }: { n: number; title: string; children: ReactNode }) {
  return (
    <div className="card p-4 sm:p-6 space-y-4">
      <h2 className="font-semibold text-gray-900 flex items-center gap-2">
        <span className="w-6 h-6 rounded-full bg-brand-50 text-brand-700 text-xs font-bold flex items-center justify-center">{n}</span>
        {title}
      </h2>
      {children}
    </div>
  )
}

const HelpLink = ({ guide, children }: { guide: string; children: ReactNode }) => (
  // A new tab: the form keeps what has been typed.
  <Link to={`/help/${guide}`} target="_blank" rel="noopener noreferrer"
        className="text-sm text-brand-600 hover:underline">
    {children}
  </Link>
)

const unique = (xs: string[]) => [...new Set(xs.filter(Boolean))]

export function SelfServiceForm(p: SelfServiceFormProps) {
  const { errors, kb, graph: g, limits } = p
  const fieldError = (k: FieldKey) =>
    errors.fields[k] ? <p className="text-xs text-red-600 mt-1" role="alert">{errors.fields[k]}</p> : null
  const bad = (k: FieldKey) => (errors.fields[k] ? 'border-red-400' : '')

  // Bring the banner into view when a save fails: its items are above the buttons.
  const banner = useRef<HTMLDivElement>(null)
  useEffect(() => { if (hasErrors(errors)) banner.current?.scrollIntoView({ block: 'nearest' }) }, [errors])

  const verb = p.isEdit ? 'save' : 'create'
  const fieldCount = Object.keys(errors.fields).length
  const columnOptions = unique([...p.columns, p.labelCol])
  const docIdOptions = unique([...p.columns, p.docIdCol])
  const infoOptions = (p.columns.length ? p.columns : p.infoCols)
    .filter(c => c !== p.labelCol && c !== p.goldCol)
  const goldOptions = unique(p.columns).filter(c => c !== p.labelCol)

  const testResult = (t?: TestState) => t && (
    <p className={`text-xs mt-1 flex items-center gap-1 ${t.ok ? 'text-green-600' : 'text-red-600'}`}
       role={t.ok ? 'status' : 'alert'}>
      {t.ok ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> : <XCircle className="w-3.5 h-3.5 shrink-0" />}
      {t.msg}
    </p>
  )

  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-10 space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">{p.title}</h1>
        <p className="text-gray-500 mt-1 text-sm">
          Your data, your search server, and optionally your own graph and LLM.
        </p>
      </div>

      {/* ── 1 Data ────────────────────────────────────────────────────── */}
      <Section n={1} title="Data">
        <div>
          <label className="label" htmlFor="ss-name">Session name</label>
          <input
            id="ss-name"
            className={`input ${bad('name')}`}
            placeholder="my-notes"
            value={p.name}
            onChange={e => p.onName(e.target.value)}
            disabled={p.isEdit}
            aria-invalid={!!errors.fields.name}
          />
          {fieldError('name')}
        </div>

        <div>
          {!p.isEdit && (
            <>
              <input ref={p.fileRef} type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={p.onFile} />
              <button
                type="button"
                className={`btn-secondary w-full py-6 border-dashed flex-col gap-1 ${bad('file')}`}
                onClick={() => p.fileRef.current?.click()}
                disabled={p.uploading}
              >
                {p.uploading
                  ? <><Loader2 className="w-5 h-5 animate-spin" /> Reading…</>
                  : <><Upload className="w-5 h-5" /> Click to upload a CSV or TSV</>}
                {limits && (
                  <span className="text-xs font-normal text-gray-500">
                    Max {limits.max_upload_mb} MB and {limits.max_rows.toLocaleString()} rows
                  </span>
                )}
              </button>
            </>
          )}
          {p.parsed && (
            <p className="mt-2 text-sm text-gray-600">
              <span className="font-medium">{p.parsed.filename}</span>
              {p.parsed.total_rows > 0 && (
                <span className="text-gray-400"> · {p.parsed.total_rows} rows</span>
              )}
            </p>
          )}
          {fieldError('file')}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="label" htmlFor="ss-label-col">Label column</label>
            <select id="ss-label-col" className={`select ${bad('labelColumn')}`} value={p.labelCol}
                    onChange={e => p.onLabelCol(e.target.value)} aria-invalid={!!errors.fields.labelColumn}>
              {columnOptions.length === 0 && <option value="">Upload a file first</option>}
              {columnOptions.map(c => <option key={c}>{c}</option>)}
            </select>
            {fieldError('labelColumn')}
          </div>
          <div>
            <label className="label" htmlFor="ss-doc-col">
              Document id column
              <span className="ml-1 text-gray-400 font-normal">optional</span>
            </label>
            <select id="ss-doc-col" className={`select ${bad('docIdColumn')}`} value={p.docIdCol}
                    onChange={e => p.onDocIdCol(e.target.value)} aria-invalid={!!errors.fields.docIdColumn}>
              <option value="">— none —</option>
              {docIdOptions.map(c => <option key={c}>{c}</option>)}
            </select>
            {fieldError('docIdColumn')}
          </div>
        </div>

        {infoOptions.length > 0 && (
          <div>
            <span className="label">Other columns to show while annotating</span>
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              {infoOptions.map(c => (
                <label key={c} className="flex items-center gap-1.5 cursor-pointer text-sm text-gray-700">
                  <input
                    type="checkbox"
                    checked={p.infoCols.includes(c)}
                    onChange={e => p.onInfoCols(e.target.checked
                      ? [...p.infoCols, c] : p.infoCols.filter(x => x !== c))}
                  />
                  {c}
                </label>
              ))}
            </div>
          </div>
        )}

        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3">
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={p.debugShowGold}
              onChange={e => p.onDebugShowGold(e.target.checked)}
            />
            <span className="text-xs font-bold text-red-700 uppercase tracking-wide">
              Show the gold answer while annotating
            </span>
          </label>
          <p className="text-xs text-red-600 mt-1">
            For checking your own system: each row shows the correct concept id(s) from a column of
            your file, and whether your search server found them. Several ids go in one cell,
            separated by <code className="bg-red-100 rounded px-1">|</code>. Don't use those
            annotations as unbiased results.
          </p>
          {(p.debugShowGold || p.goldCol) && (
            <div className="mt-2">
              <label className="label" htmlFor="ss-gold-col">Gold column</label>
              <input
                id="ss-gold-col"
                className={`input max-w-xs ${bad('goldColumn')}`}
                list="ss-gold-options"
                placeholder="gold"
                value={p.goldCol}
                onChange={e => p.onGoldCol(e.target.value)}
                aria-invalid={!!errors.fields.goldColumn}
              />
              <datalist id="ss-gold-options">
                {goldOptions.map(c => <option key={c} value={c} />)}
              </datalist>
              {fieldError('goldColumn')}
            </div>
          )}
        </div>

        <div>
          <label className="label" htmlFor="ss-context">
            Context documents (zip)
            <span className="ml-1 text-gray-400 font-normal">
              optional{limits ? ` · max ${limits.max_context_mb} MB` : ''}
            </span>
          </label>
          <input
            id="ss-context"
            type="file"
            accept=".zip,application/zip"
            className="text-sm"
            onChange={e => p.onContextZip(e.target.files?.[0] ?? null)}
          />
          <p className="text-xs text-gray-400 mt-1">
            One <code className="bg-gray-100 rounded px-1">.txt</code> file per document, named by
            its id (for example <code className="bg-gray-100 rounded px-1">25823274.txt</code>), and
            the document id column above matches those names.
          </p>
          {p.contextMsg && <p className="text-xs text-green-700 mt-1">{p.contextMsg}</p>}
          {fieldError('context')}
        </div>
      </Section>

      {/* ── 2 Search server ───────────────────────────────────────────── */}
      <Section n={2} title="Your search server">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label className="label" htmlFor="ss-kb-name">Name</label>
            <input id="ss-kb-name" className={`input ${bad('kbName')}`} placeholder="MeSH" value={kb.name}
                   onChange={e => p.onKb({ name: e.target.value })} aria-invalid={!!errors.fields.kbName} />
            {fieldError('kbName')}
          </div>
          <div className="sm:col-span-2">
            <label className="label" htmlFor="ss-kb-url">Address</label>
            <input id="ss-kb-url" className={`input font-mono text-sm ${bad('kbAddress')}`}
                   placeholder="https://kb.example.com/query" value={kb.endpoint_url}
                   onChange={e => p.onKb({ endpoint_url: e.target.value })}
                   aria-invalid={!!errors.fields.kbAddress} />
            {fieldError('kbAddress')}
            {testResult(p.tests.kb)}
          </div>
        </div>
        <div>
          <label className="label" htmlFor="ss-kb-headers">
            Authorization header
            <span className="ml-1 text-gray-400 font-normal">sent with every request to your server</span>
          </label>
          <input
            id="ss-kb-headers"
            className={`input font-mono text-sm ${bad('kbHeaders')}`}
            type="password"
            autoComplete="off"
            placeholder={kb.headers_set ? 'stored — leave blank to keep' : '{"Authorization": "Bearer <your token>"}'}
            value={kb.headers}
            onChange={e => p.onKb({ headers: e.target.value })}
            aria-invalid={!!errors.fields.kbHeaders}
          />
          {fieldError('kbHeaders')}
        </div>
        <details>
          <summary className="text-xs font-semibold text-gray-500 cursor-pointer">
            How your server answers (the defaults match the setup guide)
          </summary>
          <div className="space-y-3 mt-3">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="label">Method</label>
                <select className="select" value={kb.method}
                        onChange={e => p.onKb({ method: e.target.value as 'GET' | 'POST' })}>
                  <option>POST</option><option>GET</option>
                </select>
              </div>
              <div>
                <label className="label">top_k</label>
                <input className="input" type="number" min={1} max={100} value={kb.top_k}
                       onChange={e => p.onKb({ top_k: +e.target.value })} />
              </div>
              <div>
                <label className="label">response_path</label>
                <input className="input" value={kb.response_path}
                       onChange={e => p.onKb({ response_path: e.target.value })} />
              </div>
            </div>
            <div>
              <label className="label">request_template</label>
              <input className="input font-mono text-xs" value={kb.request_template}
                     onChange={e => p.onKb({ request_template: e.target.value })} />
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {(['id_field', 'label_field', 'score_field'] as const).map(f => (
                <div key={f}>
                  <label className="label">{f}</label>
                  <input className="input" value={kb[f]} onChange={e => p.onKb({ [f]: e.target.value })} />
                </div>
              ))}
            </div>
            <div className="flex items-center gap-6 max-sm:flex-wrap max-sm:gap-x-4 max-sm:gap-y-2">
              <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-700">
                <input type="checkbox" checked={kb.enable_dense ?? true}
                       onChange={e => p.onKb({ enable_dense: e.target.checked })} />
                Dense (FAISS)
              </label>
              <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-700">
                <input type="checkbox" checked={kb.enable_lexical ?? false}
                       onChange={e => p.onKb({ enable_lexical: e.target.checked })} />
                Lexical (BM25 + n-gram)
              </label>
              <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-700">
                <input type="checkbox" checked={kb.search_in_type ?? false}
                       onChange={e => p.onKb({ search_in_type: e.target.checked })} />
                Search inside the entity type
              </label>
              <label className="flex items-center gap-2 cursor-pointer text-sm text-gray-700">
                <input type="checkbox" checked={kb.expand_abbreviations ?? false}
                       onChange={e => p.onKb({ expand_abbreviations: e.target.checked })} />
                Expand abbreviations
              </label>
            </div>
          </div>
        </details>
        {fieldError('kbDetails')}
        <HelpLink guide="search-server">How to set up a search server</HelpLink>
      </Section>

      {/* ── 3 Graph ───────────────────────────────────────────────────── */}
      <Section n={3} title="Your graph (optional)">
        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={p.enableGraph} onChange={e => p.onEnableGraph(e.target.checked)} />
          <span className="text-sm text-gray-700">Show how candidates connect, from my Neo4j graph</span>
        </label>
        <div className={`space-y-3 ${p.enableGraph ? '' : 'opacity-40 pointer-events-none'}`}>
          <div>
            <label className="label" htmlFor="ss-graph-uri">Address</label>
            <input id="ss-graph-uri" className={`input font-mono text-sm ${bad('graphAddress')}`}
                   placeholder="neo4j+s://host:7687" value={g.uri}
                   onChange={e => p.onGraph({ uri: e.target.value })}
                   aria-invalid={!!errors.fields.graphAddress} />
            {fieldError('graphAddress')}
            {testResult(p.tests.graph)}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="label" htmlFor="ss-graph-user">User</label>
              <input id="ss-graph-user" className={`input ${bad('graphUser')}`} value={g.user}
                     onChange={e => p.onGraph({ user: e.target.value })} />
              {fieldError('graphUser')}
            </div>
            <div>
              <label className="label" htmlFor="ss-graph-pw">Password</label>
              <input id="ss-graph-pw" className={`input ${bad('graphPassword')}`} type="password"
                     autoComplete="new-password" value={g.password}
                     placeholder={g.password_set ? 'stored — leave blank to keep' : ''}
                     onChange={e => p.onGraph({ password: e.target.value })} />
              {fieldError('graphPassword')}
            </div>
          </div>
          <details>
            <summary className="text-xs font-semibold text-gray-500 cursor-pointer">
              Database and schema (the defaults match the setup guide)
            </summary>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-2">
              <div className="sm:col-span-2">
                <label className="label">Database (optional)</label>
                <input className="input" value={g.database ?? ''}
                       onChange={e => p.onGraph({ database: e.target.value || null })} />
              </div>
              {([
                ['node_label', 'Node label'], ['id_prop', 'ID property'],
                ['rel_type', 'Relationship type'], ['rel_prop', 'Relation property'],
                ['name_prop', 'Name property'],
              ] as const).map(([k, label]) => (
                <div key={k}>
                  <label className="label">{label}</label>
                  <input className="input" value={g[k]} onChange={e => p.onGraph({ [k]: e.target.value })} />
                </div>
              ))}
            </div>
          </details>
          {fieldError('graphSchema')}
        </div>
        <p className="text-xs text-gray-500">{KEY_NOTICE}</p>
        <HelpLink guide="neo4j">How to set up a graph</HelpLink>
      </Section>

      {/* ── 4 LLM ─────────────────────────────────────────────────────── */}
      <Section n={4} title="Your LLM re-ranking (optional)">
        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={p.enableLlm} onChange={e => p.onEnableLlm(e.target.checked)} />
          <span className="text-sm text-gray-700">Let a language model pick the best candidate</span>
        </label>
        <div className={`space-y-3 ${p.enableLlm ? '' : 'opacity-40 pointer-events-none'}`}>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="label" htmlFor="ss-llm-provider">Provider</label>
              <select id="ss-llm-provider" className="select" value={p.llmProvider}
                      onChange={e => p.onLlmProvider(e.target.value)}>
                <option value="anthropic">Anthropic (Claude)</option>
                <option value="openai">OpenAI-compatible (OpenAI / Gemini / other)</option>
              </select>
            </div>
            <div>
              <label className="label" htmlFor="ss-llm-model">Model</label>
              <input id="ss-llm-model" className={`input font-mono text-sm ${bad('llmModel')}`} value={p.llmModel}
                     onChange={e => p.onLlmModel(e.target.value)}
                     placeholder={p.llmProvider === 'anthropic' ? 'claude-haiku-4-5' : 'gpt-4o-mini'} />
              {fieldError('llmModel')}
            </div>
          </div>
          {p.llmProvider === 'openai' && (
            <div>
              <label className="label" htmlFor="ss-llm-url">
                Base URL
                <span className="ml-1 text-gray-400 font-normal">required; for OpenAI use https://api.openai.com/v1</span>
              </label>
              <input id="ss-llm-url" className={`input font-mono text-sm ${bad('llmBaseUrl')}`}
                     value={p.llmBaseUrl} onChange={e => p.onLlmBaseUrl(e.target.value)}
                     placeholder="https://api.openai.com/v1" aria-invalid={!!errors.fields.llmBaseUrl} />
              {fieldError('llmBaseUrl')}
            </div>
          )}
          <div>
            <label className="label" htmlFor="ss-llm-key">API key</label>
            <input id="ss-llm-key" className={`input font-mono ${bad('llmKey')}`} type="password"
                   autoComplete="off" value={p.llmApiKey} onChange={e => p.onLlmApiKey(e.target.value)}
                   placeholder={p.llmApiKeySet ? '•••••••• (a key is stored — leave blank to keep it)' : ''}
                   aria-invalid={!!errors.fields.llmKey} />
            {fieldError('llmKey')}
          </div>
        </div>
        <p className="text-xs text-gray-500">{KEY_NOTICE}</p>
      </Section>

      {/* ── errors + buttons ──────────────────────────────────────────── */}
      <div ref={banner}>
        {hasErrors(errors) && (
          <div className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-4 py-3 space-y-1" role="alert">
            <p className="flex items-center gap-2 font-medium">
              <XCircle className="w-4 h-4 shrink-0" />
              {errors.heading ?? (fieldCount > 0
                ? `Couldn't ${verb} the session. Fix the items below.`
                : `Couldn't ${verb} the session.`)}
            </p>
            {errors.other.map((m, i) => <p key={i} className="pl-6">{m}</p>)}
          </div>
        )}
      </div>
      {p.testNotice && (
        <p className="text-sm text-red-600 flex items-center gap-2" role="alert">
          <XCircle className="w-4 h-4 shrink-0" /> {p.testNotice}
        </p>
      )}
      <div className="flex justify-between items-center pb-10 max-md:flex-col-reverse max-md:items-stretch max-md:gap-2 max-md:[&_button]:justify-center">
        {p.isEdit ? (
          <button
            type="button"
            className="btn-secondary px-6 py-2.5 text-red-600 border-red-200 hover:bg-red-50"
            onClick={p.onDelete}
            disabled={p.deleting || p.saving}
          >
            {p.deleting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Trash2 className="w-4 h-4" />}
            Delete session
          </button>
        ) : <span />}
        <div className="flex gap-3 max-md:flex-col">
          <button
            type="button"
            className="btn-secondary px-6 py-2.5"
            onClick={p.onTest}
            disabled={p.testing || p.saving || !(kb.endpoint_url.trim() || (p.enableGraph && g.uri.trim()))}
          >
            {p.testing ? <Loader2 className="w-4 h-4 animate-spin" /> : <FlaskConical className="w-4 h-4" />}
            Test connections
          </button>
          <button type="button" className="btn-primary px-8 py-2.5" onClick={p.onSave} disabled={p.saving || p.deleting}>
            {p.saving ? <Loader2 className="w-4 h-4 animate-spin" /> : <ArrowRight className="w-4 h-4" />}
            {p.isEdit ? 'Save' : 'Create session'}
          </button>
        </div>
      </div>
    </div>
  )
}
