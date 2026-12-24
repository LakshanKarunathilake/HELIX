import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate, useParams } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Upload, Plus, Trash2, ChevronDown, ChevronUp,
  FlaskConical, CheckCircle2, XCircle, Loader2, ArrowRight, Zap,
} from 'lucide-react'
import * as api from '@/api/client'
import { useAuth } from '@/hooks/useAuth'
import type { Candidate, GraphConnection, KBConfig, ParsedFile, SelfServiceLimits, SessionConfig } from '@/types'
import { DEFAULT_GRAPH, DEFAULT_KB } from '@/types'
import { CandidateCard } from '@/components/CandidateCard'
import { AutoAnnotateModal } from '@/components/AutoAnnotateModal'
import { MetricsModal } from '@/components/MetricsModal'
import { GraphStatsModal } from '@/components/GraphStatsModal'
import { Activity, Share2 } from 'lucide-react'
import { SelfServiceForm } from '@/components/SelfServiceForm'
import type { TestState } from '@/components/SelfServiceForm'
import { NO_ERRORS, mapSaveError, testMessage } from '@/lib/formErrors'
import type { FieldErrors, FormErrors } from '@/lib/formErrors'

/** A self-service session is stored as `u<owner id>-<name>`; its owner sees the name they typed. */
const ownName = (name: string) => name.replace(/^u\d+-/, '')

export function Configure() {
  const { sessionName } = useParams<{ sessionName?: string }>()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const { auth, user, isAdmin } = useAuth()
  const isEdit = Boolean(sessionName)
  // Anyone who is not an admin gets the reduced form (data, their own search server, graph
  // and LLM). Same state as the admin form below; only what is drawn and sent differs.
  const selfService = !isAdmin
  const location = useLocation()

  // ── base fields ─────────────────────────────────────────────────────────
  const [name, setName] = useState('')
  const [annotator, setAnnotator] = useState('')
  const [parsed, setParsed] = useState<ParsedFile | null>(null)
  const [labelCol, setLabelCol] = useState('')
  const [infoCols, setInfoCols] = useState<string[]>([])
  // A self-service form starts with no address (the admin default points at this machine).
  const [kbs, setKbs] = useState<KBConfig[]>(
    [selfService ? { ...DEFAULT_KB, endpoint_url: '', headers: '' } : { ...DEFAULT_KB }])
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [showAutoModal, setShowAutoModal] = useState(false)
  const [showMetrics, setShowMetrics] = useState(false)
  const [showGraphStats, setShowGraphStats] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  // context folder
  const [contextFolder, setContextFolder] = useState('')
  const [hosted, setHosted] = useState(false)
  const [contextZip, setContextZip] = useState<File | null>(null)
  const [contextMsg, setContextMsg] = useState('')
  const [docIdCol, setDocIdCol] = useState('')
  const [spanCol, setSpanCol] = useState('')
  // auto-select
  const [autoSelectSecs, setAutoSelectSecs] = useState(5)
  const [scoreTieThreshold, setScoreTieThreshold] = useState(0.02)
  const [entityTypeCol, setEntityTypeCol] = useState('')
  // LLM re-ranking
  const [enableLlmRerank, setEnableLlmRerank] = useState(false)
  const [llmProvider, setLlmProvider] = useState('anthropic')
  const [llmBaseUrl, setLlmBaseUrl] = useState('')
  const [llmModel, setLlmModel] = useState('claude-haiku-4-5')
  const [llmTopN, setLlmTopN] = useState(10)
  const [llmPrompt, setLlmPrompt] = useState('')
  const [llmApiKey, setLlmApiKey] = useState('')
  const [llmApiKeySet, setLlmApiKeySet] = useState(false)
  const [llmCacheOnly, setLlmCacheOnly] = useState(false)
  const [defaultPrompt, setDefaultPrompt] = useState('')
  // Neo4j graph
  const [enableGraph, setEnableGraph] = useState(false)
  const [graph, setGraph] = useState<GraphConnection | null>(null)
  const [graphTesting, setGraphTesting] = useState(false)
  const [graphTest, setGraphTest] = useState<{ ok: boolean; nodes?: number; error?: string } | null>(null)
  const [collectFeedback, setCollectFeedback] = useState(false)
  // Mode C: the AI pre-annotates; the human works a review queue.
  const [reviewMode, setReviewMode] = useState(false)
  const [spotcheckPct, setSpotcheckPct] = useState(10)   // stored as a fraction
  const [debugShowGold, setDebugShowGold] = useState(false)
  const [goldCol, setGoldCol] = useState('')
  // reduced (self-service) form only
  const [limits, setLimits] = useState<SelfServiceLimits | null>(null)
  const [formErrors, setFormErrors] = useState<FormErrors>(NO_ERRORS)
  const [tests, setTests] = useState<{ kb?: TestState; graph?: TestState }>({})
  const [testing, setTesting] = useState(false)
  const [testNotice, setTestNotice] = useState('')

  // A session was created but its context zip was refused: handleSaveSelfService sends the
  // owner to the new session's page with what the server said.
  useEffect(() => {
    const msg = (location.state as { contextError?: string } | null)?.contextError
    if (msg) {
      setFormErrors({
        fields: { context: `Your session was created, but the context zip was not added. ${msg}` },
        other: [],
      })
    }
  }, [location.key])   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    api.getDefaultPrompt().then(setDefaultPrompt).catch(() => {})
  }, [])

  // load existing session
  const { data: existingCfg } = useQuery({
    queryKey: ['session', sessionName],
    queryFn: () => api.getSession(sessionName!),
    enabled: isEdit,
  })

  // A non-admin may configure only the sessions they own: a shared or admin-made
  // session (which they can open, but not edit or delete) sends them home.
  const { data: sessionsList } = useQuery({
    queryKey: ['sessions'],
    queryFn: api.getSessions,
    enabled: isEdit && auth && !isAdmin,
  })
  useEffect(() => {
    if (!isEdit || !auth || isAdmin || !sessionsList) return
    if (!(sessionsList.owned ?? []).includes(sessionName!)) navigate('/', { replace: true })
  }, [isEdit, auth, isAdmin, sessionsList, sessionName, navigate])

  useEffect(() => {
    if (!existingCfg) return
    setName(existingCfg.session_name)
    setAnnotator(existingCfg.annotator)
    setLabelCol(existingCfg.label_column)
    setInfoCols(existingCfg.info_columns)
    setKbs(existingCfg.kbs.length ? existingCfg.kbs : [{ ...DEFAULT_KB }])
    setParsed({
      filename: existingCfg.input_path.split('/').pop() ?? '',
      delimiter: existingCfg.delimiter,
      columns: [],
      preview: [],
      total_rows: 0,
      tmp_path: '',
    })
    if (existingCfg.context_folder) setContextFolder(existingCfg.context_folder)
    if (existingCfg.doc_id_col) setDocIdCol(existingCfg.doc_id_col)
    if (existingCfg.span_col) setSpanCol(existingCfg.span_col)
    if (existingCfg.auto_select_secs != null) setAutoSelectSecs(existingCfg.auto_select_secs)
    if (existingCfg.debug_show_gold != null) setDebugShowGold(existingCfg.debug_show_gold)
    if (existingCfg.gold_col) setGoldCol(existingCfg.gold_col)
    if (existingCfg.collect_feedback != null) setCollectFeedback(existingCfg.collect_feedback)
    if (existingCfg.score_tie_threshold != null) setScoreTieThreshold(existingCfg.score_tie_threshold)
    if (existingCfg.entity_type_col) setEntityTypeCol(existingCfg.entity_type_col)
    if (existingCfg.enable_llm_rerank != null) setEnableLlmRerank(existingCfg.enable_llm_rerank)
    if (existingCfg.llm_provider) setLlmProvider(existingCfg.llm_provider)
    if (existingCfg.llm_base_url) setLlmBaseUrl(existingCfg.llm_base_url)
    if (existingCfg.llm_model) setLlmModel(existingCfg.llm_model)
    if (existingCfg.llm_top_n != null) setLlmTopN(existingCfg.llm_top_n)
    if (existingCfg.llm_prompt) setLlmPrompt(existingCfg.llm_prompt)
    setLlmApiKeySet(!!existingCfg.llm_api_key_set)
    if (existingCfg.llm_cache_only != null) setLlmCacheOnly(existingCfg.llm_cache_only)
    if (existingCfg.enable_graph != null) setEnableGraph(existingCfg.enable_graph)
    if (existingCfg.review_mode != null) setReviewMode(existingCfg.review_mode)
    if (existingCfg.review_spotcheck_rate != null)
      setSpotcheckPct(Math.round(existingCfg.review_spotcheck_rate * 1000) / 10)
    if (existingCfg.graph) setGraph({ ...DEFAULT_GRAPH, ...existingCfg.graph })
  }, [existingCfg])

  const g: GraphConnection = graph ?? DEFAULT_GRAPH
  const setG = (patch: Partial<GraphConnection>) => setGraph({ ...g, ...patch })
  const csv = (v: string) => v.split(',').map(x => x.trim()).filter(Boolean)

  async function handleTestGraph() {
    setGraphTesting(true)
    setGraphTest(null)
    try {
      setGraphTest(await api.testGraph(stripGraphFlags(g), isEdit ? sessionName : undefined))
    } catch (err: any) {
      setGraphTest({ ok: false, error: err.message })
    } finally {
      setGraphTesting(false)
    }
  }

  // ── file upload ──────────────────────────────────────────────────────────
  const [uploading, setUploading] = useState(false)
  async function handleFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    if (selfService && limits && file.size > limits.max_upload_mb * 1024 * 1024) {
      // the same words the server uses, without sending the file first
      setFormErrors({ fields: { file: `That file is over ${limits.max_upload_mb} MB. ` +
        "Split it or remove columns you don't need." }, other: [] })
      e.target.value = ''
      return
    }
    setUploading(true)
    try {
      const result = await api.parseFile(file)
      setParsed(result)
      setLabelCol(result.columns[0] ?? '')
      setInfoCols([])
      if (selfService) setFormErrors(NO_ERRORS)
    } catch (err: any) {
      if (selfService) setFormErrors(mapSaveError(err, 'file'))
      else setError(err.message)
    } finally {
      setUploading(false)
    }
  }

  useEffect(() => {
    api.getInfo().then(i => { setHosted(i.hosted); setLimits(i.limits ?? null) }).catch(() => {})
  }, [])

  // ── KB helpers ───────────────────────────────────────────────────────────
  const updateKB = (i: number, patch: Partial<KBConfig>) =>
    setKbs(prev => prev.map((k, idx) => (idx === i ? { ...k, ...patch } : k)))
  const removeKB = (i: number) => setKbs(prev => prev.filter((_, idx) => idx !== i))
  const addKB = () => setKbs(prev => [...prev, { ...DEFAULT_KB }])

  // ── save ─────────────────────────────────────────────────────────────────
  async function handleSave() {
    if (selfService) return handleSaveSelfService()
    setError('')
    if (!name.trim()) { setError('Session name is required'); return }
    if (!auth && !annotator.trim()) { setError('Annotator name is required'); return }
    if (!labelCol) { setError('Select an entity-label column'); return }
    if (!kbs.length) { setError('Add at least one KB'); return }
    if (!parsed?.tmp_path && !isEdit) { setError('Upload a CSV/TSV file'); return }

    setSaving(true)
    try {
      if (isEdit && existingCfg) {
        const updated: SessionConfig = {
          ...existingCfg,
          annotator,
          label_column: labelCol,
          info_columns: infoCols,
          kbs: kbs.map(stripKbFlags),
          context_folder: contextFolder.trim() || null,
          doc_id_col: docIdCol || null,
          span_col: spanCol || null,
          auto_select_secs: autoSelectSecs,
          score_tie_threshold: scoreTieThreshold,
          entity_type_col: entityTypeCol || null,
          enable_llm_rerank: enableLlmRerank,
          llm_provider: llmProvider,
          llm_base_url: llmBaseUrl.trim() || null,
          llm_model: llmModel,
          llm_top_n: llmTopN,
          llm_prompt: llmPrompt.trim() || null,
          llm_api_key: llmApiKey || null,   // blank = keep existing (server-side)
          llm_cache_only: llmCacheOnly,
          enable_graph: enableGraph,
          graph: graph?.uri?.trim() ? stripGraphFlags(graph) : null,
          collect_feedback: collectFeedback,
          review_mode: reviewMode,
          review_spotcheck_rate: Math.min(100, Math.max(0, spotcheckPct)) / 100,
          debug_show_gold: debugShowGold,
          gold_col: goldCol.trim() || null,
        }
        await api.updateSession(sessionName!, updated)
        if (contextZip) {
          const r = await api.uploadContext(sessionName!, contextZip)
          setContextMsg(`Uploaded ${r.files} context file(s).`)
        }
        qc.invalidateQueries({ queryKey: ['session', sessionName] })
      } else {
        const created = await api.createSession({
          session_name: name.trim(),
          annotator: auth && user ? user.name : annotator.trim(),
          tmp_path: parsed!.tmp_path,
          original_filename: parsed!.filename,
          delimiter: parsed!.delimiter,
          label_column: labelCol,
          info_columns: infoCols,
          kbs: kbs.map(stripKbFlags),
          context_folder: contextFolder.trim() || null,
          doc_id_col: docIdCol || null,
          span_col: spanCol || null,
          auto_select_secs: autoSelectSecs,
          score_tie_threshold: scoreTieThreshold,
          entity_type_col: entityTypeCol || null,
          enable_llm_rerank: enableLlmRerank,
          llm_provider: llmProvider,
          llm_base_url: llmBaseUrl.trim() || null,
          llm_model: llmModel,
          llm_top_n: llmTopN,
          llm_prompt: llmPrompt.trim() || null,
          llm_api_key: llmApiKey || null,
          llm_cache_only: llmCacheOnly,
          enable_graph: enableGraph,
          graph: graph?.uri?.trim() ? stripGraphFlags(graph) : null,
          collect_feedback: collectFeedback,
          review_mode: reviewMode,
          review_spotcheck_rate: Math.min(100, Math.max(0, spotcheckPct)) / 100,
          debug_show_gold: debugShowGold,
          gold_col: goldCol.trim() || null,
        })
        if (contextZip) {
          const r = await api.uploadContext(created.session_name, contextZip)
          setContextMsg(`Uploaded ${r.files} context file(s).`)
        }
      }
      navigate(`/annotate/${isEdit ? sessionName : name.trim()}`)
    } catch (err: any) {
      setError(err.message)
    } finally {
      setSaving(false)
    }
  }

  async function handleDelete() {
    const shown = selfService ? ownName(sessionName!) : sessionName
    if (!window.confirm(`Delete session "${shown}" and all its data? This cannot be undone.`)) return
    setDeleting(true)
    setError('')
    setFormErrors(NO_ERRORS)
    try {
      await api.deleteSession(sessionName!)
      qc.invalidateQueries({ queryKey: ['sessions'] })
      navigate('/')
    } catch (err: any) {
      if (selfService) setFormErrors({ ...mapSaveError(err), heading: "Couldn't delete the session." })
      else setError(err.message)
    } finally {
      setDeleting(false)
    }
  }

  // ── the reduced form: save and test ──────────────────────────────────────

  /** The reduced form's own checks, so the usual slips are named before a round trip.
   *  The server checks everything again. */
  function ownChecks(): FieldErrors {
    const f: FieldErrors = {}
    const kb = kbs[0]
    if (!name.trim()) f.name = 'Enter a session name'
    if (!isEdit && !parsed?.tmp_path) f.file = 'Upload a CSV or TSV file'
    if (!labelCol) f.labelColumn = 'Choose the column with the entity names'
    if (debugShowGold && !goldCol.trim()) f.goldColumn = 'Choose the column that holds the gold answers'
    if (!kb?.name.trim()) f.kbName = 'Name your search server'
    if (!kb?.endpoint_url.trim()) f.kbAddress = 'Add the address of your search server'
    if (enableGraph && !g.uri.trim()) f.graphAddress = 'Add the address of your graph, or turn it off'
    if (enableLlmRerank && !llmApiKey.trim() && !llmApiKeySet) f.llmKey = 'Add your API key to turn on re-ranking'
    if (enableLlmRerank && llmProvider === 'openai' && !llmBaseUrl.trim())
      f.llmBaseUrl = 'Add the Base URL of your OpenAI-compatible server'
    return f
  }

  async function handleSaveSelfService() {
    setFormErrors(NO_ERRORS)
    setTestNotice('')
    const fields = ownChecks()
    if (Object.keys(fields).length) { setFormErrors({ fields, other: [] }); return }

    // Only what a non-admin may set; the server clamps the body anyway.
    const haveGraph = !!g.uri.trim()
    const own = {
      label_column: labelCol,
      info_columns: infoCols,
      doc_id_col: docIdCol || null,
      debug_show_gold: debugShowGold,
      gold_col: goldCol.trim() || null,
      kbs: kbs.map(k => ({ ...stripKbFlags(k), headers: k.headers.trim() || (isEdit ? '' : '{}') })),
      enable_llm_rerank: enableLlmRerank,
      llm_provider: llmProvider,
      llm_base_url: llmBaseUrl.trim() || null,
      llm_model: llmModel,
      llm_api_key: llmApiKey || null,   // blank = keep the stored key (server-side)
      enable_graph: enableGraph && haveGraph,
      graph: haveGraph ? stripGraphFlags(g) : null,
    }
    setSaving(true)
    let target = sessionName ?? ''
    try {
      if (isEdit) {
        await api.updateOwnSession(sessionName!, own)
        qc.invalidateQueries({ queryKey: ['session', sessionName] })
      } else {
        const created = await api.createSession({
          session_name: name.trim(),
          annotator: user?.name ?? '',
          tmp_path: parsed!.tmp_path,
          original_filename: parsed!.filename,
          delimiter: parsed!.delimiter,
          ...own,
        })
        target = created.session_name
      }
    } catch (err) {
      setFormErrors(mapSaveError(err))
      setSaving(false)
      return
    }
    qc.invalidateQueries({ queryKey: ['sessions'] })
    if (contextZip) {
      try {
        const r = await api.uploadContext(target, contextZip)
        setContextMsg(`Uploaded ${r.files} context file(s).`)
      } catch (err) {
        const msg = mapSaveError(err, 'context')
        setSaving(false)
        if (isEdit) { setFormErrors(msg) } else {
          // The session exists now: continue on its own page, where the zip can be sent again.
          navigate(`/configure/${target}`, { state: { contextError: msg.fields.context ?? msg.other[0] } })
        }
        return
      }
    }
    setSaving(false)
    navigate(`/annotate/${target}`)
  }

  async function handleTestConnections() {
    setTesting(true)
    setTests({})
    setTestNotice('')
    setFormErrors(NO_ERRORS)
    const out: { kb?: TestState; graph?: TestState } = {}
    try {
      const kb = kbs[0]
      const sample = parsed?.preview?.[0]?.[labelCol] || 'test'
      if (kb?.endpoint_url.trim()) {
        const r = await api.testKB(stripKbFlags(kb), sample, isEdit ? sessionName : undefined)
        out.kb = r.ok
          ? { ok: true, msg: `Connected: ${r.candidates?.length ?? 0} candidates returned` }
          : { ok: false, msg: testMessage('kb', r.error ?? 'The server did not answer') }
      }
      if (enableGraph && g.uri.trim()) {
        const r = await api.testGraph(stripGraphFlags(g), isEdit ? sessionName : undefined)
        out.graph = r.ok
          ? { ok: true, msg: `Connected: ${r.nodes ?? 0} nodes` }
          : { ok: false, msg: testMessage('graph', r.error ?? 'The server did not answer') }
      }
    } catch (err) {
      // 429 (too many tests), 403, 404 or a failed call: one message, whatever was tested before it stays
      setTestNotice(mapSaveError(err).other[0] ?? 'Something went wrong. Try again.')
    } finally {
      setTests(out)
      setTesting(false)
    }
  }

  async function handleAutoAnnotate() {
    setShowAutoModal(true)
  }

  const columns = parsed?.columns ?? (existingCfg ? [] : [])

  if (selfService) {
    const own = existingCfg
      ? [existingCfg.label_column, ...existingCfg.info_columns, ...(existingCfg.gold_col ? [existingCfg.gold_col] : [])]
      : []
    return (
      <SelfServiceForm
        isEdit={isEdit}
        title={isEdit ? `Edit — ${ownName(sessionName!)}` : 'New session'}
        limits={limits}
        errors={formErrors}
        name={isEdit ? ownName(name) : name}
        onName={setName}
        parsed={parsed}
        uploading={uploading}
        fileRef={fileRef}
        onFile={handleFile}
        columns={columns.length ? columns : own}
        labelCol={labelCol}
        onLabelCol={setLabelCol}
        docIdCol={docIdCol}
        onDocIdCol={setDocIdCol}
        infoCols={infoCols}
        onInfoCols={setInfoCols}
        debugShowGold={debugShowGold}
        onDebugShowGold={setDebugShowGold}
        goldCol={goldCol}
        onGoldCol={setGoldCol}
        contextZip={contextZip}
        onContextZip={f => { setContextZip(f); setContextMsg('') }}
        contextMsg={contextMsg}
        kb={kbs[0] ?? { ...DEFAULT_KB, endpoint_url: '', headers: '' }}
        onKb={patch => updateKB(0, patch)}
        enableGraph={enableGraph}
        onEnableGraph={setEnableGraph}
        graph={g}
        onGraph={setG}
        enableLlm={enableLlmRerank}
        onEnableLlm={setEnableLlmRerank}
        llmProvider={llmProvider}
        onLlmProvider={p => {
          setLlmProvider(p)
          if (p === 'anthropic') { setLlmModel('claude-haiku-4-5'); setLlmBaseUrl('') }
          else setLlmModel('gpt-4o-mini')
        }}
        llmBaseUrl={llmBaseUrl}
        onLlmBaseUrl={setLlmBaseUrl}
        llmModel={llmModel}
        onLlmModel={setLlmModel}
        llmApiKey={llmApiKey}
        onLlmApiKey={setLlmApiKey}
        llmApiKeySet={llmApiKeySet}
        tests={tests}
        testNotice={testNotice}
        testing={testing}
        onTest={handleTestConnections}
        saving={saving}
        onSave={handleSave}
        deleting={deleting}
        onDelete={handleDelete}
      />
    )
  }

  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-10 space-y-8">
      {showMetrics && <MetricsModal sessionName={sessionName!} onClose={() => setShowMetrics(false)} />}
      {showGraphStats && <GraphStatsModal sessionName={sessionName!} onClose={() => setShowGraphStats(false)} />}
      {showAutoModal && existingCfg && (
        <AutoAnnotateModal
          sessionName={sessionName!}
          cfg={existingCfg}
          onClose={() => setShowAutoModal(false)}
          onComplete={() => {
            qc.invalidateQueries({ queryKey: ['progress', sessionName] })
          }}
        />
      )}
      <div>
        <h1 className="flex items-center gap-3 max-sm:flex-wrap text-2xl font-bold text-gray-900 break-words">
          {isEdit ? `Edit — ${sessionName}` : 'New session'}
          {existingCfg?.study_condition && (
            <span
              className="text-xs font-semibold text-gray-600 bg-gray-100 rounded-full px-2.5 py-0.5"
              title="Study condition — set by the study builder, not editable here"
            >
              Study condition: {existingCfg.study_condition}
            </span>
          )}
        </h1>
        <p className="text-gray-500 mt-1 text-sm">
          Configure your annotation session, column mapping, and knowledge bases.
        </p>
      </div>

      {/* ── section 1: basics ─────────────────────────────────────────── */}
      <Section title="Session details">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="label">Session name</label>
            <input
              className="input"
              placeholder="drugs_2026_05"
              value={name}
              onChange={e => setName(e.target.value)}
              disabled={isEdit}
            />
          </div>
          {!auth && (
            <div>
              <label className="label">Annotator name</label>
              <input
                className="input"
                placeholder="annotator_1"
                value={annotator}
                onChange={e => setAnnotator(e.target.value)}
              />
            </div>
          )}
        </div>

        <div className="border-t border-gray-100 pt-4 mt-2">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-3">Auto-select</p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label className="label">
                Countdown (seconds)
                <span className="ml-1 text-gray-400 font-normal">0 = disabled</span>
              </label>
              <input
                className="input"
                type="number" min={0} max={60}
                value={autoSelectSecs}
                onChange={e => setAutoSelectSecs(Math.max(0, +e.target.value))}
              />
            </div>
            <div>
              <label className="label">
                Score tie threshold
                <span className="ml-1 text-gray-400 font-normal">Δ within this → use type priority</span>
              </label>
              <input
                className="input"
                type="number" min={0} max={1} step={0.005}
                value={scoreTieThreshold}
                onChange={e => setScoreTieThreshold(Math.max(0, Math.min(1, +e.target.value)))}
              />
            </div>
            <div>
              <label className="label">
                Entity type column
                <span className="ml-1 text-gray-400 font-normal">matched against semantic group</span>
              </label>
              <select
                className="select"
                value={entityTypeCol}
                onChange={e => setEntityTypeCol(e.target.value)}
              >
                <option value="">— none —</option>
                {(columns.length ? columns : existingCfg
                  ? [existingCfg.label_column, ...existingCfg.info_columns]
                  : []
                ).map(c => <option key={c}>{c}</option>)}
                {!columns.length && entityTypeCol && <option>{entityTypeCol}</option>}
              </select>
            </div>
          </div>
        </div>

        <div className="border-t border-gray-100 pt-4 mt-2">
          <label className="flex items-center gap-2 mb-3 cursor-pointer">
            <input
              type="checkbox"
              checked={enableLlmRerank}
              onChange={e => setEnableLlmRerank(e.target.checked)}
            />
            <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
              LLM re-ranking (RAG disambiguation)
            </span>
          </label>
          <p className="text-xs text-gray-400 mb-3">
            After hybrid retrieval, a Claude model picks the best candidate from the retrieved set
            using the mention + document context. Requires <code className="bg-gray-100 rounded px-1">ANTHROPIC_API_KEY</code> on
            the API server. Falls back to retrieval ranking on any error.
          </p>
          <div className={`space-y-4 ${enableLlmRerank ? '' : 'opacity-40 pointer-events-none'}`}>
            <label className="flex items-start gap-2 cursor-pointer">
              <input
                type="checkbox"
                className="mt-0.5"
                checked={llmCacheOnly}
                onChange={e => setLlmCacheOnly(e.target.checked)}
              />
              <span className="text-sm text-gray-700">
                Use precomputed answers only
                <span className="block text-xs text-gray-400">
                  Never call the model while annotating; answers come from the cache filled by
                  <code className="bg-gray-100 rounded px-1 mx-1">eval/prewarm_llm.py</code>.
                  Uncached rows fall back to retrieval ranking.
                </span>
              </span>
            </label>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="label">Provider</label>
                <select
                  className="select"
                  value={llmProvider}
                  onChange={e => {
                    const p = e.target.value
                    setLlmProvider(p)
                    // sensible defaults when switching provider
                    if (p === 'anthropic') { setLlmModel('claude-haiku-4-5'); setLlmBaseUrl('') }
                    else { setLlmModel('gpt-4o-mini') }
                  }}
                >
                  <option value="anthropic">Anthropic (Claude)</option>
                  <option value="openai">OpenAI-compatible (OpenAI / Gemini / local)</option>
                </select>
              </div>
              <div>
                <label className="label">
                  Model
                  <span className="ml-1 text-gray-400 font-normal">any id the provider accepts</span>
                </label>
                <input
                  className="input font-mono text-sm"
                  list="llm-model-presets"
                  value={llmModel}
                  onChange={e => setLlmModel(e.target.value)}
                  placeholder={llmProvider === 'anthropic' ? 'claude-haiku-4-5' : 'gpt-4o-mini'}
                />
                <datalist id="llm-model-presets">
                  {llmProvider === 'anthropic'
                    ? ['claude-haiku-4-5', 'claude-sonnet-4-6', 'claude-opus-4-8'].map(m => <option key={m} value={m} />)
                    : ['gpt-4o-mini', 'gpt-4o', 'gemini-2.0-flash', 'gemini-2.5-pro'].map(m => <option key={m} value={m} />)}
                </datalist>
              </div>
              <div>
                <label className="label">
                  Candidates
                  <span className="ml-1 text-gray-400 font-normal">top-N</span>
                </label>
                <input
                  className="input"
                  type="number" min={1} max={50}
                  value={llmTopN}
                  onChange={e => setLlmTopN(Math.max(1, Math.min(50, +e.target.value)))}
                />
              </div>
            </div>

            {llmProvider === 'openai' && (
              <div>
                <label className="label">
                  Base URL
                  <span className="ml-1 text-gray-400 font-normal">required; for OpenAI use https://api.openai.com/v1</span>
                </label>
                <input
                  className="input font-mono text-sm"
                  value={llmBaseUrl}
                  onChange={e => setLlmBaseUrl(e.target.value)}
                  placeholder="https://generativelanguage.googleapis.com/v1beta/openai/  (Gemini)"
                />
                <p className="text-xs text-gray-400 mt-1">
                  Uses the OpenAI SDK with the per-session key below. The server&rsquo;s own key is
                  used only when this Base URL is exactly the one its operator set in{' '}
                  <code className="bg-gray-100 rounded px-1">HELIX_LLM_ENV_KEY_BASE_URL</code>.
                </p>
              </div>
            )}

            <div>
              <div className="flex items-center justify-between">
                <label className="label mb-0">
                  System prompt
                  <span className="ml-1 text-gray-400 font-normal">blank = built-in default</span>
                </label>
                {llmPrompt.trim() && (
                  <button
                    type="button"
                    className="text-xs text-brand-600 hover:underline"
                    onClick={() => setLlmPrompt('')}
                  >
                    reset to default
                  </button>
                )}
              </div>
              <textarea
                className="input font-mono text-xs leading-relaxed"
                rows={6}
                placeholder={defaultPrompt || 'Loading default prompt…'}
                value={llmPrompt}
                onChange={e => setLlmPrompt(e.target.value)}
              />
              <p className="text-xs text-gray-400 mt-1">
                The mention, document context, and candidate list are appended automatically.
                The model must still choose one candidate id from the retrieved set.
              </p>
            </div>

            <div>
              <label className="label">
                {llmProvider === 'anthropic' ? 'Anthropic' : 'Provider'} API key
                <span className="ml-1 text-gray-400 font-normal">
                  optional — overrides the server env key
                </span>
              </label>
              <input
                className="input font-mono"
                type="password"
                autoComplete="off"
                placeholder={llmApiKeySet ? '•••••••• (a key is stored — leave blank to keep it)'
                                          : (llmProvider === 'anthropic' ? 'sk-ant-… (leave blank to use the server env var)'
                                                                         : 'sk-… / AIza… (leave blank to use the server env var)')}
                value={llmApiKey}
                onChange={e => setLlmApiKey(e.target.value)}
              />
              <p className="text-xs text-amber-600 mt-1">
                ⚠ A key entered here is saved in the session config file on disk in plain text.
                Prefer the server ANTHROPIC_API_KEY env var unless you need per-session keys.
              </p>
            </div>
          </div>
        </div>

        <div className="border-t border-gray-100 pt-4 mt-2">
          <label className="flex items-center gap-2 mb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={enableGraph}
              onChange={e => setEnableGraph(e.target.checked)}
            />
            <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
              Graph neighborhood (Neo4j)
            </span>
          </label>
          <p className="text-xs text-gray-400">
            Show how a mention's candidates connect to each other and their neighbors, pulled from your
            Neo4j graph. Leave URI empty to use the server's <code className="bg-gray-100 rounded px-1">neo4j.yaml</code>{' '}
            (local installs only).
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-3">
            <div className="sm:col-span-2">
              <label className="label">URI</label>
              <input
                className="input font-mono text-sm"
                placeholder="neo4j+s://host:7687"
                value={g.uri}
                onChange={e => setG({ uri: e.target.value })}
              />
            </div>
            <div>
              <label className="label">User</label>
              <input className="input" value={g.user} onChange={e => setG({ user: e.target.value })} />
            </div>
            <div>
              <label className="label">Password</label>
              <input
                className="input"
                type="password"
                autoComplete="new-password"
                value={g.password}
                placeholder={g.password_set ? 'stored — leave blank to keep' : ''}
                onChange={e => setG({ password: e.target.value })}
              />
            </div>
            <div className="sm:col-span-2">
              <label className="label">Database (optional)</label>
              <input
                className="input"
                value={g.database ?? ''}
                onChange={e => setG({ database: e.target.value || null })}
              />
            </div>
          </div>
          <details className="mt-3">
            <summary className="text-xs font-semibold text-gray-500 cursor-pointer">Schema</summary>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-2">
              <div>
                <label className="label">Node label</label>
                <input className="input" value={g.node_label} onChange={e => setG({ node_label: e.target.value })} />
              </div>
              <div>
                <label className="label">ID property</label>
                <input className="input" value={g.id_prop} onChange={e => setG({ id_prop: e.target.value })} />
              </div>
              <div>
                <label className="label">Relationship type</label>
                <input className="input" value={g.rel_type} onChange={e => setG({ rel_type: e.target.value })} />
              </div>
              <div>
                <label className="label">Relation property</label>
                <input className="input" value={g.rel_prop} onChange={e => setG({ rel_prop: e.target.value })} />
              </div>
              <div className="sm:col-span-2">
                <label className="label">Name property</label>
                <input className="input" value={g.name_prop} onChange={e => setG({ name_prop: e.target.value })} />
              </div>
              <div>
                <label className="label">Include relations (comma-separated)</label>
                <input
                  className="input"
                  key={'i' + g.rel_include.join('~')}
                  defaultValue={g.rel_include.join(', ')}
                  onBlur={e => setG({ rel_include: csv(e.target.value) })}
                />
              </div>
              <div>
                <label className="label">Exclude relations (comma-separated)</label>
                <input
                  className="input"
                  key={'e' + g.rel_exclude.join('~')}
                  defaultValue={g.rel_exclude.join(', ')}
                  onBlur={e => setG({ rel_exclude: csv(e.target.value) })}
                />
              </div>
            </div>
          </details>
          <div className="flex items-center gap-3 mt-3 max-sm:flex-wrap">
            <button
              type="button"
              className="btn-secondary text-xs"
              onClick={handleTestGraph}
              disabled={graphTesting || !g.uri.trim()}
            >
              {graphTesting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FlaskConical className="w-3.5 h-3.5" />}
              Test connection
            </button>
            {graphTest && (graphTest.ok ? (
              <span className="text-xs text-green-600 flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" /> Connected: {graphTest.nodes} nodes
              </span>
            ) : (
              <span className="text-xs text-red-600 flex items-center gap-1">
                <XCircle className="w-3.5 h-3.5" /> {graphTest.error}
              </span>
            ))}
          </div>
        </div>

        <div className="border-t border-gray-100 pt-4 mt-2">
          <label className="flex items-center gap-2 mb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={collectFeedback}
              onChange={e => setCollectFeedback(e.target.checked)}
            />
            <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
              Feedback on each decision
            </span>
          </label>
          <p className="text-xs text-gray-400">
            After every save the annotator picks the main hint that decided it and a confidence
            level (two clicks, not counted in decision time). The panels opened on each row are
            logged, and a reflection — hints ranked by usefulness — is collected per session.
            Adds <code className="bg-gray-100 rounded px-1">_panels</code>,{' '}
            <code className="bg-gray-100 rounded px-1">_hint</code> and{' '}
            <code className="bg-gray-100 rounded px-1">_confidence</code> to the output.
          </p>
        </div>

        <div className="border-t border-gray-100 pt-4 mt-2">
          <label className="flex items-center gap-2 mb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={reviewMode}
              onChange={e => setReviewMode(e.target.checked)}
            />
            <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
              Review mode — AI pre-annotates
            </span>
          </label>
          <p className="text-xs text-gray-400 mb-3">
            The AI answers every row first. Rows it is sure about (and that agree with the top
            suggestion) are accepted automatically; the annotator only works through the rest.
            Run <code className="bg-gray-100 rounded px-1">eval/preannotate.py</code> first.
          </p>
          <div className={`flex items-center gap-2 ${reviewMode ? '' : 'opacity-40 pointer-events-none'}`}>
            <label className="text-sm text-gray-700" htmlFor="spotcheck-rate">Spot-check rate</label>
            <input
              id="spotcheck-rate"
              type="number"
              min={0}
              max={100}
              step={1}
              className="input w-20 text-center py-1 text-sm"
              value={spotcheckPct}
              onChange={e => setSpotcheckPct(Math.min(100, Math.max(0, +e.target.value || 0)))}
            />
            <span className="text-sm text-gray-500">%</span>
            <span className="text-xs text-gray-400">
              of auto-accepted rows go to the annotator without the AI's answer
            </span>
          </div>
        </div>

        {/* ── DEBUG: gold answer ─────────────────────────────────────────── */}
        <div className="border-t-2 border-red-200 pt-4 mt-2 bg-red-50 -mx-5 px-5 pb-4 rounded-b-lg">
          <label className="flex items-center gap-2 mb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={debugShowGold}
              onChange={e => setDebugShowGold(e.target.checked)}
            />
            <span className="text-xs font-bold text-red-700 uppercase tracking-wide">
              🛑 Debug — show the gold answer
            </span>
          </label>
          <p className="text-xs text-red-600">
            Shows the correct concept id(s) in the annotator, and whether the search found them,
            so you can see where retrieval fails. They are read from a column of your input file
            (several ids separated by <code className="bg-red-100 rounded px-1">|</code>).
          </p>
          <label className="block mt-2 text-xs font-semibold text-red-700" htmlFor="gold-col">
            Gold column
          </label>
          <input
            id="gold-col"
            className="input text-sm max-w-xs"
            list="gold-col-options"
            placeholder="gold_cui"
            value={goldCol}
            onChange={e => setGoldCol(e.target.value)}
          />
          <datalist id="gold-col-options">
            {columns.map(c => <option key={c} value={c} />)}
          </datalist>
          <p className="text-xs text-red-600 mt-1">
            Leave it empty to use the study's gold file
            (<code className="bg-red-100 rounded px-1">eval/out/study_gold.csv</code>, matched by{' '}
            <code className="bg-red-100 rounded px-1">mention_uid</code>).
          </p>
          <p className="text-xs text-red-700 font-semibold mt-1">
            Every row saved while this is on is stamped <code className="bg-red-100 rounded px-1">_debug_gold_shown</code>{' '}
            and excluded from study results. Turning it off later does <u>not</u> clean rows already saved —
            those sessions must be cleared and re-annotated.
          </p>
        </div>
      </Section>

      {/* ── section 2: file ──────────────────────────────────────────── */}
      <Section title="Input file">
        {!isEdit && (
          <>
            <input ref={fileRef} type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={handleFile} />
            <button
              className="btn-secondary w-full py-8 border-dashed flex-col gap-2"
              onClick={() => fileRef.current?.click()}
              disabled={uploading}
            >
              {uploading
                ? <><Loader2 className="w-5 h-5 animate-spin" /> Parsing…</>
                : <><Upload className="w-5 h-5" /> Click to upload CSV or TSV</>}
            </button>
          </>
        )}
        {parsed && (
          <div className="mt-3 text-sm text-gray-600 space-y-1">
            <p>
              <span className="font-medium">{parsed.filename}</span>
              {parsed.total_rows > 0 && (
                <span className="text-gray-400"> · {parsed.total_rows} rows · delimiter{' '}
                  <code className="bg-gray-100 px-1 rounded">{parsed.delimiter === '\t' ? '\\t' : parsed.delimiter}</code>
                </span>
              )}
            </p>
            {parsed.preview.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-gray-200 mt-3">
                <table className="w-full text-xs">
                  <thead className="bg-gray-50">
                    <tr>
                      {parsed.columns.map(c => (
                        <th key={c} className="px-3 py-2 text-left font-medium text-gray-600">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {parsed.preview.map((row, i) => (
                      <tr key={i} className="border-t border-gray-100">
                        {parsed.columns.map(c => (
                          <td key={c} className="px-3 py-1.5 text-gray-700 max-w-[180px] truncate">{row[c]}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </Section>

      {/* ── section 3: column mapping ─────────────────────────────────── */}
      {(columns.length > 0 || isEdit) && (
        <Section title="Column mapping">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="label">Entity-label column</label>
              <select className="select" value={labelCol} onChange={e => setLabelCol(e.target.value)}>
                {columns.map(c => <option key={c}>{c}</option>)}
                {isEdit && !columns.length && <option>{labelCol}</option>}
              </select>
            </div>
          </div>
          <div className="mt-4">
            <label className="label">Additional info columns (context shown during annotation)</label>
            <div className="flex flex-wrap gap-2 mt-1">
              {(columns.length ? columns : infoCols).filter(c => c !== labelCol).map(c => (
                <label key={c} className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    className="rounded border-gray-300 text-brand-600 focus:ring-brand-500"
                    checked={infoCols.includes(c)}
                    onChange={e =>
                      setInfoCols(prev =>
                        e.target.checked ? [...prev, c] : prev.filter(x => x !== c)
                      )
                    }
                  />
                  <span className="text-sm text-gray-700">{c}</span>
                </label>
              ))}
            </div>
          </div>
        </Section>
      )}

      {/* ── section 3b: context folder ────────────────────────────────── */}
      <Section title="Context folder (optional)">
        <p className="text-sm text-gray-500">
          Folder of plain-text files named by document ID (e.g. <code className="bg-gray-100 px-1 rounded">25823274_en.txt</code>).
          The annotator will show the document passage with the entity highlighted.
        </p>
        {!hosted && (
          <div>
            <label className="label">Folder path (absolute, on this machine)</label>
            <input
              className="input font-mono text-sm"
              placeholder="/path/to/texts"
              value={contextFolder}
              onChange={e => setContextFolder(e.target.value)}
            />
          </div>
        )}
        <div>
          <label className="label">
            Upload .zip of <code>&lt;doc_id&gt;</code>.txt files
            <span className="ml-1 text-gray-400 font-normal">(max 50 MB)</span>
          </label>
          <input
            type="file"
            accept=".zip,application/zip"
            className="text-sm"
            onChange={e => { setContextZip(e.target.files?.[0] ?? null); setContextMsg('') }}
          />
          {contextMsg && <p className="text-xs text-green-700 mt-1">{contextMsg}</p>}
        </div>
        {(contextFolder.trim() || contextZip) && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="label">
                Document ID column in your data
                <span className="ml-1 text-gray-400 font-normal">(matches filename stem)</span>
              </label>
              <select className="select" value={docIdCol} onChange={e => setDocIdCol(e.target.value)}>
                <option value="">— none —</option>
                {(columns.length ? columns : existingCfg
                  ? [existingCfg.label_column, ...existingCfg.info_columns]
                  : []
                ).map(c => <option key={c}>{c}</option>)}
                {!columns.length && docIdCol && <option>{docIdCol}</option>}
              </select>
            </div>
            <div>
              <label className="label">
                Span column in your data
                <span className="ml-1 text-gray-400 font-normal">(char offsets e.g. "4-11", optional)</span>
              </label>
              <select className="select" value={spanCol} onChange={e => setSpanCol(e.target.value)}>
                <option value="">— none —</option>
                {(columns.length ? columns : existingCfg
                  ? [existingCfg.label_column, ...existingCfg.info_columns]
                  : []
                ).map(c => <option key={c}>{c}</option>)}
                {!columns.length && spanCol && <option>{spanCol}</option>}
              </select>
            </div>
          </div>
        )}
      </Section>

      {/* ── section 4: KBs ────────────────────────────────────────────── */}
      <Section
        title="Knowledge bases"
        action={
          <button className="btn-secondary text-xs py-1" onClick={addKB}>
            <Plus className="w-3.5 h-3.5" /> Add KB
          </button>
        }
      >
        {kbs.map((kb, i) => (
          <KBForm
            key={i}
            kb={kb}
            index={i}
            sampleLabel={labelCol}
            sessionName={isEdit ? sessionName : undefined}
            onChange={patch => updateKB(i, patch)}
            onRemove={() => removeKB(i)}
          />
        ))}
        {kbs.length === 0 && (
          <p className="text-sm text-gray-400 text-center py-4">No KBs added yet.</p>
        )}
      </Section>

      {/* ── error + save ──────────────────────────────────────────────── */}
      {error && (
        <div className="flex items-center gap-2 text-sm text-red-600 bg-red-50 border border-red-200 rounded-lg px-4 py-3">
          <XCircle className="w-4 h-4 flex-shrink-0" /> {error}
        </div>
      )}
      <div className="flex justify-between pb-10 max-md:flex-col-reverse max-md:gap-2 max-md:[&_button]:justify-center">
        {isEdit ? (
          <div className="flex gap-2 max-md:flex-col-reverse">
            <button
              className="btn-secondary px-6 py-2.5 text-red-600 border-red-200 hover:bg-red-50"
              onClick={handleDelete}
              disabled={deleting || saving}
            >
              {deleting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Trash2 className="w-4 h-4" />}
              Delete session
            </button>
            <button
              className="btn-secondary px-6 py-2.5"
              onClick={handleAutoAnnotate}
              disabled={deleting || saving}
              title="Two steps: retrieval auto-select, then graph match (maximise connections)"
            >
              <Zap className="w-4 h-4" />
              Auto-annotate all
            </button>
            {isAdmin && (
              <button
                className="btn-secondary px-6 py-2.5"
                onClick={() => setShowMetrics(true)}
                disabled={deleting || saving}
                title="Enable latency + memory tracking and view performance insights"
              >
                <Activity className="w-4 h-4" />
                Performance
              </button>
            )}
            {isAdmin && enableGraph && (
              <button
                className="btn-secondary px-6 py-2.5"
                onClick={() => setShowGraphStats(true)}
                disabled={deleting || saving}
                title="Neo4j query cost and nodes tackled by graph connection-maximisation"
              >
                <Share2 className="w-4 h-4" />
                Graph stats
              </button>
            )}
          </div>
        ) : <span />}
        <button className="btn-primary px-8 py-2.5" onClick={handleSave} disabled={saving}>
          {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : <ArrowRight className="w-4 h-4" />}
          {isEdit ? 'Save & annotate' : 'Create & annotate'}
        </button>
      </div>
    </div>
  )
}

// ── Section wrapper ──────────────────────────────────────────────────────────

function Section({ title, children, action }: { title: string; children: React.ReactNode; action?: React.ReactNode }) {
  return (
    <div className="card p-4 sm:p-6 space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold text-gray-900">{title}</h2>
        {action}
      </div>
      {children}
    </div>
  )
}

// UI-only flags must not be sent back to the server.
function stripKbFlags(kb: KBConfig): KBConfig {
  const { headers_set: _h, ...rest } = kb
  return rest as KBConfig
}
function stripGraphFlags(g: GraphConnection): GraphConnection {
  const { password_set: _p, ...rest } = g
  return rest as GraphConnection
}

// ── KB form ──────────────────────────────────────────────────────────────────

function KBForm({
  kb, index, sampleLabel, onChange, onRemove, sessionName,
}: {
  kb: KBConfig; index: number; sampleLabel: string
  onChange: (p: Partial<KBConfig>) => void; onRemove: () => void
  sessionName?: string
}) {
  const [open, setOpen] = useState(index === 0)
  const [testing, setTesting] = useState(false)
  const [testResult, setTestResult] = useState<{ ok: boolean; msg: string; cands?: Candidate[] } | null>(null)

  async function handleTest() {
    setTesting(true); setTestResult(null)
    try {
      const r = await api.testKB(stripKbFlags(kb), sampleLabel || 'test', sessionName)
      console.log('test result:', r)
      setTestResult(r.ok
        ? { ok: true, msg: `${r.candidates?.length ?? 0} candidates returned`, cands: r.candidates }
        : { ok: false, msg: r.error ?? 'Unknown error' })
    } catch (e: any) {
      setTestResult({ ok: false, msg: e.message })
    } finally { setTesting(false) }
  }

  return (
    <div className="border border-gray-200 rounded-xl overflow-hidden">
      {/* header */}
      <div
        className="flex items-center gap-3 px-4 py-3 bg-gray-50 cursor-pointer hover:bg-gray-100 transition-colors"
        onClick={() => setOpen(v => !v)}
      >
        <span className="text-xs font-bold text-gray-400 uppercase w-5 text-center">#{index + 1}</span>
        <span className="flex-1 min-w-0 break-words font-medium text-gray-800 text-sm">{kb.name || <span className="text-gray-400 italic">unnamed KB</span>}</span>
        <span className="text-xs text-gray-400 font-mono truncate max-w-[200px] max-sm:hidden">{kb.endpoint_url}</span>
        <button
          onClick={e => { e.stopPropagation(); onRemove() }}
          className="p-1 text-gray-400 hover:text-red-500 transition-colors"
        >
          <Trash2 className="w-4 h-4" />
        </button>
        {open ? <ChevronUp className="w-4 h-4 text-gray-400" /> : <ChevronDown className="w-4 h-4 text-gray-400" />}
      </div>

      {open && (
        <div className="p-4 space-y-3 bg-white">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label className="label">Name (column header)</label>
              <input className="input" value={kb.name} onChange={e => onChange({ name: e.target.value })} placeholder="UMLS" />
            </div>
            <div className="sm:col-span-2">
              <label className="label">Endpoint URL</label>
              <input className="input" value={kb.endpoint_url} onChange={e => onChange({ endpoint_url: e.target.value })} />
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div>
              <label className="label">Method</label>
              <select className="select" value={kb.method} onChange={e => onChange({ method: e.target.value as 'GET' | 'POST' })}>
                <option>POST</option><option>GET</option>
              </select>
            </div>
            <div>
              <label className="label">top_k</label>
              <input className="input" type="number" min={1} max={100} value={kb.top_k} onChange={e => onChange({ top_k: +e.target.value })} />
            </div>
            <div>
              <label className="label">response_path</label>
              <input className="input" value={kb.response_path} onChange={e => onChange({ response_path: e.target.value })} placeholder="results" />
            </div>
            <div>
              <label className="label">headers (JSON)</label>
              <input className="input" value={kb.headers} onChange={e => onChange({ headers: e.target.value })} placeholder={kb.headers_set ? 'stored — leave blank to keep' : '{}'} />
            </div>
          </div>

          <div>
            <label className="label">request_template</label>
            <input className="input font-mono text-xs" value={kb.request_template} onChange={e => onChange({ request_template: e.target.value })} />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {(['id_field', 'label_field', 'score_field'] as const).map(f => (
              <div key={f}>
                <label className="label">{f}</label>
                <input className="input" value={kb[f]} onChange={e => onChange({ [f]: e.target.value })} />
              </div>
            ))}
          </div>

          {/* search strategy toggles */}
          <div className="flex items-center gap-6 max-sm:flex-wrap max-sm:gap-x-4 max-sm:gap-y-2 py-1">
            <p className="text-xs font-medium text-gray-500 uppercase tracking-wide">Search strategies</p>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                className="w-4 h-4 rounded accent-brand-500"
                checked={kb.enable_dense ?? true}
                onChange={e => onChange({ enable_dense: e.target.checked })}
              />
              <span className="text-sm text-gray-700">Dense (FAISS)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                className="w-4 h-4 rounded accent-brand-500"
                checked={kb.enable_lexical ?? false}
                onChange={e => onChange({ enable_lexical: e.target.checked })}
              />
              <span className="text-sm text-gray-700">Lexical (BM25 + n-gram)</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input type="checkbox" className="w-4 h-4 rounded accent-brand-500" checked={kb.search_in_type ?? false}
                     onChange={e => onChange({ search_in_type: e.target.checked })} />
              <span className="text-sm text-gray-700">Search inside the entity type</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <input type="checkbox" className="w-4 h-4 rounded accent-brand-500" checked={kb.expand_abbreviations ?? false}
                     onChange={e => onChange({ expand_abbreviations: e.target.checked })} />
              <span className="text-sm text-gray-700">Expand abbreviations</span>
            </label>
          </div>

          {/* test */}
          <div className="flex items-center gap-3 pt-1 max-sm:flex-wrap">
            <button className="btn-secondary text-xs" onClick={handleTest} disabled={testing}>
              {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FlaskConical className="w-3.5 h-3.5" />}
              Test KB
            </button>
            {testResult && (
              <span className={`flex items-center gap-1.5 text-xs font-medium ${testResult.ok ? 'text-emerald-600' : 'text-red-600'}`}>
                {testResult.ok ? <CheckCircle2 className="w-3.5 h-3.5" /> : <XCircle className="w-3.5 h-3.5" />}
                {testResult.msg}
              </span>
            )}
          </div>

          {testResult?.ok && testResult.cands && testResult.cands.length > 0 && (
            <div className="space-y-2 pt-1">
              {testResult.cands.slice(0, 3).map((c, i) => (
                <CandidateCard
                  key={c.id}
                  candidate={c}
                  rank={i + 1}
                  selected={false}
                  onSelect={() => {}}
                />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
