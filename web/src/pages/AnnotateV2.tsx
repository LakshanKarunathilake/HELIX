import { useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, CheckCircle2, Loader2, NotebookPen, PartyPopper } from 'lucide-react'
import * as api from '@/api/client'
import { FeedbackPrompt } from '@/components/FeedbackPrompt'
import { ReflectionModal } from '@/components/ReflectionModal'
import { DocumentCheck } from '@/components/v2/DocumentCheck'
import { MentionScreen } from '@/components/v2/MentionScreen'
import { nextToVisit } from '@/lib/nextMention'
import type { DocumentCheck as CheckData, RowData } from '@/types'

/** What the page shows: one mention, a document's check, or the end of the session. */
type Screen =
  | { kind: 'loading' }
  | { kind: 'mention'; idx: number }
  | { kind: 'check'; idx: number; docId: string }
  | { kind: 'finish' }

/**
 * The new annotation screen (spec 5.4-5.6): mention by mention through a document,
 * repeats of a word filled from its head and skipped, then the document check, then
 * the next document.
 */
export function AnnotateV2() {
  const { sessionName } = useParams<{ sessionName: string }>()
  const name = sessionName ?? ''
  const qc = useQueryClient()

  const { data: cfg, isLoading: cfgLoading, isError: cfgError } = useQuery({
    queryKey: ['session', sessionName],
    queryFn: () => api.getSession(name),
    enabled: !!sessionName,
  })
  const checkOn = cfg?.document_check !== false

  // ── per-decision feedback and reflection (as on the old screen) ─────────
  const collectFeedback = !!cfg?.collect_feedback
  // The tenth reason (the AI's suggestion) is offered only on mentions where the AI's answer
  // was shown; the end-of-session ranking has it whenever the session uses the AI notes.
  const aiSession = !!cfg?.near_tie_llm || !!cfg?.enable_llm_rerank
  const { data: optionsNine } = useQuery({
    queryKey: ['feedback-options', false],
    queryFn: () => api.getFeedbackOptions(false),
    enabled: collectFeedback,
    staleTime: Infinity,
  })
  const { data: optionsTen } = useQuery({
    queryKey: ['feedback-options', true],
    queryFn: () => api.getFeedbackOptions(true),
    enabled: collectFeedback && aiSession,
    staleTime: Infinity,
  })
  const feedbackOptions = optionsNine
  const reflectionOptions = aiSession ? optionsTen : optionsNine
  const { data: reflection } = useQuery({
    queryKey: ['reflection', sessionName],
    queryFn: () => api.getReflection(name),
    enabled: collectFeedback && !!sessionName,
  })

  const [screen, setScreen] = useState<Screen>({ kind: 'loading' })
  const [error, setError] = useState('')
  // After a save the row waits here for its hint and confidence before the page moves on.
  const [pendingFeedback, setPendingFeedback] = useState<{ idx: number; term: string; then: Screen; aiShown: boolean } | null>(null)
  const [showReflection, setShowReflection] = useState(false)
  // Saved, but where to go next could not be worked out (a request failed).
  const [stalled, setStalled] = useState<{ idx: number; row: RowData; aiShown: boolean } | null>(null)
  const askedDocs = useRef(new Set<string>())
  const lastAsk = useRef(new Map<number, number>())
  const startedFor = useRef<string | null>(null)

  // ── where to go ────────────────────────────────────────────────────────
  // A mention of a document whose check data is at hand opens without fetching it again.
  const toMention = (idx: number, dc: CheckData): Screen => {
    qc.setQueryData(['document-check', name, idx], dc)
    return { kind: 'mention', idx }
  }

  // The first document after `docId` with a mention to visit or an unfinished check;
  // then any open mention left earlier in the session; else the end.
  const nextDocument = async (docId: string): Promise<Screen> => {
    const docs = await qc.fetchQuery({
      queryKey: ['documents', name], queryFn: () => api.listDocuments(name), staleTime: Infinity,
    })
    const at = docs.findIndex(d => d.doc_id === docId)
    for (const d of docs.slice(at + 1)) {
      const dc = await api.getDocumentCheck(name, d.first_idx)
      const t = nextToVisit(dc.mentions, d.first_idx - 1)
      if (t !== 'check') return toMention(t, dc)
      if (checkOn && !dc.check?.finished_at) return { kind: 'check', idx: d.first_idx, docId: dc.doc_id }
    }
    const p = await api.getProgress(name)
    return p.resume_idx < p.total ? { kind: 'mention', idx: p.resume_idx } : { kind: 'finish' }
  }

  // After saving `idx`: the document's next mention to visit, else its check, else the next document.
  const afterSave = async (idx: number): Promise<Screen> => {
    const dc = await api.getDocumentCheck(name, idx)
    const t = nextToVisit(dc.mentions, idx)
    if (t !== 'check') return toMention(t, dc)
    if (checkOn) return { kind: 'check', idx, docId: dc.doc_id }
    return nextDocument(dc.doc_id)
  }

  const proceed = (next: Screen) => {
    setScreen(next)
    if (next.kind === 'finish' && collectFeedback && !reflection) setShowReflection(true)
  }

  // The step after a save. A failure here never re-saves the row: the mention screen
  // stays locked and offers Try again, which runs only this step.
  const goOn = async (idx: number, row: RowData, aiShown: boolean) => {
    setStalled(null)
    let next: Screen
    try {
      next = await afterSave(idx)
    } catch {
      setStalled({ idx, row, aiShown })
      return
    }
    if (collectFeedback && !row.feedback) setPendingFeedback({ idx, term: row.label, then: next, aiShown })
    else proceed(next)
  }

  const onSaved = (idx: number, row: RowData, info: { aiShown: boolean }) => {
    qc.invalidateQueries({ queryKey: ['progress', name] })
    qc.invalidateQueries({ queryKey: ['row', name, idx], refetchType: 'none' })
    void goOn(idx, row, info.aiShown)
  }

  const submitFeedback = async (hint: string, confidence: string) => {
    if (!pendingFeedback) return
    const { idx, then } = pendingFeedback
    await api.saveFeedback(name, idx, hint, confidence)
    qc.invalidateQueries({ queryKey: ['row', name, idx], refetchType: 'none' })
    setPendingFeedback(null)
    proceed(then)
  }

  // A check opened from the header before the document was done goes back to the
  // document's first open mention from where the person was; otherwise the next document.
  const onFinishDocument = async () => {
    if (screen.kind !== 'check') return
    setError('')
    try {
      const dc = await api.getDocumentCheck(name, screen.idx)
      const t = nextToVisit(dc.mentions, screen.idx - 1)
      proceed(t !== 'check' ? toMention(t, dc) : await nextDocument(screen.docId))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  // ── where to start ─────────────────────────────────────────────────────
  // The first row without a value. If the document just before it is done but its
  // check was never finished (the tab closed during the check), the check reopens.
  useEffect(() => {
    if (!cfg || startedFor.current === name) return
    startedFor.current = name
    askedDocs.current = new Set()
    lastAsk.current = new Map()
    setScreen({ kind: 'loading' })
    setStalled(null)
    const start = async (): Promise<Screen> => {
      const p = await api.getProgress(name)
      if (p.total === 0) return { kind: 'finish' }
      const r = p.resume_idx
      if (r > 0 && checkOn) {
        const dc = await api.getDocumentCheck(name, r - 1)
        const otherDoc = !dc.mentions.some(m => m.idx === r)
        if (otherDoc && nextToVisit(dc.mentions, r - 1) === 'check' && !dc.check?.finished_at) {
          return { kind: 'check', idx: r - 1, docId: dc.doc_id }
        }
      }
      return r < p.total ? { kind: 'mention', idx: r } : { kind: 'finish' }
    }
    start().then(setScreen, e => setError(e instanceof Error ? e.message : String(e)))
  }, [cfg, name])

  // ── render ─────────────────────────────────────────────────────────────
  if (cfgError || (!cfgLoading && !cfg)) return <Err msg="Session not found" />
  if (cfg && cfg.kbs.length !== 1) return <Err msg="This screen needs a session with exactly one KB." />
  if (error && screen.kind === 'loading') return <Err msg={`Could not open this session: ${error}`} />
  if (!cfg || screen.kind === 'loading') {
    return (
      <div className="flex items-center justify-center h-64 text-gray-400 gap-2">
        <Loader2 className="w-5 h-5 animate-spin" /> Loading…
      </div>
    )
  }

  const reflectionButton = collectFeedback && (
    <button className="btn-secondary text-xs py-1" onClick={() => setShowReflection(true)}>
      <NotebookPen className="w-3.5 h-3.5" /> Reflection
      {reflection && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />}
    </button>
  )

  return (
    <>
      {error && (
        <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border-b border-red-200 px-4 py-2 break-words">
          <AlertCircle className="w-4 h-4 flex-shrink-0" /> Could not open the next step: {error}
        </div>
      )}
      {screen.kind === 'mention' && (
        <MentionScreen
          key={`mention-${screen.idx}`}
          sessionName={name}
          cfg={cfg}
          idx={screen.idx}
          askedDocs={askedDocs}
          lastAsk={lastAsk}
          paused={!!pendingFeedback || showReflection}
          onSaved={onSaved}
          stalled={stalled?.idx === screen.idx}
          onRetry={() => { if (stalled) void goOn(stalled.idx, stalled.row, stalled.aiShown) }}
          reflection={collectFeedback ? { done: !!reflection, open: () => setShowReflection(true) } : undefined}
          onOpenCheck={checkOn && !pendingFeedback
            ? docId => { setStalled(null); setScreen({ kind: 'check', idx: screen.idx, docId }) }
            : undefined}
        />
      )}

      {screen.kind === 'check' && (
        <DocumentCheck
          key={`check-${screen.docId}-${screen.idx}`}
          sessionName={name}
          cfg={cfg}
          idx={screen.idx}
          onFinish={onFinishDocument}
        />
      )}

      {screen.kind === 'finish' && (
        <div data-testid="finished" className="flex flex-col items-center justify-center h-64 gap-3 px-4 text-center text-gray-700">
          <PartyPopper className="w-8 h-8 text-brand-500" />
          <p className="text-lg font-semibold">Every mention in this session is done.</p>
          {reflectionButton}
        </div>
      )}

      {pendingFeedback && feedbackOptions && (
        <FeedbackPrompt
          key={`feedback-${pendingFeedback.idx}`}
          term={pendingFeedback.term}
          options={pendingFeedback.aiShown && optionsTen ? optionsTen : feedbackOptions}
          onSubmit={submitFeedback}
        />
      )}

      {showReflection && reflectionOptions && (
        <ReflectionModal
          options={reflectionOptions}
          existing={reflection}
          onClose={() => setShowReflection(false)}
          onSave={async (ranking, comment) => {
            await api.saveReflection(name, ranking, comment)
            qc.invalidateQueries({ queryKey: ['reflection', sessionName] })
            setShowReflection(false)
          }}
        />
      )}
    </>
  )
}

function Err({ msg }: { msg: string }) {
  return (
    <div className="flex items-center justify-center h-64 px-4 text-red-500 gap-2 text-center">
      <AlertCircle className="w-5 h-5 flex-shrink-0" /> {msg}
    </div>
  )
}
