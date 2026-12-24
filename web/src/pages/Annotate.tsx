import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ChevronLeft, ChevronRight, Save, Download, Ban,
  X, AlertCircle, CheckCircle2, Loader2, PartyPopper, MessageSquareText, NotebookPen,
} from 'lucide-react'
import { Sparkles } from 'lucide-react'
import * as api from '@/api/client'
import { useAuth } from '@/hooks/useAuth'
import { CandidateCard } from '@/components/CandidateCard'
import { CountdownTimer } from '@/components/CountdownTimer'
import { FloatingGraphPanel } from '@/components/FloatingGraphPanel'
import { ContextCard } from '@/components/ContextCard'
import { DocumentReview } from '@/components/DocumentReview'
import { FeedbackPrompt } from '@/components/FeedbackPrompt'
import { ReflectionModal } from '@/components/ReflectionModal'
import { Network } from 'lucide-react'
import { describeSemantics, hasSemanticGroup } from '@/lib/semantic'
import { Stopwatch } from '@/lib/stopwatch'
import type { Candidate, GraphData, LLMRerank, PanelName, ReviewInfo, RowFeedback, SessionConfig } from '@/types'

const DEFAULT_AUTO_SELECT_SECS = 5

// A mention can map to several correct CUIs — selections are stored pipe-joined
// (e.g. "C0024109|C0024117"). "NIL" and "" are single-valued sentinels.
const parseIds = (v?: string): string[] =>
  v && v !== 'NIL' ? v.split('|').map(s => s.trim()).filter(Boolean) : []

// "provider/model" when the accepted selection includes the LLM's pick (for any KB),
// else "" (the LLM did not produce the final annotation — e.g. a manual override).
function computeLlmUsed(
  selections: Record<string, string>,
  candidates: Record<string, { llm: LLMRerank | null }>,
  cfg?: SessionConfig,
): string {
  if (!cfg?.enable_llm_rerank) return ''
  for (const kb of cfg.kbs) {
    const llm = candidates[kb.name]?.llm
    if (llm && !llm.error && llm.entity_id && parseIds(selections[kb.name]).includes(llm.entity_id)) {
      return `${llm.provider ?? cfg.llm_provider ?? 'anthropic'}/${llm.model}`
    }
  }
  return ''
}

export function Annotate() {
  const { sessionName } = useParams<{ sessionName: string }>()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const { auth, user } = useAuth()

  // ── session config ─────────────────────────────────────────────────────
  const { data: cfg, isLoading: cfgLoading } = useQuery({
    queryKey: ['session', sessionName],
    queryFn: () => api.getSession(sessionName!),
    enabled: !!sessionName,
  })

  // ── progress ───────────────────────────────────────────────────────────
  const { data: progress, isLoading: progressLoading } = useQuery({
    queryKey: ['progress', sessionName],
    queryFn: () => api.getProgress(sessionName!),
    enabled: !!sessionName,
  })

  // ── per-decision feedback (Annotation Guide Sec. 8) ───────────────────
  const collectFeedback = !!cfg?.collect_feedback
  // C4 (LLM shown) adds a 10th hint: "The AI suggestion and its explanation".
  const aiHint = !!cfg?.enable_llm_rerank
  const { data: feedbackOptions } = useQuery({
    queryKey: ['feedback-options', aiHint],
    queryFn: () => api.getFeedbackOptions(aiHint),
    enabled: collectFeedback,
    staleTime: Infinity,
  })
  const { data: reflection } = useQuery({
    queryKey: ['reflection', sessionName],
    queryFn: () => api.getReflection(sessionName!),
    enabled: collectFeedback && !!sessionName,
  })
  // After a save, the row waits here for its hint + confidence before moving
  // on to `then` — so the prompt never counts toward the next row's timing.
  type Then = number | 'stay' | 'finish'
  const [pendingFeedback, setPendingFeedback] =
    useState<{ idx: number; term: string; then: Then; initial?: RowFeedback | null } | null>(null)
  const [showReflection, setShowReflection] = useState(false)

  // ── row navigation ─────────────────────────────────────────────────────
  const [rowIdx, setRowIdx] = useState<number>(0)
  const initialJumpDone = useRef(false)

  useEffect(() => {
    // Only jump to resume_idx once on mount — never again, even if progress
    // refetches (e.g. after a save), so manual Prev navigation to row 0 is safe.
    if (initialJumpDone.current || !progress) return
    initialJumpDone.current = true
    // A finished review queue resumes on its last row, not on an auto row.
    const q = progress.queue
    if (q?.length && progress.resume_idx >= progress.total) setRowIdx(q[q.length - 1])
    else setRowIdx(Math.min(progress.resume_idx, progress.total - 1))
  }, [progress])

  const total = progress?.total ?? 0
  const done  = progress?.done  ?? 0
  const pct   = total > 0 ? (done / total) * 100 : 0
  // ── review queue (mode C) ──────────────────────────────────────────────
  // The AI pre-annotated every row; the human only visits `queue` (review +
  // spot-check rows, input order). Absent for every other kind of session.
  const queue = progress?.queue ?? null
  const reviewSession = queue !== null
  const queuePos = queue ? queue.indexOf(rowIdx) : -1
  const acceptedByAI = queue ? total - queue.length : 0
  // review_mode on but nothing routed yet: eval/preannotate.py has not run.
  const queueEmpty = queue !== null && queue.length === 0
  // Where Next / Prev go from `idx`: the adjacent row, or the adjacent queue row.
  const nextTarget = (idx: number): number | 'finish' => {
    if (!queue) return idx >= total - 1 ? 'finish' : idx + 1
    return queue.find(q => q > idx) ?? 'finish'
  }
  const prevTarget = (idx: number): number | null => {
    if (!queue) return idx > 0 ? idx - 1 : null
    for (let k = queue.length - 1; k >= 0; k--) if (queue[k] < idx) return queue[k]
    return null
  }
  const pctLabel = total > 0
    ? pct < 1 ? `${done} annotated · <1%` : `${done} annotated · ${Math.round(pct)}%`
    : '0 annotated'

  // ── current row ────────────────────────────────────────────────────────
  const { data: rowData, isLoading: rowLoading } = useQuery({
    queryKey: ['row', sessionName, rowIdx],
    queryFn: () => api.getRow(sessionName!, rowIdx),
    enabled: !!sessionName && total > 0 && !queueEmpty,
  })

  // Mode C auto row (reached via Jump to): the AI's answer stands and the
  // server refuses saves, so it is shown read-only and Next/Prev never save it.
  // Debug: the gold concept ids of the row being shown (empty unless the session shows gold).
  const goldIds = rowData?.idx === rowIdx && rowData.debug_gold ? parseIds(rowData.debug_gold) : []
  const aiLocked = reviewSession && rowData?.idx === rowIdx && !!rowData.ai_accepted
  const aiLockedRef = useRef(false)
  aiLockedRef.current = aiLocked

  type KBCandidates = { dense: Candidate[]; lexical: Candidate[]; llm: LLMRerank | null }

  // ── per-row state (resets on row change) ───────────────────────────────
  const [selections, setSelections] = useState<Record<string, string>>({})
  const [savedAnnotations, setSavedAnnotations] = useState<Record<string, string>>({})
  const [candidates, setCandidates] = useState<Record<string, KBCandidates>>({})
  const [graphs, setGraphs] = useState<Record<string, GraphData>>({})
  const [loadingKBs, setLoadingKBs] = useState<Record<string, boolean>>({})
  const [kbErrors, setKbErrors] = useState<Record<string, string>>({})
  const [timerActive, setTimerActive] = useState(false)
  const [userInteracted, setUserInteracted] = useState(false)
  const [manualIds, setManualIds] = useState<Record<string, string>>({})
  // Result of resolving a manually typed id against the KB index, per KB.
  type Lookup = { state: 'loading' } | { state: 'done'; result: api.EntityLookup }
  const [manualLookup, setManualLookup] = useState<Record<string, Lookup | undefined>>({})
  const [warning, setWarning] = useState('')
  const [activeTab, setActiveTab] = useState(0)
  const [showDocReview, setShowDocReview] = useState(false)
  const prevRowIdx = useRef<number>(-1)
  // ── pilot study (Sec. 4.6) ─────────────────────────────────────────────
  // Wall-clock on the current row, and whether the id was typed by hand.
  // Both are reported raw; the server classifies and stamps the condition.
  const rowStartRef = useRef<number>(performance.now())
  const manualEntryRef = useRef(false)
  // The selection was changed on this visit. Unlike `userInteracted` (which also stops
  // the countdown) it stays false on a row that merely opened with a saved value.
  const touchedRef = useRef(false)
  // How long the first KB's search took; null until its list arrives.
  const searchRef = useRef<{ ms: number; failed: boolean } | null>(null)
  const awayRef = useRef(new Stopwatch())      // page hidden or out of focus
  const docViewRef = useRef(new Stopwatch())   // document view open
  const docChangedRef = useRef(false)          // the document view saved something
  const [searchTry, setSearchTry] = useState(0)   // "retry" after a failed search
  // Countdown on hold: the annotator is busy elsewhere on the page.
  const [timerHeld, setTimerHeld] = useState(false)
  // Feedback sessions: which panels were opened on this row (frozen on first
  // save server-side). The graph panel persists across rows, so it counts as
  // opened on any row that starts with it already expanded.
  const panelsRef = useRef<Set<PanelName>>(new Set())
  const graphOpenRef = useRef(false)
  const markPanel = useCallback((p: PanelName) => { panelsRef.current.add(p) }, [])

  useEffect(() => {
    const check = () => awayRef.current.set(document.hidden || !document.hasFocus())
    check()
    window.addEventListener('focus', check)
    window.addEventListener('blur', check)
    document.addEventListener('visibilitychange', check)
    return () => {
      window.removeEventListener('focus', check)
      window.removeEventListener('blur', check)
      document.removeEventListener('visibilitychange', check)
    }
  }, [])

  // Reset when row changes
  useEffect(() => {
    if (prevRowIdx.current === rowIdx) return
    prevRowIdx.current = rowIdx
    setSelections({})
    setSavedAnnotations({})
    setCandidates({})
    setKbErrors({})
    setTimerActive(false)
    setTimerHeld(false)
    setUserInteracted(false)
    setManualIds({})
    setManualLookup({})
    setWarning('')
    rowStartRef.current = performance.now()   // pilot study: time on this row
    manualEntryRef.current = false
    touchedRef.current = false
    searchRef.current = null
    awayRef.current.restart()
    docViewRef.current.restart()
    panelsRef.current = new Set(graphOpenRef.current ? ['graph'] : [])
  }, [rowIdx])

  // Populate selections from saved annotations when row data arrives
  useEffect(() => {
    if (!rowData || !cfg) return
    const hasAnnotations = Object.values(rowData.annotations).some(v => v)
    if (hasAnnotations) {
      setSelections(rowData.annotations)
      setSavedAnnotations(rowData.annotations)
      setUserInteracted(true)
    } else if (rowData.review?.route === 'review' && rowData.review.llm_id && cfg.kbs[0]) {
      // Review row: the AI's pick is pre-selected ("NIL" pre-selects NIL).
      setSelections({ [cfg.kbs[0].name]: rowData.review.llm_id })
    }
  }, [rowData?.idx])

  // Clear candidates and errors when the row changes, then fetch fresh results
  useEffect(() => {
    if (!rowData || !cfg) return
    let current = true      // a slow answer for an earlier row must not land on this one
    setCandidates({})
    setGraphs({})
    setKbErrors({})
    const searched = (kb: { name: string }, failed: boolean) => {
      if (kb.name !== cfg.kbs[0]?.name) return
      searchRef.current = { ms: Math.round(performance.now() - rowStartRef.current), failed }
    }
    cfg.kbs.forEach(kb => {
      setLoadingKBs(prev => ({ ...prev, [kb.name]: true }))
      api.getCandidates(
        sessionName!, rowData.label, kb.name,
        kb.enable_dense ?? true,
        kb.enable_lexical ?? false,
        rowData.context_text ?? null,
        rowData.idx,
      )
        .then(result => {
          if (!current) return
          searched(kb, !!result.error)
          setCandidates(prev => ({ ...prev, [kb.name]: result }))
          setLoadingKBs(prev => ({ ...prev, [kb.name]: false }))
          // The server refused to contact this KB (hosted URL guard).
          if (result.error) setKbErrors(prev => ({ ...prev, [kb.name]: result.error! }))
          // Individual-level graph: how this mention's candidates connect.
          if (cfg.enable_graph) {
            const ids = [...new Set([...result.dense, ...result.lexical].map(c => c.id))]
            if (ids.length) {
              api.getCandidateGraph(sessionName!, ids)
                .then(g => { if (current) setGraphs(prev => ({ ...prev, [kb.name]: g })) })
                .catch(() => {})
            }
          }
        })
        .catch(err => {
          if (!current) return
          searched(kb, true)
          setKbErrors(prev => ({ ...prev, [kb.name]: err.message }))
          setLoadingKBs(prev => ({ ...prev, [kb.name]: false }))
        })
    })
    return () => { current = false }
  }, [rowData?.idx, cfg, searchTry])

  // Pick best candidate: sort by score, then within tie-threshold prefer entity_type match
  const pickBest = useCallback((
    dense: Candidate[], lexical: Candidate[],
    entityType: string, threshold: number,
  ): Candidate | null => {
    const all = [...dense, ...lexical]
    if (!all.length) return null
    // Deduplicate by id, keeping highest score
    const byId = new Map<string, Candidate>()
    for (const c of all) {
      const prev = byId.get(c.id)
      if (!prev || (c.score ?? 0) > (prev.score ?? 0)) byId.set(c.id, c)
    }
    const pool = [...byId.values()].sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
    const topScore = pool[0].score ?? 0
    // Candidates within threshold of the top score
    const tied = pool.filter(c => topScore - (c.score ?? 0) <= threshold)
    if (entityType) {
      const typeMatch = tied.find(c => hasSemanticGroup(c.semantic_groups, entityType))
      if (typeMatch) return typeMatch
    }
    return pool[0]
  }, [])

  // Auto-select once per row, after candidates arrive
  useEffect(() => {
    if (userInteracted || !cfg) return
    if (cfg.enable_auto_select === false) return   // C1: no suggestion at all
    if (reviewSession || cfg.review_mode) return    // mode C: no countdown, no auto-select
    let changed = false
    const newSel = { ...selections }
    const threshold = cfg.score_tie_threshold ?? 0.02
    const entityTypeCol = cfg.entity_type_col ?? null
    cfg.kbs.forEach(kb => {
      const result = candidates[kb.name]
      if (!result || newSel[kb.name]) return
      // Prefer the LLM's grounded pick when re-ranking is enabled and succeeded.
      if (result.llm?.entity_id && !result.llm.error) {
        newSel[kb.name] = result.llm.entity_id; changed = true; return
      }
      const entityType = entityTypeCol ? (rowData?.info[entityTypeCol] ?? '') : ''
      const best = pickBest(result.dense ?? [], result.lexical ?? [], entityType, threshold)
      if (best) { newSel[kb.name] = best.id; changed = true }
    })
    if (changed) { setSelections(newSel); setTimerActive(true) }
  }, [candidates, userInteracted])

  // Stable refs so the auto-advance timeout always sees current values
  const rowIdxRef = useRef(rowIdx)
  rowIdxRef.current = rowIdx
  const selectionsRef = useRef(selections)
  selectionsRef.current = selections
  const candidatesRef = useRef(candidates)
  candidatesRef.current = candidates
  const totalRef = useRef(total)
  totalRef.current = total

  // Pilot-study signals for one save. `top1_id` is the dense rank-1 candidate,
  // matching the Acc@1 definition used throughout the paper, so a `user_override`
  // is exactly a mention the annotator moved off retrieval's first choice.
  const provenanceFor = useCallback((
    sels: Record<string, string>,
    cands: Record<string, KBCandidates>,
    interacted: boolean,
    trigger: NonNullable<api.RowProvenance['trigger']>,
  ): api.RowProvenance => {
    const kb = cfg?.kbs[0]?.name
    const dense = kb ? (cands[kb]?.dense ?? []) : []
    const arrived = !!kb && (!!cands[kb] || !!searchRef.current)
    const chosen = parseIds(kb ? sels[kb] : '')[0] ?? ''
    const rank = dense.findIndex(c => c.id === chosen)
    // What the LLM banner showed (C4). Omitted on a cache miss / error.
    const llm = kb ? cands[kb]?.llm : null
    const shown = llm && !llm.error && llm.entity_id
      ? { llm_id: llm.entity_id, llm_confidence: llm.confidence }
      : {}
    return {
      ...shown,
      elapsed_ms: Math.round(performance.now() - rowStartRef.current),
      selected_rank: rank >= 0 ? rank + 1 : null,
      top1_id: dense[0]?.id ?? '',
      user_interacted: interacted,
      manual_entry: manualEntryRef.current,
      trigger,
      candidates: arrived ? api.shownList(dense) : undefined,
      search_ms: searchRef.current?.ms,
      search_failed: searchRef.current?.failed,
      away_ms: awayRef.current.read(),
      document_view_ms: docViewRef.current.read(),
      panels: [...panelsRef.current],
    }
  }, [cfg])

  // Feedback already recorded for the row on screen (null = still needed).
  const rowFeedbackRef = useRef<RowFeedback | null>(null)
  rowFeedbackRef.current = rowData?.idx === rowIdx ? (rowData.feedback ?? null) : null
  const rowLabelRef = useRef('')
  rowLabelRef.current = rowData?.label ?? ''
  const reflectionDoneRef = useRef(false)
  reflectionDoneRef.current = !!reflection

  const proceed = (then: Then) => {
    if (then === 'stay') return
    if (then === 'finish') {
      setWarning('🎉 All rows annotated!')
      if (cfg?.collect_feedback && !reflectionDoneRef.current) setShowReflection(true)
      return
    }
    setRowIdx(then)
  }

  // Every saved decision goes through here: feedback sessions ask for the hint
  // and confidence (once per row) before navigating on.
  const afterSave = (idx: number, then: Then) => {
    if (cfg?.collect_feedback && !rowFeedbackRef.current) {
      setPendingFeedback({ idx, term: rowLabelRef.current, then })
    } else {
      proceed(then)
    }
  }

  const submitFeedback = async (hint: string, confidence: string) => {
    if (!sessionName || !pendingFeedback) return
    const { idx, then } = pendingFeedback
    await api.saveFeedback(sessionName, idx, hint, confidence)
    qc.invalidateQueries({ queryKey: ['row', sessionName, idx] })
    setPendingFeedback(null)
    proceed(then)
  }

  // Auto-advance: when the countdown fires (and the user hasn't interacted),
  // save the auto-selected annotations and move to the next row.
  // A single setTimeout keyed on `timerActive` — no double-fire, no stale closure.
  useEffect(() => {
    // Paused while Document review is open (and held for the row once it was opened, or
    // while an id is typed): it must not save or leave the row mid-correction.
    if (!timerActive || timerHeld || userInteracted || showDocReview || !cfg || !sessionName) return
    const secs = cfg.auto_select_secs ?? DEFAULT_AUTO_SELECT_SECS
    if (secs === 0) return
    const t = setTimeout(async () => {
      const idx  = rowIdxRef.current
      const sels = selectionsRef.current
      if (Object.keys(sels).length === 0) return
      setTimerActive(false)
      try {
        await api.saveRow(sessionName, idx, sels, computeLlmUsed(sels, candidatesRef.current, cfg),
          provenanceFor(sels, candidatesRef.current, false, 'countdown'))
        qc.invalidateQueries({ queryKey: ['progress', sessionName] })
        qc.invalidateQueries({ queryKey: ['row', sessionName, idx] })
        afterSave(idx, idx < totalRef.current - 1 ? idx + 1 : 'finish')
      } catch (_) { /* silent */ }
    }, secs * 1000)
    return () => clearTimeout(t)
  }, [timerActive, timerHeld, userInteracted, showDocReview])

  // ── actions ────────────────────────────────────────────────────────────
  const kbNames = cfg?.kbs.map(k => k.name) ?? []
  const allFilled = kbNames.length > 0 && kbNames.every(kb => selections[kb])

  // Toggle a candidate in/out of the (possibly multi-valued) selection for a KB.
  // NIL replaces everything; picking a real id clears a prior NIL.
  const select = useCallback((kb: string, id: string) => {
    if (aiLockedRef.current) return
    setSelections(prev => {
      if (id === 'NIL') return { ...prev, [kb]: 'NIL' }
      const cur = parseIds(prev[kb])
      const next = cur.includes(id) ? cur.filter(x => x !== id) : [...cur, id]
      const joined = next.join('|')
      const n = { ...prev }
      if (joined) n[kb] = joined
      else delete n[kb]
      return n
    })
    touchedRef.current = true
    setUserInteracted(true)
    setTimerActive(false)
    setWarning('')
  }, [])

  const markNIL = (kb: string) => {
    select(kb, 'NIL')
  }

  // Resolve a typed id against the index before accepting it. A miss is not an
  // error: ~40% of MedMentions gold concepts are not indexed, so the annotator
  // is told and can still commit the id deliberately.
  const resolveManualId = async (kb: string, id: string) => {
    if (!sessionName || !id) return
    markPanel('lookup')
    setManualLookup(prev => ({ ...prev, [kb]: { state: 'loading' } }))
    try {
      const result = await api.lookupEntity(sessionName, kb, id)
      setManualLookup(prev => ({ ...prev, [kb]: { state: 'done', result } }))
      if (result.found) {
        manualEntryRef.current = true
        select(kb, result.id)
        setManualIds(prev => ({ ...prev, [kb]: '' }))
      }
    } catch (e: any) {
      setManualLookup(prev => ({
        ...prev,
        [kb]: { state: 'done', result: { found: false, id, message: e.message } },
      }))
    }
  }

  const useManualIdAnyway = (kb: string, id: string) => {
    manualEntryRef.current = true
    select(kb, id)
    setManualIds(prev => ({ ...prev, [kb]: '' }))
    setManualLookup(prev => ({ ...prev, [kb]: undefined }))
  }

  const clearSel = (kb: string) => {
    if (aiLocked) return
    setSelections(prev => { const n = { ...prev }; delete n[kb]; return n })
    touchedRef.current = true
    setUserInteracted(true)
    setTimerActive(false)
  }

  const saveRow = async (trigger: 'next' | 'prev') => {
    if (!sessionName) return
    // In the review queue every save is an explicit Next press, never a countdown.
    await api.saveRow(sessionName, rowIdx, selections, computeLlmUsed(selections, candidates, cfg),
      provenanceFor(selections, candidates, touchedRef.current || reviewSession, trigger))
    qc.invalidateQueries({ queryKey: ['progress', sessionName] })
    qc.invalidateQueries({ queryKey: ['row', sessionName, rowIdx] })
  }

  // Back from the document view: if it changed this row, show and keep the new value.
  // Otherwise the next save would write the old one over it.
  const closeDocReview = async () => {
    docViewRef.current.set(false)
    setShowDocReview(false)
    if (!docChangedRef.current || !sessionName) return
    docChangedRef.current = false
    const idx = rowIdx
    let row: Awaited<ReturnType<typeof api.getRow>>
    try { row = await api.getRow(sessionName, idx) } catch {
      setWarning('Could not reload this row after the document view. Reload the page before you go on.')
      return
    }
    const changed = kbNames.some(kb => (row.annotations[kb] ?? '') !== (savedAnnotations[kb] ?? ''))
    if (!changed || rowIdxRef.current !== idx) return
    touchedRef.current = false
    setSavedAnnotations(row.annotations)
    setSelections(Object.fromEntries(Object.entries(row.annotations).filter(([, v]) => v)))
    setUserInteracted(Object.values(row.annotations).some(v => v))
  }

  const goNext = async () => {
    if (aiLocked) {           // read-only: move along the queue, never save
      const t = nextTarget(rowIdx)
      if (t === 'finish') setWarning('No more rows to check after this one.')
      else setRowIdx(t)
      return
    }
    if (!allFilled) {
      const pending = kbNames.filter(kb => !selections[kb])
      setWarning(`Select an option for: ${pending.join(', ')}`)
      return
    }
    setTimerActive(false)   // a pending countdown must not save this row again
    await saveRow('next')
    afterSave(rowIdx, nextTarget(rowIdx))
  }

  const goPrev = async () => {
    const target = prevTarget(rowIdx)
    if (target === null) return
    // An untouched row only holds a suggestion (the AI's in the review queue, the
    // search's or Auto-match's in a study): going back must not record it as decided.
    const untouched = reviewSession
      ? !userInteracted && !Object.values(savedAnnotations).some(v => v)
      : !!cfg?.study_condition && !touchedRef.current
    if (!allFilled || untouched || aiLocked) { setRowIdx(target); return }
    setTimerActive(false)
    await saveRow('prev')
    afterSave(rowIdx, target)
  }

  // phone layout: mention and candidates share one scroller, so a new row starts at its top
  const bodyRef = useRef<HTMLDivElement>(null)
  useEffect(() => { bodyRef.current?.scrollTo?.({ top: 0 }) }, [rowIdx])

  // keyboard shortcuts
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (['INPUT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return
      if (pendingFeedback || showReflection || showDocReview) return   // modal owns the keyboard
      if (e.key === 'ArrowRight' || e.key === 'n') goNext()
      if (e.key === 'ArrowLeft'  || e.key === 'p') goPrev()
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [allFilled, rowIdx, selections, userInteracted, savedAnnotations, pendingFeedback, showReflection, showDocReview])

  // ── render guards ──────────────────────────────────────────────────────
  if (!cfgLoading && !cfg) return <Err msg="Session not found" />
  if (queueEmpty) return (
    <div className="flex items-center justify-center h-64 text-gray-600 gap-2" data-testid="queue-empty">
      <AlertCircle className="w-5 h-5 text-amber-500" />
      <span>
        No rows to review yet — run <code className="bg-gray-100 rounded px-1">eval/preannotate.py</code> for this session first.
      </span>
    </div>
  )

  return (
    <div className="relative flex flex-col h-[calc(100dvh-56px-var(--notice-h,0px))]">

      {/* ── DEBUG MODE BANNER ───────────────────────────────────────────────
          Deliberately loud and impossible to miss. Any row saved while this is
          showing is stamped `_debug_gold_shown` and excluded from the study's
          accuracy numbers by eval/analyze_study.py. */}
      {cfg?.debug_show_gold && (
        <div className="flex-shrink-0 bg-red-600 text-white px-6 max-md:px-3 py-2.5 border-b-4 border-red-800 animate-pulse">
          <div className="max-w-4xl mx-auto flex items-center gap-3">
            <AlertCircle className="w-5 h-5 flex-shrink-0" />
            <div className="text-sm leading-tight">
              <span className="font-bold uppercase tracking-wide">Debug mode — gold answer visible.</span>{' '}
              {cfg.study_condition
                ? 'Rows saved now are marked contaminated and will NOT count toward the study. '
                : "Don't use annotations saved now as unbiased results. "}
              Turn off “Show the gold answer” in the session settings before annotating for real.
            </div>
          </div>
        </div>
      )}

      {/* ── sticky top bar ──────────────────────────────────────────────── */}
      <div className="bg-white border-b border-gray-200 px-6 py-3 max-md:px-3 max-md:py-2 flex-shrink-0">
        <div className="max-w-4xl mx-auto">
          <div className="flex items-center justify-between mb-2 max-md:flex-col max-md:items-stretch max-md:gap-2">
            <div className="flex items-center gap-4 max-md:flex-wrap max-md:gap-x-3 max-md:gap-y-1">
              {progressLoading || cfgLoading ? (
                <>
                  <div className="h-4 w-24 bg-gray-200 rounded animate-pulse" />
                  <div className="h-4 w-32 bg-gray-200 rounded animate-pulse" />
                  <div className="h-5 w-20 bg-gray-100 rounded animate-pulse" />
                </>
              ) : reviewSession ? (
                <>
                  <span className="text-xs font-semibold text-violet-700 bg-violet-50 border border-violet-200 rounded-full px-2.5 py-0.5">
                    Review queue
                  </span>
                  <span className="text-sm font-semibold text-gray-900">
                    {queuePos >= 0 ? queuePos + 1 : '–'} of {queue!.length} to check
                  </span>
                  <span className="text-sm text-gray-500">
                    Row {rowIdx + 1} <span className="text-gray-400">/ {total}</span>
                  </span>
                  <span className="text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-full px-2.5 py-0.5">
                    {acceptedByAI} accepted by AI
                  </span>
                  <span className="text-xs text-gray-400 bg-gray-100 rounded px-2 py-0.5">
                    {auth && user ? user.name : cfg!.annotator}
                  </span>
                </>
              ) : (
                <>
                  <span className="text-sm font-semibold text-gray-900">
                    Row {rowIdx + 1} <span className="text-gray-400 font-normal">/ {total}</span>
                  </span>
                  <span className="text-sm text-gray-500">{pctLabel}</span>
                  <span className="text-xs text-gray-400 bg-gray-100 rounded px-2 py-0.5">
                    {auth && user ? user.name : cfg!.annotator}
                  </span>
                </>
              )}
            </div>
            <div className="flex items-center gap-2 max-md:flex-wrap">
              <span className="text-xs text-gray-400 max-md:hidden">Jump to</span>
              <input
                type="number"
                min={1}
                max={total}
                aria-label="Jump to row"
                value={rowIdx + 1}
                onChange={e => setRowIdx(Math.max(0, Math.min(total - 1, +e.target.value - 1)))}
                className="w-16 input text-center py-1 text-xs"
              />
              {collectFeedback && (
                <button
                  className="btn-secondary text-xs py-1"
                  onClick={() => setShowReflection(true)}
                  title="Rank the hints by usefulness for this session"
                >
                  <NotebookPen className="w-3.5 h-3.5" /> Reflection
                  {reflection && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />}
                </button>
              )}
              {cfg?.enable_graph && cfg?.doc_id_col && rowData?.doc_progress && (
                <button
                  className="btn-secondary text-xs py-1"
                  onClick={() => {
                    markPanel('document_review')
                    setTimerHeld(true)      // the countdown must not save rows behind the view
                    docViewRef.current.set(true)
                    setShowDocReview(true)
                  }}
                  title="Review & rearrange this document's selections on the graph"
                >
                  <Network className="w-3.5 h-3.5" /> Review document
                </button>
              )}
              <button className="btn-secondary text-xs py-1" onClick={() => api.exportCSV(sessionName!)}>
                <Download className="w-3.5 h-3.5" /> <span className="max-md:sr-only">CSV</span>
              </button>
            </div>
          </div>
          {/* progress bar */}
          <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-brand-500 rounded-full transition-all duration-500"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      </div>

      {/* ── two-column body ──────────────────────────────────────────────── */}
      <div ref={bodyRef} className="flex-1 overflow-hidden flex gap-0 max-md:flex-col max-md:overflow-y-auto">
        {(cfgLoading || progressLoading) && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/60 z-10 pointer-events-none">
            <Loader2 className="w-8 h-8 animate-spin text-brand-500" />
          </div>
        )}

        {/* ── LEFT: entity + context (sticky, scrolls independently) ─────── */}
        <div className="w-[42%] border-r border-gray-200 overflow-y-auto max-md:w-full max-md:border-r-0 max-md:overflow-visible">
          <div className="px-5 py-5 space-y-4 max-md:px-3 max-md:pt-3 max-md:pb-0 max-md:space-y-3">

            {/* entity label card */}
            <div className="card p-4">
              {rowLoading ? (
                <div className="h-8 bg-gray-100 rounded animate-pulse w-1/2" />
              ) : (
                <>
                  <p className="text-2xl max-md:text-xl font-bold text-gray-900 break-words">{rowData?.label}</p>
                  <p className="text-xs text-gray-400 mt-1">
                    label column: <code className="bg-gray-100 rounded px-1">{rowData?.label_column}</code>
                  </p>
                  {rowData && Object.keys(rowData.info).length > 0 && (
                    <div className="flex flex-wrap gap-2 mt-3">
                      {Object.entries(rowData.info).map(([k, v]) => (
                        <span key={k} className="text-xs bg-gray-100 text-gray-600 rounded-full px-3 py-1">
                          <span className="font-medium">{k}:</span> {v}
                        </span>
                      ))}
                    </div>
                  )}
                  {/* DEBUG ONLY — the answer. Red so it can never be mistaken
                      for part of the normal annotation UI. */}
                  {rowData?.debug_gold != null && (() => {
                    // Where a miss comes from: gold absent from the index is a
                    // coverage failure; gold present but unranked is a recall
                    // failure; gold in the shown list is a ranking failure.
                    const denseIds = (cfg?.kbs ?? []).flatMap(k =>
                      (candidates[k.name]?.dense ?? []).map(c => c.id))
                    // Is what is selected for this row the gold answer?
                    const chosen = parseIds(selections[cfg?.kbs?.[0]?.name ?? ''])
                    const verdict = !goldIds.length || !chosen.length ? null
                      : chosen.length === goldIds.length && goldIds.every(g => chosen.includes(g))
                    return (
                      <div className="mt-3 border-2 border-red-500 bg-red-50 rounded-lg px-3 py-2 space-y-2">
                        <div>
                          <p className="text-[10px] font-bold uppercase tracking-widest text-red-600">
                            Debug · gold answer
                          </p>
                          <code className="text-sm font-mono font-bold text-red-700 break-all">
                            {rowData.debug_gold || '(no gold)'}
                          </code>
                          {verdict != null && (
                            <p className={`text-[11px] font-semibold mt-0.5 ${verdict ? 'text-emerald-700' : 'text-amber-800'}`}>
                              {verdict ? 'your selection matches the gold ✓' : 'your selection differs from the gold ✗'}
                            </p>
                          )}
                        </div>

                        {(rowData.debug_gold_info ?? []).map(g => {
                          const rank = denseIds.indexOf(g.id)
                          return (
                            <div key={g.id} className="border-t border-red-200 pt-1.5">
                              {g.found === true ? (
                                <>
                                  <p className="text-xs font-semibold text-red-800">
                                    {g.label}{' '}
                                    <span className="font-normal text-red-600">· in index</span>
                                  </p>
                                  {describeSemantics(g.semantic_groups, g.semantic_types) && (
                                    <p className="text-[11px] text-red-600">
                                      {describeSemantics(g.semantic_groups, g.semantic_types)}
                                      {g.n_aliases ? ` · ${g.n_aliases} aliases` : ''}
                                    </p>
                                  )}
                                  <p className="text-[11px] font-semibold mt-0.5">
                                    {rank === 0 ? (
                                      <span className="text-emerald-700">retrieved at rank 1 ✓</span>
                                    ) : rank > 0 ? (
                                      <span className="text-amber-700">
                                        retrieved at rank {rank + 1} — RANKING failure
                                      </span>
                                    ) : (
                                      <span className="text-amber-800">
                                        indexed but NOT retrieved — recall failure
                                      </span>
                                    )}
                                  </p>
                                  {g.definition && (
                                    <p className="text-[11px] text-red-500 mt-0.5 line-clamp-2">{g.definition}</p>
                                  )}
                                </>
                              ) : g.found === false ? (
                                <p className="text-xs font-semibold text-red-800">
                                  <code className="font-mono">{g.id}</code> — NOT IN INDEX
                                  <span className="block font-normal text-[11px] text-red-600">
                                    coverage failure · unreachable by any reranking
                                  </span>
                                </p>
                              ) : (
                                <>
                                  <p className="text-[11px] text-red-500">
                                    <code className="font-mono">{g.id}</code> · lookup failed: {g.error}
                                  </p>
                                  <p className="text-[11px] font-semibold text-red-700">
                                    {rank >= 0 ? `retrieved at rank ${rank + 1}` : 'not in the retrieved list'}
                                  </p>
                                </>
                              )}
                            </div>
                          )
                        })}

                        {cfg?.study_condition && (
                          <p className="text-[10px] text-red-500">
                            this row will be excluded from study results
                          </p>
                        )}
                      </div>
                    )
                  })()}
                  {rowData?.doc_progress && rowData.doc_progress.total > 0 && (() => {
                    const dp = rowData.doc_progress!
                    const dpct = Math.round((dp.done / dp.total) * 100)
                    const complete = dp.done >= dp.total
                    return (
                      <div className="mt-3 pt-3 border-t border-gray-100">
                        <div className="flex items-center justify-between mb-1.5">
                          <p className="text-xs font-semibold text-gray-400 uppercase tracking-wide">
                            Document
                            {dp.position != null && (
                              <span className="ml-1 text-gray-400 font-normal normal-case">
                                · entity {dp.position} of {dp.total}
                              </span>
                            )}
                          </p>
                          <span className={`text-xs font-semibold tabular-nums ${complete ? 'text-emerald-600' : 'text-gray-500'}`}>
                            {dp.done} / {dp.total} annotated{complete ? ' ✓' : ''}
                          </span>
                        </div>
                        <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${complete ? 'bg-emerald-500' : 'bg-brand-500'}`}
                            style={{ width: `${dpct}%` }}
                          />
                        </div>
                        <p className="text-[11px] text-gray-400 mt-1 font-mono">{dp.doc_id}</p>
                      </div>
                    )
                  })()}
                  {Object.keys(savedAnnotations).length > 0 && (
                    <div className="mt-3 pt-3 border-t border-gray-100">
                      <p className="text-xs font-semibold text-gray-400 uppercase tracking-wide mb-2">Last annotation</p>
                      <div className="flex flex-wrap gap-2">
                        {Object.entries(savedAnnotations).map(([kb, id]) => id ? (
                          <span key={kb} className="text-xs bg-amber-50 text-amber-700 border border-amber-200 rounded-full px-3 py-1">
                            <span className="font-medium">{kb}:</span> <code className="font-mono">{id}</code>
                          </span>
                        ) : null)}
                      </div>
                      {collectFeedback && feedbackOptions && (() => {
                        const f = rowData?.feedback
                        const label = (list: { code: string; label: string }[], code?: string) =>
                          list.find(o => o.code === code)?.label ?? code
                        return (
                          <button
                            className={`mt-2 inline-flex items-center gap-1.5 text-xs rounded-full px-3 py-1 border ${
                              f ? 'bg-gray-50 text-gray-600 border-gray-200 hover:border-brand-300'
                                : 'bg-amber-50 text-amber-700 border-amber-300 hover:border-amber-400'
                            }`}
                            title={f ? 'Change the hint or confidence for this decision' : 'This decision has no feedback yet'}
                            onClick={() => setPendingFeedback({
                              idx: rowIdx, term: rowData?.label ?? '', then: 'stay', initial: f,
                            })}
                          >
                            <MessageSquareText className="w-3.5 h-3.5" />
                            {f
                              ? <>{label(feedbackOptions.hints, f.hint)} · {label(feedbackOptions.confidence, f.confidence)}</>
                              : <>Feedback missing — add</>}
                          </button>
                        )
                      })()}
                    </div>
                  )}
                </>
              )}
            </div>

            {/* context passage */}
            {!rowLoading && rowData?.context_text && (
              <ContextCard
                text={rowData.context_text}
                label={rowData.label}
                span={rowData.entity_span ?? null}
              />
            )}
          </div>
        </div>

        {/* ── RIGHT: KB candidates (scrolls independently) ────────────────── */}
        <div className="flex-1 overflow-y-auto max-md:flex-none max-md:overflow-visible">
          <div className="px-5 py-5 space-y-4 max-md:px-3 max-md:pt-3 max-md:pb-20">

            {/* KB tabs */}
            {cfg && cfg.kbs.length > 1 && (
              <div className="flex gap-1 border-b border-gray-200 max-md:overflow-x-auto">
                {cfg.kbs.map((kb, i) => (
                  <button
                    key={kb.name}
                    onClick={() => setActiveTab(i)}
                    className={`px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors ${
                      activeTab === i
                        ? 'border-brand-500 text-brand-700'
                        : 'border-transparent text-gray-500 hover:text-gray-700'
                    }`}
                  >
                    {kb.name}
                    {selections[kb.name] && (
                      <CheckCircle2 className="w-3.5 h-3.5 inline ml-1.5 text-emerald-500" />
                    )}
                  </button>
                ))}
              </div>
            )}

            {/* countdown timer — single instance, outside KB loop */}
            {cfg && !reviewSession && (
            <CountdownTimer
              key={rowIdx}
              seconds={cfg.auto_select_secs ?? DEFAULT_AUTO_SELECT_SECS}
              active={timerActive && !timerHeld && !userInteracted && !showDocReview}
              onDismiss={() => { setTimerActive(false); setUserInteracted(true) }}
            />
            )}

            {aiLocked && (
              <div className="flex items-center gap-2 bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-lg px-3 py-2 text-sm"
                   data-testid="ai-accepted-note">
                <CheckCircle2 className="w-4 h-4 flex-shrink-0" />
                Accepted by the AI — not part of your review queue.
              </div>
            )}

            {/* KB panel */}
            {cfg && cfg.kbs.map((kb, i) => (
              <div key={kb.name}
                   className={cfg.kbs.length > 1 && i !== activeTab ? 'hidden'
                     : aiLocked ? 'space-y-3 pointer-events-none opacity-60' : 'space-y-3'}
                   aria-disabled={aiLocked || undefined}>
                {/* selection status + actions */}
                <div className="flex items-center gap-3 max-sm:flex-wrap">
                  {parseIds(selections[kb.name]).length > 0 ? (
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="flex items-center gap-1 text-sm font-medium text-emerald-700">
                        <CheckCircle2 className="w-4 h-4" /> Selected:
                      </span>
                      {parseIds(selections[kb.name]).map(id => (
                        <span key={id} className="inline-flex items-center gap-1 text-xs bg-emerald-50 border border-emerald-200 text-emerald-700 rounded-full pl-2 pr-1 py-0.5">
                          <code className="font-mono">{id}</code>
                          <button
                            onClick={() => select(kb.name, id)}
                            className="hover:text-emerald-900"
                            title="Remove"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </span>
                      ))}
                    </div>
                  ) : selections[kb.name] === 'NIL' ? (
                    <span className="flex items-center gap-1 text-sm font-medium text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5">
                      <Ban className="w-4 h-4" /> NIL (no match)
                    </span>
                  ) : (
                    <span className="text-sm text-gray-400 italic">No selection yet — click one or more candidates</span>
                  )}
                  <div className="ml-auto flex items-center gap-2">
                    <button className="btn-danger text-xs py-1.5" onClick={() => markNIL(kb.name)}>
                      <Ban className="w-3.5 h-3.5" /> NIL
                    </button>
                    <button
                      className="btn-secondary text-xs py-1.5"
                      onClick={() => clearSel(kb.name)}
                      disabled={!selections[kb.name]}
                    >
                      <X className="w-3.5 h-3.5" /> Clear
                    </button>
                  </div>
                </div>

                {/* review queue: the AI's pre-annotation (review rows only —
                    a spot-check row shows nothing AI-related) */}
                {i === 0 && rowData?.idx === rowIdx && rowData.review?.route === 'review' && (
                  <ReviewBanner
                    review={rowData.review}
                    saved={Object.values(savedAnnotations).some(v => v)}
                  />
                )}

                {/* LLM re-rank pick — never in the review queue, where it would
                    leak the AI's answer onto spot-check rows */}
                {!reviewSession && candidates[kb.name]?.llm && (() => {
                  const r = candidates[kb.name]!
                  const pick = [...(r.dense ?? []), ...(r.lexical ?? [])]
                    .find(c => c.id === r.llm!.entity_id)
                  return <LLMPickBanner llm={r.llm!} label={pick?.label} precomputed={!!cfg.llm_cache_only} />
                })()}

                {/* candidates */}
                {loadingKBs[kb.name] && (
                  <div className="flex items-center justify-center py-12 text-gray-400 gap-2">
                    <Loader2 className="w-5 h-5 animate-spin" /> Fetching candidates…
                  </div>
                )}
                {kbErrors[kb.name] && (
                  <div className="flex items-center gap-2 text-sm text-red-600 bg-red-50 border border-red-200 rounded-lg px-4 py-3">
                    <AlertCircle className="w-4 h-4 flex-shrink-0" />
                    <span>Query failed: {kbErrors[kb.name]}</span>
                    <button
                      className="ml-auto text-xs underline"
                      onClick={() => setSearchTry(n => n + 1)}
                    >
                      retry
                    </button>
                  </div>
                )}
                {!loadingKBs[kb.name] && candidates[kb.name] && (!kbErrors[kb.name]
                  || candidates[kb.name].dense.length + candidates[kb.name].lexical.length > 0) && (() => {
                  const result = candidates[kb.name]
                  const denseCands = result?.dense ?? []
                  const lexicalCands = result?.lexical ?? []
                  const showBoth = denseCands.length > 0 && lexicalCands.length > 0
                  const reviewPick = i === 0 && rowData?.idx === rowIdx && rowData.review?.route === 'review'
                    ? rowData.review.llm_id : null
                  const aiPickId = reviewSession ? reviewPick
                    : result?.llm && !result.llm.error ? result.llm.entity_id : null
                  const renderList = (list: Candidate[], listLabel: string, labelClass: string) => (
                    <div>
                      {showBoth && (
                        <p className={`text-xs font-semibold uppercase tracking-wide mb-2 ${labelClass}`}>{listLabel}</p>
                      )}
                      <div className="space-y-2">
                        {list.map((c, j) => (
                          <CandidateCard
                            key={c.id + j}
                            candidate={c}
                            rank={j + 1}
                            selected={parseIds(selections[kb.name]).includes(c.id)}
                            onSelect={id => select(kb.name, id)}
                            onPanelOpen={markPanel}
                            aiPick={!!aiPickId && c.id === aiPickId}
                            gold={goldIds.includes(c.id)}
                          />
                        ))}
                      </div>
                    </div>
                  )
                  return (
                    <div className="space-y-5">
                      {denseCands.length > 0 && renderList(denseCands, 'Dense search (FAISS)', 'text-brand-600')}
                      {lexicalCands.length > 0 && renderList(lexicalCands, 'Lexical search (BM25 + n-gram)', 'text-violet-600')}
                    </div>
                  )
                })()}

                {/* manual id */}
                <div className="pt-1 space-y-2">
                  <div className="flex gap-2">
                    <input
                      className="input text-sm flex-1"
                      placeholder="Or enter a KB id manually…"
                      value={manualIds[kb.name] ?? ''}
                      onChange={e => {
                        setTimerHeld(true)   // not while someone is typing
                        setManualIds(prev => ({ ...prev, [kb.name]: e.target.value }))
                        setManualLookup(prev => ({ ...prev, [kb.name]: undefined }))
                      }}
                      onKeyDown={e => {
                        if (e.key === 'Enter' && manualIds[kb.name]?.trim()) {
                          resolveManualId(kb.name, manualIds[kb.name].trim())
                        }
                      }}
                    />
                    <button
                      className="btn-secondary text-sm"
                      disabled={!manualIds[kb.name]?.trim() || manualLookup[kb.name]?.state === 'loading'}
                      onClick={() => resolveManualId(kb.name, manualIds[kb.name].trim())}
                    >
                      {manualLookup[kb.name]?.state === 'loading' ? '…' : 'Look up'}
                    </button>
                  </div>

                  {/* Resolved against the index: found -> what it is; missing ->
                      say so plainly, but still allow a deliberate commit. */}
                  {(() => {
                    const lk = manualLookup[kb.name]
                    if (!lk || lk.state === 'loading') return null
                    const r = lk.result
                    if (r.found) return (
                      <div className="border border-emerald-300 bg-emerald-50 rounded-lg px-3 py-2">
                        <div className="flex items-center gap-2 max-sm:flex-wrap">
                          <CheckCircle2 className="w-4 h-4 text-emerald-600 flex-shrink-0" />
                          <span className="text-sm font-semibold text-emerald-800">{r.label}</span>
                          <code className="text-xs font-mono text-emerald-700">{r.id}</code>
                        </div>
                        {describeSemantics(r.semantic_groups, r.semantic_types) && (
                          <p className="text-xs text-emerald-700 mt-1">
                            {describeSemantics(r.semantic_groups, r.semantic_types)}
                          </p>
                        )}
                        {r.aliases?.length > 1 && (
                          <p className="text-xs text-emerald-600 mt-1">
                            {r.aliases.length} aliases: {r.aliases.slice(0, 4).join(', ')}
                            {r.aliases.length > 4 ? ' …' : ''}
                          </p>
                        )}
                        {r.definition && (
                          <p className="text-xs text-emerald-700 mt-1 line-clamp-3">{r.definition}</p>
                        )}
                      </div>
                    )
                    return (
                      <div className="border border-amber-400 bg-amber-50 rounded-lg px-3 py-2">
                        <div className="flex items-start gap-2 max-sm:flex-wrap">
                          <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
                          <div className="flex-1">
                            <p className="text-sm font-semibold text-amber-800">Not in the index</p>
                            <p className="text-xs text-amber-700">{r.message}</p>
                            <p className="text-xs text-amber-600 mt-1">
                              Check for a typo — or commit it anyway if the concept is genuinely
                              absent from the dictionary.
                            </p>
                          </div>
                          <button
                            className="btn-secondary text-xs flex-shrink-0"
                            onClick={() => useManualIdAnyway(kb.name, r.id)}
                          >
                            Use anyway
                          </button>
                        </div>
                      </div>
                    )
                  })()}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* ── sticky footer ────────────────────────────────────────────────── */}
      <div className="bg-white border-t border-gray-200 px-6 py-3 max-md:px-3 max-md:pt-2 max-md:pb-[max(0.5rem,env(safe-area-inset-bottom))] flex-shrink-0">
        <div className="flex items-center gap-3 max-md:flex-col max-md:items-stretch max-md:gap-2">

          {/* warning */}
          {warning && (
            <div className="flex items-center gap-2 text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5 flex-1">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              {warning}
            </div>
          )}
          {!warning && (
            <div className="flex-1 text-xs text-gray-400 max-md:hidden">
              Tip: <kbd className="bg-gray-100 rounded px-1">→</kbd> Next &nbsp;
              <kbd className="bg-gray-100 rounded px-1">←</kbd> Prev
            </div>
          )}

          <div className="flex items-center gap-2 flex-shrink-0 max-md:[&>button]:flex-1 max-md:[&>button]:justify-center max-md:[&>button]:px-2 max-md:[&>button]:gap-1">
            <button className="btn-secondary" onClick={goPrev} disabled={prevTarget(rowIdx) === null}>
              <ChevronLeft className="w-4 h-4" /> {reviewSession ? 'Prev in queue' : 'Prev'}
            </button>
            <button className="btn-secondary" onClick={goNext} disabled={!allFilled || aiLocked}>
              <Save className="w-4 h-4" /> Save
            </button>
            <button className="btn-primary" onClick={goNext}>
              {nextTarget(rowIdx) === 'finish' ? (
                <><PartyPopper className="w-4 h-4" /> Finish</>
              ) : (
                <>{reviewSession ? 'Next in queue' : 'Next'} <ChevronRight className="w-4 h-4" /></>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* floating, collapsible candidate graph (active KB) */}
      {(() => {
        const activeKb = cfg?.kbs?.[cfg.kbs.length > 1 ? activeTab : 0]
        if (!activeKb) return null
        return (
          <FloatingGraphPanel
            data={graphs[activeKb.name]}
            selectedId={parseIds(selections[activeKb.name])[0]}
            onSelect={id => select(activeKb.name, id)}
            title="Candidate graph (Neo4j)"
            onOpenChange={open => { graphOpenRef.current = open; if (open) markPanel('graph') }}
          />
        )
      })()}

      {/* per-decision feedback, after each save */}
      {pendingFeedback && feedbackOptions && (
        <FeedbackPrompt
          key={pendingFeedback.idx}
          term={pendingFeedback.term}
          options={feedbackOptions}
          initial={pendingFeedback.initial}
          onSubmit={submitFeedback}
          // A correction can be abandoned; a first-time prompt cannot.
          onCancel={pendingFeedback.then === 'stay' ? () => setPendingFeedback(null) : undefined}
        />
      )}

      {showReflection && feedbackOptions && (
        <ReflectionModal
          options={feedbackOptions}
          existing={reflection}
          onClose={() => setShowReflection(false)}
          onSave={async (ranking, comment) => {
            await api.saveReflection(sessionName!, ranking, comment)
            qc.invalidateQueries({ queryKey: ['reflection', sessionName] })
            setShowReflection(false)
          }}
        />
      )}

      {/* Level-2 document negotiation */}
      {showDocReview && cfg && (() => {
        const activeKb = cfg.kbs?.[cfg.kbs.length > 1 ? activeTab : 0]
        if (!activeKb) return null
        return (
          <DocumentReview
            sessionName={sessionName!}
            rowIdx={rowIdx}
            kb={activeKb}
            onClose={closeDocReview}
            onChanged={changes => {
              docChangedRef.current = true
              // Any row of the document may have changed. A cached copy would open the row
              // as still empty, and its countdown would save over the new value.
              qc.removeQueries({ queryKey: ['row', sessionName], type: 'inactive' })
              // A correction to the row on screen replaces its local selection,
              // otherwise Next would save the old id back over it.
              const id = changes[rowIdx]
              if (id !== undefined) {
                // The value now comes from the document view, not from a change on this
                // screen: Next on it is not a change (as when closing reloads the row).
                touchedRef.current = false
                const apply = (prev: Record<string, string>) => {
                  const next = { ...prev }
                  if (id) next[activeKb.name] = id
                  else delete next[activeKb.name]
                  return next
                }
                setSelections(apply)
                setSavedAnnotations(apply)
                setUserInteracted(true)
                setTimerActive(false)
              }
              qc.invalidateQueries({ queryKey: ['progress', sessionName] })
              qc.invalidateQueries({ queryKey: ['row', sessionName, rowIdx] })
            }}
          />
        )
      })()}
    </div>
  )
}

function Loading() {
  return (
    <div className="flex items-center justify-center h-64 text-gray-400 gap-2">
      <Loader2 className="w-5 h-5 animate-spin" /> Loading…
    </div>
  )
}

function Err({ msg }: { msg: string }) {
  return (
    <div className="flex items-center justify-center h-64 text-red-500 gap-2">
      <AlertCircle className="w-5 h-5" /> {msg}
    </div>
  )
}

// ── LLMPickBanner ─────────────────────────────────────────────────────────────

function LLMPickBanner({ llm, label, precomputed }: { llm: LLMRerank; label?: string; precomputed?: boolean }) {
  if (llm.error) {
    return (
      <div className="flex items-center gap-2 text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
        <Sparkles className="w-3.5 h-3.5 flex-shrink-0" />
        LLM re-rank unavailable — using retrieval ranking. <span className="text-amber-500">({llm.error})</span>
      </div>
    )
  }
  const pct = Math.round((llm.confidence ?? 0) * 100)
  return (
    <div className="bg-violet-50 border border-violet-200 rounded-lg px-3 py-2.5 space-y-1">
      <div className="flex items-center gap-2 max-sm:flex-wrap text-sm text-violet-800 font-medium">
        <Sparkles className="w-4 h-4 flex-shrink-0" />
        LLM pick: <code className="font-mono text-xs bg-violet-100 rounded px-1">{llm.entity_id}</code>
        {label && <span className="truncate text-violet-900">{label}</span>}
        <span className="ml-auto text-xs font-semibold text-violet-600 tabular-nums">{pct}% confident</span>
      </div>
      {llm.rationale && <p className="text-xs text-violet-700 leading-snug">{llm.rationale}</p>}
      <p className="text-[10px] text-violet-400">
        {llm.model}{llm.cached ? (precomputed ? ' · DGX (local) · precomputed' : ' · cached') : ''}
      </p>
    </div>
  )
}

// ── ReviewBanner ──────────────────────────────────────────────────────────────

const LEVEL_LABEL: Record<string, string> = {
  sure: 'sure', fairly_sure: 'fairly sure', unsure: 'unsure',
}

function ReviewBanner({ review, saved }: {
  review: Extract<ReviewInfo, { route: 'review' }>
  saved: boolean
}) {
  const sure = review.level === 'sure'
  return (
    <div className="bg-violet-50 border border-violet-200 rounded-lg px-3 py-2.5 space-y-1" data-testid="review-banner">
      <div className="flex items-center gap-2 max-sm:flex-wrap text-sm text-violet-800 font-medium">
        <Sparkles className="w-4 h-4 flex-shrink-0" />
        AI suggested <code className="font-mono text-xs bg-violet-100 rounded px-1">{review.llm_id}</code>
        {review.label && <span className="truncate text-violet-900">{review.label}</span>}
        {review.level && (
          <span className={`ml-auto text-xs font-semibold rounded-full px-2 py-0.5 border ${
            sure ? 'text-violet-700 bg-violet-100 border-violet-200'
                 : 'text-amber-700 bg-amber-50 border-amber-300'
          }`}>
            {LEVEL_LABEL[review.level] ?? review.level}
          </span>
        )}
      </div>
      {review.rationale && <p className="text-xs text-violet-700 leading-snug">{review.rationale}</p>}
      <p className="text-xs text-violet-600">
        {review.reasons.length > 0 && <>Sent for review: {review.reasons.join(' and ')}. </>}
        {!saved && <>Pre-selected — press Next to confirm, or pick another.</>}
      </p>
    </div>
  )
}
