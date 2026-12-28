import { useEffect, useMemo, useRef, useState } from 'react'
import type { MutableRefObject } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, Ban, CheckCircle2, ChevronRight, Loader2, X } from 'lucide-react'
import * as api from '@/api/client'
import { CountdownTimer } from '@/components/CountdownTimer'
import { Stopwatch } from '@/lib/stopwatch'
import { preselect } from '@/lib/preselect'
import { hasSavedValue } from '@/lib/nextMention'
import { aiStatusForSave, buildProvenance, parseIds } from '@/lib/provenance'
import type { AiInfo, PanelName, RowData, SessionConfig } from '@/types'
import { AiNote } from './AiNote'
import { CandidateList } from './CandidateList'
import { DocumentContext } from './DocumentContext'
import { ManualIdEntry } from './ManualIdEntry'
import { MentionHeader } from './MentionHeader'
import { FilledFromNote, SameWordLine } from './SameWordNotes'

const DEFAULT_AUTO_SELECT_SECS = 5
const POLL_MS = 3000          // spec: ask again every 3 s while the AI answer is pending
const ASK_AGAIN_MS = 10_000   // a near-tie row back at 'none' is asked at most once per 10 s

export interface MentionScreenProps {
  sessionName: string
  cfg: SessionConfig
  idx: number
  /** Documents already asked about, and when each row was last asked (ms); kept by the page across mentions. */
  askedDocs: MutableRefObject<Set<string>>
  lastAsk: MutableRefObject<Map<number, number>>
  /** A dialog of the page is open: it owns the keyboard and the countdown waits. */
  paused: boolean
  /** Called once after a successful save; the page decides where to go and handles its own failures. */
  onSaved: (idx: number, row: RowData, info: { aiShown: boolean }) => void
  /** Saved, but the page could not work out the next step: offer Try again (never another save). */
  stalled: boolean
  onRetry: () => void
  reflection?: { done: boolean; open: () => void }
  /** Opens this document's check (the header button); absent when the check is off. */
  onOpenCheck?: (docId: string) => void
}

/**
 * One mention (spec 5.4): the whole document as context, the candidates with the
 * suggestion pre-selected, the AI note on near ties, and Save & next. The page mounts
 * a new one per row (keyed by `idx`), so every per-row state starts fresh.
 */
export function MentionScreen({
  sessionName, cfg, idx, askedDocs, lastAsk, paused, onSaved, stalled, onRetry, reflection, onOpenCheck,
}: MentionScreenProps) {
  const qc = useQueryClient()
  const kb = cfg.kbs[0]
  // As the server's _asks_live_model: never in C1, and only through the OpenAI-compatible
  // provider (any other provider is never asked, so ask-ai is not called at all).
  const liveAi = !!cfg.near_tie_llm && cfg.study_condition !== 'C1' && cfg.llm_provider === 'openai'

  // ── data ───────────────────────────────────────────────────────────────
  const rowQ = useQuery({
    queryKey: ['row', sessionName, idx],
    queryFn: () => api.getRow(sessionName, idx),
    refetchInterval: q => (q.state.data?.suggestion?.ai?.status === 'pending' ? POLL_MS : false),
  })
  const row = rowQ.data
  const doc = useQuery({
    queryKey: ['document-check', sessionName, idx],
    queryFn: () => api.getDocumentCheck(sessionName, idx),
  }).data
  const candQ = useQuery({
    queryKey: ['v2-candidates', sessionName, idx],
    queryFn: () => api.getCandidates(
      sessionName, row!.label, kb.name, kb.enable_dense ?? true, kb.enable_lexical ?? false,
      row!.context_text ?? null, idx,
    ),
    enabled: !!row,
    staleTime: Infinity,
    // Kept for the tab's life: the document check names the picks from these lists.
    gcTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  })
  const cands = candQ.data
  const sug = row?.suggestion ?? null
  const ai = sug?.ai ?? null
  // The AI's answer counts as shown once it was 'ready' while this mention was on screen.
  const aiShownRef = useRef(false)
  if (ai?.status === 'ready') aiShownRef.current = true

  // ── the document: same word, position, picks so far ────────────────────
  const me = doc?.mentions.find(m => m.idx === idx)
  const same = useMemo(
    () => (doc && me ? doc.mentions.filter(m => m.idx !== idx && m.head === me.head) : []),
    [doc, me, idx],
  )
  const outlined = useMemo(() => same.map(m => m.span).filter(Boolean), [same])
  // "Mention k of n" counts the mentions this person visits (spec 5.4): not the filled ones,
  // and, with fills on, not an open repeat whose head is unsaved (the head's save fills it),
  // so n does not shrink when the head is saved.
  const fillsOn = cfg.same_word_fill !== 'off'
  const visit = doc ? doc.mentions.filter(m => {
    if (m.idx === idx) return true
    if (m.filled_from !== null) return false
    if (!fillsOn || m.head === m.idx || hasSavedValue(m)) return true
    const head = doc.mentions.find(h => h.idx === m.head)
    return !!head && hasSavedValue(head)
  }) : []
  const filledCount = doc ? doc.mentions.filter(m => m.filled_from !== null && m.idx !== idx).length : 0
  const headPos = doc && me && me.filled_from !== null
    ? doc.mentions.findIndex(m => m.idx === me.filled_from) + 1 : 0
  // The line promises a fill, so only a head with repeats shows it, and only when fills are on.
  const showSameWord = fillsOn && !!me && me.head === idx && same.length > 0
  const savedPicks = useMemo(() => {
    const out: string[] = []
    for (const m of doc?.mentions ?? []) {
      if (m.idx === idx) continue
      for (const id of parseIds(m.selected?.[kb.name])) if (!out.includes(id)) out.push(id)
    }
    return out
  }, [doc, idx, kb.name])

  // ── C3: which of the document's picks each candidate links to ──────────
  const graphOn = !!cfg.enable_graph
  const candIds = useMemo(() => {
    if (!cands) return []
    const ids = [...cands.dense, ...cands.lexical].map(c => c.id)
    if (sug?.id && sug.id !== 'NIL') ids.push(sug.id)
    return [...new Set(ids)]
  }, [cands, sug?.id])
  const graph = useQuery({
    queryKey: ['v2-links', sessionName, idx],
    queryFn: () => api.getDocumentGraph(sessionName, [...candIds, ...savedPicks]),
    enabled: graphOn && !!cands && !!doc && savedPicks.length > 0,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  }).data
  const links = useMemo<((id: string) => string[]) | null>(() => {
    if (!graphOn || !doc || !cands) return null
    if (!savedPicks.length) return () => []
    if (!graph || !graph.enabled || graph.error) return null
    const names = new Map(graph.nodes.map(n => [n.id, n.name || n.id]))
    const pairs = new Set(graph.edges.map(e => `${e.source}\n${e.target}`))
    return (id: string) => savedPicks
      .filter(p => p !== id && (pairs.has(`${id}\n${p}`) || pairs.has(`${p}\n${id}`)))
      .map(p => names.get(p) ?? p)
  }, [graphOn, doc, cands, savedPicks, graph])

  // ── per-row state ──────────────────────────────────────────────────────
  const [selection, setSelection] = useState('')
  const [timerActive, setTimerActive] = useState(false)
  const [userInteracted, setUserInteracted] = useState(false)
  const [warning, setWarning] = useState('')
  const [busy, setBusy] = useState(false)
  // What the screen showed when it opened (pre-selection made): the pre-selected id
  // and the AI status. Saved as preselected_id / ai_status_shown (ready_late when the
  // answer arrived after opening and was shown before the save).
  const [opened, setOpened] = useState<{ preselectedId: string; status?: AiInfo['status'] } | null>(null)
  const initRef = useRef(false)
  const rowStartRef = useRef(performance.now())
  const manualEntryRef = useRef(false)
  const panelsRef = useRef<Set<PanelName>>(new Set())
  const markPanel = (p: PanelName) => { panelsRef.current.add(p) }
  const selectionRef = useRef(selection)
  selectionRef.current = selection
  const interactedRef = useRef(userInteracted)
  interactedRef.current = userInteracted
  const pausedRef = useRef(paused)
  pausedRef.current = paused
  // The selection was changed on this mention. Unlike `userInteracted` (also set by stopping
  // the countdown, and on a mention that opens with a saved value) it is what a save reports
  // as user_interacted, so Save & next on an untouched pick reads as accepting it.
  const touchedRef = useRef(false)
  // How long the search took, once its list (or its error) arrived. The latest answer
  // counts: a retry after a failure replaces it, as on the old screen.
  const searchRef = useRef<{ ms: number; failed: boolean } | null>(null)
  useEffect(() => {
    if (!(candQ.isSuccess || candQ.isError)) return
    searchRef.current = {
      ms: performance.now() - rowStartRef.current,
      failed: candQ.isError || !!candQ.data?.error,
    }
  }, [candQ.dataUpdatedAt, candQ.errorUpdatedAt])
  const awayRef = useRef(new Stopwatch())      // page hidden or out of focus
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
  const busyRef = useRef(false)

  // Pre-select once, when the row and its candidates are both in. A saved row shows its value.
  const candsSettled = candQ.isSuccess || candQ.isError
  useEffect(() => {
    if (initRef.current || !row || !candsSettled) return
    initRef.current = true
    const status = row.suggestion?.ai?.status
    const saved = row.annotations[kb.name] ?? ''
    if (saved || interactedRef.current) {
      if (saved) { setSelection(saved); setUserInteracted(true) }
      setOpened({ preselectedId: '', status })
      return
    }
    const pick = preselect({
      enableAutoSelect: cfg.enable_auto_select !== false,
      suggestion: row.suggestion ?? null,
      candidates: cands ? { dense: cands.dense ?? [], lexical: cands.lexical ?? [] } : undefined,
      entityType: cfg.entity_type_col ? (row.info[cfg.entity_type_col] ?? '') : '',
      threshold: cfg.score_tie_threshold ?? 0.02,
    })
    setOpened({ preselectedId: pick.id, status })
    if (pick.id) { setSelection(pick.id); setTimerActive(true) }
  }, [row, candsSettled])

  // ── live model ─────────────────────────────────────────────────────────
  const refreshRow = () => qc.invalidateQueries({ queryKey: ['row', sessionName, idx] })
  // Once per document, on the first mention shown from it.
  useEffect(() => {
    if (!liveAi || !doc || askedDocs.current.has(doc.doc_id)) return
    askedDocs.current.add(doc.doc_id)
    const now = Date.now()
    for (const m of doc.mentions) lastAsk.current.set(m.idx, now)
    api.askAi(sessionName, idx).then(refreshRow, () => {})
  }, [liveAi, doc?.doc_id])
  // A near-tie row back at 'none' (a busy server did not take it) is asked again.
  const [askRound, setAskRound] = useState(0)
  useEffect(() => {
    if (!liveAi || !doc || !row?.suggestion?.near_tie || row.suggestion.ai?.status !== 'none') return
    const last = lastAsk.current.get(idx) ?? 0
    const t = setTimeout(() => {
      lastAsk.current.set(idx, Date.now())
      api.askAi(sessionName, idx).catch(() => {}).finally(() => {
        void refreshRow()
        setAskRound(n => n + 1)
      })
    }, Math.max(0, last + ASK_AGAIN_MS - Date.now()))
    return () => clearTimeout(t)
  }, [liveAi, doc?.doc_id, row, askRound])
  const late = !!opened && opened.status !== 'ready' && ai?.status === 'ready'
  // Spec 5.10: an answer ready at open had its final pick pre-selected, and the note says so.
  const aiPreselected = !!opened && opened.status === 'ready' && ai?.status === 'ready'
    && !!opened.preselectedId && opened.preselectedId === ai.final_pick

  // ── actions ────────────────────────────────────────────────────────────
  const touch = () => {
    touchedRef.current = true
    setUserInteracted(true); setTimerActive(false); setWarning('')
  }
  // Toggle an id in/out of the (possibly multi-valued) selection; NIL replaces everything.
  const select = (id: string) => {
    setSelection(prev => {
      if (id === 'NIL') return 'NIL'
      const cur = parseIds(prev)
      return (cur.includes(id) ? cur.filter(x => x !== id) : [...cur, id]).join('|')
    })
    touch()
  }
  const replaceWith = (id: string) => { setSelection(id); touch() }

  // Pilot-study signals for one save; `top1_id` is the dense rank-1 candidate (as on the old screen).
  const provenance = (sel: string, trigger: 'next' | 'countdown'): api.RowProvenance => buildProvenance({
    selection: sel,
    interacted: touchedRef.current,
    dense: candQ.data?.dense ?? [],
    elapsedMs: performance.now() - rowStartRef.current,
    manualEntry: manualEntryRef.current,
    panels: [...panelsRef.current],
    preselectedId: opened?.preselectedId ?? '',
    aiStatusShown: aiStatusForSave(opened?.status, aiShownRef.current),
    trigger,
    search: searchRef.current ?? undefined,
    awayMs: awayRef.current.read(),
  })

  const save = async (trigger: 'next' | 'countdown') => {
    if (busyRef.current || !row) return
    const sel = selectionRef.current
    if (!sel) { setWarning(`Select an option for: ${kb.name}`); return }
    busyRef.current = true
    setBusy(true)
    setTimerActive(false)   // a pending countdown must not save this row again
    try {
      await api.saveRow(sessionName, idx, { [kb.name]: sel }, null, provenance(sel, trigger),
        { fill_same_word: cfg.same_word_fill !== 'off' })
    } catch (e) {
      // Not saved: the person may try again.
      setWarning(e instanceof Error ? e.message : 'Could not save this mention')
      busyRef.current = false
      setBusy(false)
      return
    }
    // Saved. busyRef stays set, so this screen never saves the row a second time
    // (that would log a revision the person never made); the page moves on.
    onSaved(idx, row, { aiShown: aiShownRef.current })
  }
  const saveRef = useRef(save)
  saveRef.current = save

  // Countdown: saves the pre-selection untouched when it runs out (as on the old screen).
  useEffect(() => {
    if (!timerActive || userInteracted || paused) return
    const secs = cfg.auto_select_secs ?? DEFAULT_AUTO_SELECT_SECS
    if (secs === 0) return
    const t = setTimeout(() => { void saveRef.current('countdown') }, secs * 1000)
    return () => clearTimeout(t)
  }, [timerActive, userInteracted, paused])

  // → or n: Save & next.
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (['INPUT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return
      if (pausedRef.current) return
      if (e.key === 'ArrowRight' || e.key === 'n') void saveRef.current('next')
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [])

  // ── render ─────────────────────────────────────────────────────────────
  const selectedIds = parseIds(selection)
  const selectedId = selection === 'NIL' ? 'NIL' : selectedIds[0] ?? null
  const candidateName = (id: string) =>
    [...(cands?.dense ?? []), ...(cands?.lexical ?? [])].find(c => c.id === id)?.label
    ?? (sug?.id === id ? sug.name : null)
  const candError = candQ.error?.message ?? cands?.error ?? ''

  return (
    <div className="relative flex flex-col h-[calc(100dvh-56px-var(--notice-h,0px))]">
      <MentionHeader
        sessionName={sessionName}
        docId={doc?.doc_id}
        position={doc ? { k: visit.findIndex(m => m.idx === idx) + 1, n: visit.length } : null}
        filled={filledCount}
        reflection={reflection}
        onExport={() => api.exportCSV(sessionName)}
        onOpenCheck={onOpenCheck && doc && !busy ? () => onOpenCheck(doc.doc_id) : undefined}
      />

      {/* one column below md: the mention and its document, then the candidates */}
      <div className="flex-1 overflow-hidden flex max-md:flex-col max-md:overflow-y-auto">
        <div className="w-[42%] min-w-0 border-r border-gray-200 overflow-y-auto max-md:w-full max-md:border-r-0 max-md:overflow-visible">
          <div className="px-5 py-5 space-y-4 max-md:px-3 max-md:pt-3 max-md:pb-0 max-md:space-y-3">
            <div className="card p-4 min-w-0">
              {row ? (
                <>
                  <p data-testid="mention-label" className="text-2xl max-md:text-xl font-bold text-gray-900 break-words">
                    {row.label}
                  </p>
                  {Object.keys(row.info).length > 0 && (
                    <div className="flex flex-wrap gap-2 mt-3">
                      {Object.entries(row.info).map(([k, v]) => (
                        <span key={k} className="text-xs bg-gray-100 text-gray-600 rounded-full px-3 py-1 break-all">
                          <span className="font-medium">{k}:</span> {v}
                        </span>
                      ))}
                    </div>
                  )}
                  {headPos > 0 && <FilledFromNote position={headPos} />}
                </>
              ) : rowQ.isError ? (
                <p className="text-sm text-red-600">Could not load this mention: {rowQ.error.message}</p>
              ) : (
                <div className="h-8 bg-gray-100 rounded animate-pulse w-1/2" />
              )}
            </div>
            {row && (
              <DocumentContext
                text={row.context_text ?? null}
                current={row.entity_span || me?.span || null}
                outlined={outlined}
                label={row.label}
              />
            )}
            {showSameWord && <SameWordLine count={same.length} />}
          </div>
        </div>

        <div className="flex-1 min-w-0 overflow-y-auto max-md:flex-none max-md:overflow-visible">
          <div className="px-5 py-5 space-y-4 max-md:px-3 max-md:pt-3 max-md:pb-20">
            <CountdownTimer
              seconds={cfg.auto_select_secs ?? DEFAULT_AUTO_SELECT_SECS}
              active={timerActive && !userInteracted && !paused}
              onDismiss={() => { setTimerActive(false); setUserInteracted(true) }}
            />
            <AiNote ai={ai} suggestion={sug} selectedId={selectedId} candidateName={candidateName}
                    onUse={replaceWith} late={late} preselected={aiPreselected} />

            <div className="flex items-center gap-3 max-sm:flex-wrap">
              {selectedIds.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                  <span className="flex items-center gap-1 text-sm font-medium text-emerald-700">
                    <CheckCircle2 className="w-4 h-4" /> Selected:
                  </span>
                  {selectedIds.map(id => (
                    <span key={id} className="inline-flex items-center gap-1 text-xs bg-emerald-50 border border-emerald-200 text-emerald-700 rounded-full pl-2 pr-1 py-0.5 break-all">
                      <code className="font-mono">{id}</code>
                      <button onClick={() => select(id)} className="hover:text-emerald-900" title="Remove">
                        <X className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                </div>
              ) : selection === 'NIL' ? (
                <span className="flex items-center gap-1 text-sm font-medium text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5">
                  <Ban className="w-4 h-4" /> NIL (no match)
                </span>
              ) : (
                <span className="text-sm text-gray-400 italic">No selection yet — click one or more candidates</span>
              )}
              <div className="ml-auto flex items-center gap-2">
                <button className="btn-danger text-xs py-1.5" onClick={() => select('NIL')}>
                  <Ban className="w-3.5 h-3.5" /> NIL
                </button>
                <button className="btn-secondary text-xs py-1.5" onClick={() => { setSelection(''); touch() }}
                        disabled={!selection}>
                  <X className="w-3.5 h-3.5" /> Clear
                </button>
              </div>
            </div>

            {(candQ.isLoading || (!row && rowQ.isLoading)) && (
              <div className="flex items-center justify-center py-12 text-gray-400 gap-2">
                <Loader2 className="w-5 h-5 animate-spin" /> Fetching candidates…
              </div>
            )}
            {candError && (
              <div className="flex items-center gap-2 text-sm text-red-600 bg-red-50 border border-red-200 rounded-lg px-4 py-3">
                <AlertCircle className="w-4 h-4 flex-shrink-0" />
                <span className="min-w-0 break-words">Query failed: {candError}</span>
                <button className="ml-auto text-xs underline" onClick={() => void candQ.refetch()}>retry</button>
              </div>
            )}
            {cands && (
              <CandidateList
                dense={cands.dense ?? []}
                lexical={cands.lexical ?? []}
                suggestion={sug}
                selectedIds={selectedIds}
                onSelect={select}
                onPanelOpen={markPanel}
                aiPickId={ai?.status === 'ready' ? ai.pick : null}
                aiFinalPick={ai?.status === 'ready' ? ai.final_pick : null}
                links={links}
              />
            )}
            <ManualIdEntry
              sessionName={sessionName}
              kbName={kb.name}
              onPick={id => { manualEntryRef.current = true; select(id) }}
              onLookup={() => markPanel('lookup')}
            />
          </div>
        </div>
      </div>

      <div className="bg-white border-t border-gray-200 px-6 py-3 max-md:px-3 max-md:pt-2 max-md:pb-[max(0.5rem,env(safe-area-inset-bottom))] flex-shrink-0">
        <div className="flex items-center gap-3 max-md:flex-col max-md:items-stretch max-md:gap-2">
          {stalled ? (
            <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5 flex-1 min-w-0 max-sm:flex-wrap">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span className="min-w-0 break-words">Saved. Could not open the next step.</span>
              <button className="btn-secondary text-xs py-1 ml-auto" onClick={onRetry}>Try again</button>
            </div>
          ) : warning ? (
            <div className="flex items-center gap-2 text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5 flex-1 min-w-0 break-words">
              <AlertCircle className="w-4 h-4 flex-shrink-0" /> {warning}
            </div>
          ) : (
            <div className="flex-1 text-xs text-gray-400 max-md:hidden">
              Tip: <kbd className="bg-gray-100 rounded px-1">→</kbd> Save &amp; next
            </div>
          )}
          <button className="btn-primary max-md:justify-center" onClick={() => void save('next')}
                  disabled={busy || !row}>
            {busy && <Loader2 className="w-4 h-4 animate-spin" />} Save &amp; next <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  )
}
