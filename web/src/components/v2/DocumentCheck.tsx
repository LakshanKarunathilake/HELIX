import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { AlertCircle, Ban, CheckCircle2, ChevronRight, ClipboardCheck, Loader2, ThumbsUp, X } from 'lucide-react'
import * as api from '@/api/client'
import { GraphPanel } from '@/components/GraphPanel'
import { flaggedRows, groupMentions } from '@/lib/checkFlags'
import { nextToVisit } from '@/lib/nextMention'
import { aiStatusForSave, buildProvenance, parseIds } from '@/lib/provenance'
import type {
  AiInfo, CheckEvent, CheckMention, DocumentCheck as CheckData, GraphData, PanelName, SessionConfig,
} from '@/types'
import { AiNote } from './AiNote'
import { CandidateList } from './CandidateList'
import { DocumentContext } from './DocumentContext'
import { ManualIdEntry } from './ManualIdEntry'
import { FilledFromNote } from './SameWordNotes'

const POLL_MS = 3000   // as on the mention screen: ask again while the AI answer is pending
const EMPTY_GRAPH: GraphData = { nodes: [], edges: [], enabled: true }

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** Every mention is saved or filled: this is the document check, not a view of the picks so far. */
const documentDone = (d: CheckData) => nextToVisit(d.mentions, -1) === 'check'

/** Distinct saved ids of the mentions, in document order (NIL and empty left out). */
function distinctPicks(mentions: CheckMention[], kb: string): string[] {
  const out: string[] = []
  for (const m of mentions) for (const id of parseIds(m.selected?.[kb])) if (!out.includes(id)) out.push(id)
  return out
}

/** Picks the graph of the picks alone marks as linked to no other pick. */
const isolatedIn = (g: GraphData | null): Set<string> =>
  new Set(g && g.enabled && !g.error ? g.nodes.filter(n => n.isolated).map(n => n.id) : [])

/** What `api.getCandidates` resolves to (the cached candidate lists). */
type CandidateLists = Awaited<ReturnType<typeof api.getCandidates>>

/** One check event as posted (the document's `idx` is added when sending). */
interface CheckPost { event: CheckEvent; row?: number; flagged?: number[] }
const samePost = (a: CheckPost, b: CheckPost) => a.event === b.event && a.row === b.row

/** What the screen showed when a mention was opened here; a save's provenance is built from it. */
interface Opened {
  idx: number
  /** "Different meaning here": the next save is sent with `split`, even with the same concept. */
  split: boolean
  openedAt: number
  /** Date.now() at opening: a row fetched before this is not what the panel shows now. */
  openedAtMs: number
  /** The saved pick shown at opening (preselected_id). */
  shownPick: string
  /** The AI note's state shown (ai_status_shown): the document's value until the first fresh
   *  fetch of the row, then that row's value; undefined when no note is shown. */
  aiStatus?: AiInfo['status']
  aiFromRow: boolean
}

/**
 * The end-of-document check (spec 5.6). C3 (`enable_graph`): the picks in three
 * groups beside the document graph, flagged picks to look at, "Looks right".
 * C1 and C2: a plain list. In both, a mention can be opened in its document and
 * its pick changed (a person's save; its repeats follow), and a repeat can be
 * split off with "Different meaning here".
 *
 * Opened from the mention header while the document still has mentions to visit,
 * it is only a view of the picks so far: it records no check event, has no
 * "Looks right", and offers "Back to the mentions". It becomes the check (and
 * posts `open`) once a save here leaves nothing to visit.
 */
export function DocumentCheck({ sessionName, cfg, idx, onFinish }: {
  sessionName: string
  cfg: SessionConfig
  /** Any row of the document. */
  idx: number
  /** After the check is recorded as finished (or, before the document is done,
   *  "Back to the mentions"): the page goes to the open mentions, the next document or the end. */
  onFinish: () => void | Promise<void>
}) {
  const qc = useQueryClient()
  const kb = cfg.kbs[0]
  const graphOn = !!cfg.enable_graph
  const showAi = cfg.study_condition !== 'C1'
  // A row with a stored AI answer is flagged only while the session uses the AI notes.
  const aiNotes = showAi && !!cfg.near_tie_llm

  // ── the document, the graph of its picks, and the rows checked ──────────
  const [dc, setDc] = useState<CheckData | null>(null)
  const [pickGraph, setPickGraph] = useState<GraphData | null>(null)
  const [checked, setChecked] = useState<Set<number>>(new Set())
  const [loadError, setLoadError] = useState('')
  const started = useRef(false)
  // Set once `open` is sent; every other check event is sent only after it.
  const openSent = useRef(false)
  // The first `open` post, settled either way; `openOk` once an `open` is recorded.
  const openPosted = useRef<Promise<unknown>>(Promise.resolve())
  const openOk = useRef(false)
  // Events whose post failed, kept to be sent again ("Try again", and before `finish`).
  const lost = useRef<CheckPost[]>([])
  const [lostCount, setLostCount] = useState(0)
  const [retrying, setRetrying] = useState(false)

  const keepLost = (p: CheckPost) => {
    if (!lost.current.some(q => samePost(q, p))) lost.current = [...lost.current, p]
    setLostCount(lost.current.length)
  }
  const dropLost = (p: CheckPost) => {
    lost.current = lost.current.filter(q => !samePost(q, p))
    setLostCount(lost.current.length)
  }
  // Posts one event. A failure is never silent: the event is kept, and the footer
  // says "Could not record the check." with Try again. Nothing else waits on it.
  const send = async (p: CheckPost): Promise<boolean> => {
    try {
      await api.postCheckEvent(sessionName, { idx, ...p })
    } catch {
      keepLost(p)
      return false
    }
    if (p.event === 'open') openOk.current = true
    dropLost(p)
    return true
  }
  // Sends again every kept event except `finish`, `open` first; true when all went through.
  const resendLost = async (): Promise<boolean> => {
    const todo = lost.current.filter(p => p.event !== 'finish')
    const ordered = [...todo.filter(p => p.event === 'open'), ...todo.filter(p => p.event !== 'open')]
    let ok = true
    for (const p of ordered) ok = (await send(p)) && ok
    return ok
  }

  const load = async () => {
    const d = await api.getDocumentCheck(sessionName, idx)
    let g: GraphData | null = null
    if (graphOn) {
      const picks = distinctPicks(d.mentions, kb.name)
      g = picks.length
        ? await api.getDocumentGraph(sessionName, picks).catch(e => ({ ...EMPTY_GRAPH, error: message(e) }))
        : EMPTY_GRAPH
    }
    setDc(d)
    setPickGraph(g)
    // "Looks right" and changes are kept on the server, so a reload keeps them.
    const rec = d.check
    if (rec) setChecked(prev => new Set([...prev, ...rec.looks_right, ...rec.changed]))
    return { d, g }
  }

  // One `open` event with the rows flagged, the first time the document is seen done.
  const openIfDone = (d: CheckData, g: GraphData | null) => {
    if (openSent.current || !documentDone(d)) return
    openSent.current = true
    const flagged = graphOn ? [...flaggedRows(d.mentions, isolatedIn(g), kb.name, aiNotes)].sort((a, b) => a - b) : []
    openPosted.current = send({ event: 'open', flagged })
  }

  // On open: the document, then (C3) its graph, then `open` if the document is done.
  const start = async () => {
    setLoadError('')
    try {
      const { d, g } = await load()
      openIfDone(d, g)
    } catch (e) {
      setLoadError(message(e))
    }
  }
  useEffect(() => {
    if (started.current) return
    started.current = true
    void start()
  }, [])

  const mentions = dc?.mentions ?? []
  const isCheck = !!dc && documentDone(dc)
  const isolated = useMemo(() => isolatedIn(pickGraph), [pickGraph])
  // Flags follow the picks: a change here can isolate another pick.
  const flagged = useMemo(
    () => (graphOn && dc ? flaggedRows(dc.mentions, isolated, kb.name, aiNotes) : new Set<number>()),
    [graphOn, dc, isolated, kb.name, aiNotes],
  )
  const groups = useMemo(
    () => groupMentions(mentions, flagged, checked, graphOn),
    [mentions, flagged, checked, graphOn],
  )
  const position = (rowIdx: number) => mentions.findIndex(m => m.idx === rowIdx) + 1
  const picks = useMemo(() => distinctPicks(mentions, kb.name), [mentions, kb.name])
  const hasAiNote = (m: CheckMention) => showAi && !!m.ai && m.ai.status !== 'none'

  // ── the opened mention ──────────────────────────────────────────────────
  const [opened, setOpened] = useState<Opened | null>(null)
  const [selection, setSelection] = useState('')
  const [busy, setBusy] = useState<'' | 'save' | 'refresh' | 'looks' | 'finish'>('')
  // Saved, but the reload after it failed: no save until "Try again" reloads.
  const [refreshFailed, setRefreshFailed] = useState(false)
  const [note, setNote] = useState('')
  const manualEntryRef = useRef(false)
  const panelsRef = useRef<Set<PanelName>>(new Set())
  const openedSent = useRef(new Set<number>())
  const panelRef = useRef<HTMLDivElement>(null)
  const active = opened ? mentions.find(m => m.idx === opened.idx) ?? null : null

  const openMention = (m: CheckMention, split = false) => {
    if (opened?.idx === m.idx) {
      if (split && !opened.split) setOpened({ ...opened, split: true })
      return
    }
    const saved = m.selected?.[kb.name] ?? ''
    setOpened({
      idx: m.idx, split, openedAt: performance.now(), openedAtMs: Date.now(), shownPick: saved,
      aiStatus: showAi ? m.ai?.status : undefined, aiFromRow: false,
    })
    setSelection(saved)
    setNote('')
    manualEntryRef.current = false
    panelsRef.current = new Set()
    if (openSent.current && !openedSent.current.has(m.idx)) {
      openedSent.current.add(m.idx)   // a failed post is kept and sent again, not re-posted here
      void send({ event: 'opened', row: m.idx })
    }
  }
  // Phone: the opened mention sits below the list, so bring it into view.
  useEffect(() => {
    if (opened && window.innerWidth < 768) panelRef.current?.scrollIntoView?.({ block: 'start' })
  }, [opened?.idx])

  const rowQ = useQuery({
    queryKey: ['v2-check-row', sessionName, opened?.idx],
    queryFn: () => api.getRow(sessionName, opened!.idx),
    enabled: !!opened,
    staleTime: 0,   // fetched again on every opening: the AI status shown must be current
    refetchInterval: q => (showAi && q.state.data?.suggestion?.ai?.status === 'pending' ? POLL_MS : false),
  })
  const row = opened && rowQ.data?.idx === opened.idx ? rowQ.data : undefined
  // The AI status the panel shows: taken from the first fetch of the row after opening.
  useEffect(() => {
    if (!opened || opened.aiFromRow || !row || rowQ.dataUpdatedAt < opened.openedAtMs) return
    const status = showAi ? row.suggestion?.ai?.status : undefined
    setOpened(o => (o && o.idx === row.idx ? { ...o, aiStatus: status, aiFromRow: true } : o))
  }, [opened, row, rowQ.dataUpdatedAt])
  // The same query as the mention screen's, so the list is the one the person saw there.
  const candQ = useQuery({
    queryKey: ['v2-candidates', sessionName, opened?.idx],
    queryFn: () => api.getCandidates(
      sessionName, row!.label, kb.name, kb.enable_dense ?? true, kb.enable_lexical ?? false,
      row!.context_text ?? null, row!.idx,
    ),
    enabled: !!row,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  })
  const cands = opened ? candQ.data : undefined
  const sug = row?.suggestion ?? null
  const ai = showAi ? (row ? sug?.ai ?? null : active?.ai ?? null) : null

  // ── C3: the graph over the picks, plus the opened mention's candidates ──
  const candIds = useMemo(() => {
    if (!cands) return []
    const ids = [...(cands.dense ?? []), ...(cands.lexical ?? [])].map(c => c.id)
    if (sug?.id) ids.push(sug.id)
    return [...new Set(ids)].filter(id => id && id !== 'NIL')
  }, [cands, sug?.id])
  const overlay = useMemo(() => candIds.filter(id => !picks.includes(id)), [candIds, picks])
  const openGraphQ = useQuery({
    queryKey: ['v2-check-graph', sessionName, opened?.idx, picks.join('|'), overlay.join('|')],
    queryFn: () => api.getDocumentGraph(sessionName, [...picks, ...overlay]),
    enabled: graphOn && !!opened && !!cands,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  })
  const openGraph = graphOn && opened && cands ? openGraphQ.data ?? null : null
  const overlaySet = useMemo(() => new Set(openGraph ? overlay : []), [openGraph, overlay])

  // Each candidate's links to the picks of the other words (not this mention's own
  // repeats, which carry this mention's pick) — the "links to" lines.
  const otherPicks = useMemo(
    () => (active ? distinctPicks(mentions.filter(m => m.head !== active.head), kb.name) : []),
    [mentions, active?.head, kb.name],
  )
  const links = useMemo<((id: string) => string[]) | null>(() => {
    if (!graphOn || !opened || !cands) return null
    if (!otherPicks.length) return () => []
    if (!openGraph || !openGraph.enabled || openGraph.error) return null
    const names = new Map(openGraph.nodes.map(n => [n.id, n.name || n.id]))
    const pairs = new Set(openGraph.edges.map(e => `${e.source}\n${e.target}`))
    return (id: string) => otherPicks
      .filter(p => p !== id && (pairs.has(`${id}\n${p}`) || pairs.has(`${p}\n${id}`)))
      .map(p => names.get(p) ?? p)
  }, [graphOn, opened, cands, otherPicks, openGraph])

  // One node per concept, named with how many mentions (filled ones included) have it.
  const counts = useMemo(() => {
    const c = new Map<string, number>()
    for (const m of mentions) for (const id of new Set(parseIds(m.selected?.[kb.name]))) c.set(id, (c.get(id) ?? 0) + 1)
    return c
  }, [mentions, kb.name])
  const shownGraph = openGraph ?? pickGraph
  const graphData = useMemo(() => shownGraph && {
    ...shownGraph,
    nodes: shownGraph.nodes.map(n => (counts.has(n.id) ? { ...n, name: `${n.name || n.id} ×${counts.get(n.id)}` } : n)),
  }, [shownGraph, counts])
  const pickNames = useMemo(
    () => new Map([...(pickGraph?.nodes ?? []), ...(openGraph?.nodes ?? [])].map(n => [n.id, n.name || n.id])),
    [pickGraph, openGraph],
  )
  const aiIds = useMemo(() => {
    const s = new Set<string>()
    for (const m of mentions) if (hasAiNote(m)) for (const id of parseIds(m.selected?.[kb.name])) s.add(id)
    return s
  }, [mentions, kb.name, showAi])
  const checkedIds = useMemo(() => {
    const open = new Set(groups.toCheck.flatMap(m => parseIds(m.selected?.[kb.name])))
    const s = new Set<string>()
    for (const m of mentions) {
      if (!checked.has(m.idx)) continue
      for (const id of parseIds(m.selected?.[kb.name])) if (!open.has(id)) s.add(id)
    }
    return s
  }, [mentions, checked, groups, kb.name])

  // The graph gets its column's width (nothing scrolls sideways on a phone).
  const [graphBox, setGraphBox] = useState<HTMLDivElement | null>(null)
  const [boxWidth, setBoxWidth] = useState(0)
  useLayoutEffect(() => {
    if (!graphBox) return
    const measure = () => setBoxWidth(graphBox.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(graphBox)
    return () => observer.disconnect()
  }, [graphBox])
  const graphWidth = boxWidth > 0 ? Math.max(160, Math.min(520, boxWidth - 26)) : 520   // card padding + border
  const graphHeight = graphWidth < 400 ? 300 : 360

  // ── actions ────────────────────────────────────────────────────────────
  const select = (id: string) => {
    setSelection(prev => {
      if (id === 'NIL') return 'NIL'
      const cur = parseIds(prev)
      return (cur.includes(id) ? cur.filter(x => x !== id) : [...cur, id]).join('|')
    })
    setNote('')
  }
  const replaceWith = (id: string) => { setSelection(id); setNote('') }

  const onGraphSelect = (id: string) => {
    if (overlaySet.has(id)) { replaceWith(id); return }   // a candidate of the opened mention
    const m = mentions.find(x => parseIds(x.selected?.[kb.name]).includes(id))
    if (m) openMention(m)
  }

  const savedPick = active?.selected?.[kb.name] ?? ''
  const dirty = !!opened && (opened.split || selection !== savedPick)

  // A person's save of the row (its repeats follow), then the `changed` event and a refresh.
  // Reload the document after a save; until it succeeds no other save is allowed.
  const refresh = async () => {
    setBusy('refresh')
    try {
      const { d, g } = await load()
      setRefreshFailed(false)
      openIfDone(d, g)
    } catch {
      setRefreshFailed(true)
    }
    setBusy('')
  }

  const save = async () => {
    if (!opened || !active || busy || refreshFailed) return
    const o = opened
    // A first decision saved here is not a change of a pick.
    const hadPick = (active.selected?.[kb.name] ?? '').trim() !== ''
    const sel = selection
    if (!sel) { setNote(`Select an option for: ${kb.name}`); return }
    setBusy('save')
    setNote('')
    try {
      await api.saveRow(sessionName, o.idx, { [kb.name]: sel }, null, buildProvenance({
        selection: sel,
        interacted: true,
        dense: cands?.dense ?? [],
        elapsedMs: performance.now() - o.openedAt,
        manualEntry: manualEntryRef.current,
        panels: [...panelsRef.current],
        preselectedId: o.shownPick,
        // ready_late: not ready when shown first, but the answer is on the panel now
        aiStatusShown: aiStatusForSave(o.aiStatus, showAi && ai?.status === 'ready'),
        trigger: 'document_check',
        // the list on this panel, when its search has answered (no wait is measured here)
        search: candQ.isSuccess || candQ.isError
          ? { failed: candQ.isError || !!cands?.error } : undefined,
      }), { fill_same_word: cfg.same_word_fill !== 'off', ...(o.split ? { split: true } : {}) })
    } catch (e) {
      setNote(message(e) || 'Could not save this mention')
      setBusy('')
      return
    }
    setOpened(cur => (cur && cur.idx === o.idx ? { ...cur, split: false } : cur))
    if (openSent.current && hadPick) {
      setChecked(prev => new Set(prev).add(o.idx))
      await send({ event: 'changed', row: o.idx })   // a failure is kept for Try again
    }
    for (const key of [['row', sessionName], ['document-check', sessionName], ['progress', sessionName],
      ['v2-check-row', sessionName, o.idx]]) {
      void qc.invalidateQueries({ queryKey: key })
    }
    await refresh()
  }

  // Marked checked here at once; a failed post is kept for Try again (and sent before finish).
  const looksRight = async () => {
    if (!opened || busy || !openSent.current) return
    const r = opened.idx
    setBusy('looks')
    setNote('')
    await send({ event: 'looks_right', row: r })
    setChecked(prev => new Set(prev).add(r))
    setBusy('')
  }

  // Before the document is done: back to its mentions, recording nothing.
  const back = async () => {
    if (busy || refreshFailed) return
    setBusy('finish')
    try {
      await onFinish()
    } finally {
      setBusy('')
    }
  }

  // Every event that failed is sent again first, `open` (with its flags) before all; `finish`
  // is posted only once `open` is recorded. Any failure stops here with the Try again message.
  const finish = async () => {
    if (busy || refreshFailed || !openSent.current) return
    setBusy('finish')
    await openPosted.current
    dropLost({ event: 'finish' })
    const ok = (await resendLost()) && openOk.current && (await send({ event: 'finish' }))
    if (!ok) {
      keepLost({ event: 'finish' })   // not finished: Try again finishes
      setBusy('')
      return
    }
    try {
      await onFinish()
    } finally {
      setBusy('')
    }
  }

  // Try again: a lost `finish` finishes (sending everything kept first); otherwise the
  // kept events are sent again while the person goes on.
  const retryLost = async () => {
    if (retrying) return
    if (lost.current.some(p => p.event === 'finish')) {
      void finish()
      return
    }
    setRetrying(true)
    await resendLost()
    setRetrying(false)
  }

  // ── render ─────────────────────────────────────────────────────────────
  if (!dc) {
    return (
      <div data-testid="document-check" className="flex items-center justify-center h-64 px-4 text-center gap-2">
        {loadError ? (
          <span className="flex flex-wrap items-center justify-center gap-2 text-red-600">
            <AlertCircle className="w-5 h-5 flex-shrink-0" />
            <span className="break-words min-w-0">Could not open the document check: {loadError}</span>
            <button className="btn-secondary text-xs" onClick={() => void start()}>Try again</button>
          </span>
        ) : (
          <span className="flex items-center gap-2 text-gray-400">
            <Loader2 className="w-5 h-5 animate-spin" /> Loading the document check…
          </span>
        )}
      </div>
    )
  }

  // Names from the candidate lists already fetched in this tab (the mention screen's and the
  // check's, one query key), so the plain check (no graph) names a pick where it can; else the id.
  const listNames = new Map<string, string>()
  for (const [, data] of qc.getQueriesData<CandidateLists>({ queryKey: ['v2-candidates', sessionName] })) {
    for (const c of [...(data?.dense ?? []), ...(data?.lexical ?? [])]) {
      if (c.label && !listNames.has(c.id)) listNames.set(c.id, c.label)
    }
  }
  const pickText = (m: CheckMention) => {
    const v = m.selected?.[kb.name] ?? ''
    if (!v) return '—'
    if (v === 'NIL') return 'NIL'
    return parseIds(v).map(id => pickNames.get(id) ?? listNames.get(id) ?? id).join(', ')
  }
  const mentionRow = (m: CheckMention) => {
    const isActive = m.idx === opened?.idx
    const pickIsolated = graphOn && parseIds(m.selected?.[kb.name]).some(id => isolated.has(id))
    return (
      <li key={m.idx} data-row={m.idx}
          className={`rounded-lg border min-w-0 ${isActive ? 'border-brand-400 bg-brand-50' : 'border-transparent hover:bg-gray-50'}`}>
        <button type="button" data-open onClick={() => openMention(m)} className="w-full text-left px-3 py-2 min-w-0">
          <span className="flex items-center gap-2 min-w-0">
            <span className="text-[11px] text-gray-400 tabular-nums w-5 flex-shrink-0">{position(m.idx)}</span>
            <span className="text-sm font-medium text-gray-800 truncate min-w-0">{m.label}</span>
            {graphOn && pickIsolated && (
              <span title="Isolated: links to no other pick" className="w-2 h-2 rounded-full bg-amber-500 flex-shrink-0" />
            )}
            {graphOn && hasAiNote(m) && (
              <span className="text-[10px] font-semibold text-violet-800 bg-violet-100 rounded-full px-1.5 flex-shrink-0">AI</span>
            )}
            {graphOn && checked.has(m.idx) && (
              <CheckCircle2 aria-label="checked" className="w-3.5 h-3.5 text-emerald-600 flex-shrink-0" />
            )}
            <span data-pick title={m.selected?.[kb.name] ?? ''}
                  className="ml-auto text-xs text-gray-600 truncate min-w-0 max-w-[55%] text-right">
              {pickText(m)}
            </span>
          </span>
        </button>
        {m.filled_from !== null && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 px-3 pb-2">
            <span className="text-xs text-emerald-700">{`Filled from mention ${position(m.filled_from)}`}</span>
            <button type="button" className="btn-secondary text-xs py-0.5" onClick={() => openMention(m, true)}>
              Different meaning here
            </button>
          </div>
        )}
      </li>
    )
  }

  const selectedIds = parseIds(selection)
  const selectedId = selection === 'NIL' ? 'NIL' : selectedIds[0] ?? null
  const candidateName = (id: string) =>
    [...(cands?.dense ?? []), ...(cands?.lexical ?? [])].find(c => c.id === id)?.label
    ?? (sug?.id === id ? sug.name : null)
  const candError = candQ.error?.message ?? cands?.error ?? ''
  const canLooksRight = isCheck && !!active && graphOn && flagged.has(active.idx) && !checked.has(active.idx)
  const repeats = active
    ? mentions.filter(m => m.idx !== active.idx && m.head === active.head).map(m => m.span).filter(Boolean)
    : []

  return (
    <div data-testid="document-check" className="relative flex flex-col h-[calc(100dvh-56px-var(--notice-h,0px))]">
      <div className="bg-white border-b border-gray-200 px-6 py-3 max-md:px-3 max-md:py-2 flex-shrink-0">
        <div className="max-w-4xl mx-auto flex flex-wrap items-center gap-x-4 gap-y-1 min-w-0">
          <h2 className="flex items-center gap-1.5 text-sm font-semibold text-gray-900">
            <ClipboardCheck className="w-4 h-4 text-brand-600" /> Document check
          </h2>
          <span className="text-xs text-gray-500 bg-gray-100 rounded px-2 py-0.5 break-all">{sessionName}</span>
          <span className="text-xs text-gray-500 break-all">Document <span className="font-mono">{dc.doc_id}</span></span>
          <span className="text-xs text-gray-500">{`${mentions.length} mentions`}</span>
        </div>
      </div>

      {/* one column below md: the list, the opened mention, then the graph */}
      <div className="flex-1 overflow-hidden flex max-md:flex-col max-md:overflow-y-auto">
        <div className="w-[38%] min-w-0 border-r border-gray-200 overflow-y-auto max-md:w-full max-md:border-r-0 max-md:overflow-visible">
          <div className="px-4 py-4 space-y-4 max-md:px-3 max-md:py-3">
            {!isCheck && (
              <p className="text-sm text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 break-words">
                This document still has mentions to do. The document check comes after the last one.
              </p>
            )}
            {graphOn ? (
              <>
                <Group title="To check" tone="amber" empty="Nothing left to check.">{groups.toCheck.map(mentionRow)}</Group>
                <Group title="Filled from the same word" empty="None.">{groups.filled.map(mentionRow)}</Group>
                <Group title="Connected or checked" empty="None.">{groups.rest.map(mentionRow)}</Group>
              </>
            ) : (
              <>
                <Group title="Filled from the same word" empty="None.">{groups.filled.map(mentionRow)}</Group>
                <Group title="All picks" empty="None.">{groups.rest.map(mentionRow)}</Group>
              </>
            )}
          </div>
        </div>

        <div className="flex-1 min-w-0 overflow-y-auto max-md:flex-none max-md:overflow-visible">
          <div className="px-5 py-5 flex flex-col gap-4 max-md:px-3 max-md:py-3">
            {opened && active ? (
              <div ref={panelRef} className="card p-4 max-md:p-3 space-y-3 min-w-0">
                <div className="flex items-start gap-2 min-w-0">
                  <p className="flex-1 min-w-0 text-xl font-bold text-gray-900 break-words">{active.label}</p>
                  <button type="button" aria-label="Close" className="text-gray-400 hover:text-gray-700 p-1"
                          onClick={() => setOpened(null)}>
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {active.filled_from !== null && <FilledFromNote position={position(active.filled_from)} />}
                {opened.split && active.filled_from !== null && (
                  <p className="text-sm text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 break-words">
                    {`Save gives this mention a pick of its own; it stops following mention ${position(active.filled_from)}.`}
                  </p>
                )}
                {row ? (
                  <DocumentContext text={row.context_text ?? null} current={row.entity_span || active.span || null}
                                   outlined={repeats} label={active.label} compact />
                ) : rowQ.isError ? (
                  <p className="text-sm text-red-600 break-words">Could not load this mention: {rowQ.error.message}</p>
                ) : (
                  <div className="h-24 bg-gray-100 rounded animate-pulse" />
                )}
                {showAi && (
                  <AiNote ai={ai} suggestion={sug} selectedId={selectedId} candidateName={candidateName}
                          onUse={replaceWith} late />
                )}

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
                    <span className="text-sm text-gray-400 italic">No selection</span>
                  )}
                  <div className="ml-auto flex items-center gap-2">
                    <button className="btn-danger text-xs py-1.5" onClick={() => select('NIL')}>
                      <Ban className="w-3.5 h-3.5" /> NIL
                    </button>
                    <button className="btn-secondary text-xs py-1.5" onClick={() => replaceWith('')} disabled={!selection}>
                      <X className="w-3.5 h-3.5" /> Clear
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {canLooksRight && (
                    <button className="btn-secondary text-sm" onClick={() => void looksRight()} disabled={!!busy}>
                      {busy === 'looks' ? <Loader2 className="w-4 h-4 animate-spin" /> : <ThumbsUp className="w-4 h-4" />}
                      Looks right
                    </button>
                  )}
                  <button className="btn-primary text-sm ml-auto max-sm:ml-0 max-sm:flex-1 max-sm:justify-center"
                          onClick={() => void save()} disabled={!!busy || refreshFailed || !dirty}>
                    {busy === 'save' && <Loader2 className="w-4 h-4 animate-spin" />}
                    Save
                  </button>
                </div>
                {note && (
                  <div className="flex items-center gap-2 text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5 break-words">
                    <AlertCircle className="w-4 h-4 flex-shrink-0" /> <span className="min-w-0">{note}</span>
                  </div>
                )}

                {(candQ.isLoading || (!row && rowQ.isLoading)) && (
                  <div className="flex items-center justify-center py-8 text-gray-400 gap-2">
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
                    onPanelOpen={p => { panelsRef.current.add(p) }}
                    aiPickId={showAi && ai?.status === 'ready' ? ai.pick : null}
                    aiFinalPick={showAi && ai?.status === 'ready' ? ai.final_pick : null}
                    links={links}
                  />
                )}
                <ManualIdEntry
                  sessionName={sessionName}
                  kbName={kb.name}
                  onPick={id => { manualEntryRef.current = true; select(id) }}
                  onLookup={() => { panelsRef.current.add('lookup') }}
                />
              </div>
            ) : (
              <p className="text-sm text-gray-500">
                Open a mention from the list to see it in the document and change its pick.
              </p>
            )}

            {graphOn && (
              <div ref={setGraphBox} className="min-w-0 md:order-first">
                {graphData && (
                  <GraphPanel
                    data={graphData}
                    selectedId={opened && selectedId && selectedId !== 'NIL' ? selectedId : undefined}
                    onSelect={onGraphSelect}
                    title="Document graph"
                    width={graphWidth}
                    height={graphHeight}
                    suggestionIds={overlaySet}
                    isolatedIds={isolated}
                    aiIds={aiIds}
                    checkedIds={checkedIds}
                  />
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="bg-white border-t border-gray-200 px-6 py-3 max-md:px-3 max-md:pt-2 max-md:pb-[max(0.5rem,env(safe-area-inset-bottom))] flex-shrink-0">
        <div className="flex items-center gap-3 max-md:flex-col max-md:items-stretch max-md:gap-2">
          {refreshFailed ? (
            <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5 flex-1 min-w-0 max-sm:flex-wrap">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span className="min-w-0 break-words">Saved. Could not refresh the check.</span>
              <button className="btn-secondary text-xs py-1 ml-auto" onClick={() => void refresh()} disabled={!!busy}>
                Try again
              </button>
            </div>
          ) : lostCount > 0 ? (
            <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5 flex-1 min-w-0 max-sm:flex-wrap">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span className="min-w-0 break-words">Could not record the check.</span>
              <button className="btn-secondary text-xs py-1 ml-auto" onClick={() => void retryLost()}
                      disabled={retrying || !!busy}>
                Try again
              </button>
            </div>
          ) : (
            <div className="flex-1 text-xs text-gray-400 max-md:hidden">
              {isCheck && graphOn && groups.toCheck.length > 0 ? `${groups.toCheck.length} to check` : ''}
            </div>
          )}
          {isCheck ? (
            <button className="btn-primary max-md:justify-center" onClick={() => void finish()}
                    disabled={!!busy || refreshFailed}>
              {busy === 'finish' && <Loader2 className="w-4 h-4 animate-spin" />} Finish document <ChevronRight className="w-4 h-4" />
            </button>
          ) : (
            <button className="btn-primary max-md:justify-center" onClick={() => void back()}
                    disabled={!!busy || refreshFailed}>
              {busy === 'finish' && <Loader2 className="w-4 h-4 animate-spin" />} Back to the mentions <ChevronRight className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

/** One group of the left list; its name is the region's accessible name. */
function Group({ title, tone, empty, children }: {
  title: string
  tone?: 'amber'
  empty: string
  children: ReactNode[]
}) {
  return (
    <section aria-label={title} className="space-y-1.5 min-w-0">
      <h3 className={`text-xs font-semibold uppercase tracking-wide ${tone === 'amber' ? 'text-amber-700' : 'text-gray-500'}`}>
        {title} <span className="font-normal text-gray-400">{children.length}</span>
      </h3>
      {children.length ? <ul className="space-y-1">{children}</ul> : <p className="text-xs text-gray-400 px-1">{empty}</p>}
    </section>
  )
}
