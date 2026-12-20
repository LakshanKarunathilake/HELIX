import { StrictMode } from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within, act } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { AiInfo, Candidate, CheckRecord, GraphEdge, SessionConfig, Suggestion } from '@/types'

vi.mock('@/api/client', () => ({
  getDocumentCheck: vi.fn(),
  getDocumentGraph: vi.fn(),
  getRow: vi.fn(),
  getCandidates: vi.fn(),
  saveRow: vi.fn(),
  postCheckEvent: vi.fn(),
  lookupEntity: vi.fn(),
}))
vi.mock('@/components/GraphPanel', () => ({ GraphPanel: vi.fn(() => null) }))

import * as api from '@/api/client'
import { GraphPanel } from '@/components/GraphPanel'
import { DocumentCheck } from './DocumentCheck'

const KB = 'umls'
const TEXT = 'Patients took metformin. Metformin lowers glucose. Insulin was added.'
const at = (word: string) => {
  const i = TEXT.indexOf(word)
  return `${i}-${i + word.length}`
}
const NAMES: Record<string, string> = {
  C1: 'Metformin', C2: 'Metformin hydrochloride', C3: 'Glucose', C4: 'Insulin',
}

interface Mention {
  idx: number; label: string; span: string; head: number
  unsure?: boolean; near_tie?: boolean; ai?: AiInfo | null
  /** The AI answer the row fetch returns, when newer than the document fetch's. */
  rowAi?: AiInfo
}

/** The server as the tests see it. */
interface Fixture {
  mentions: Mention[]
  saved: Record<number, string>
  filled: Record<number, number>
  check: CheckRecord | null
  edges: GraphEdge[]
}
let fx: Fixture

const cand = (id: string, score: number): Candidate => ({
  id, label: NAMES[id], score, matched_alias: '', aliases: [], semantic_groups: '', semantic_types: '', definition: '',
})
const CANDS = [cand('C1', 0.9), cand('C2', 0.95), cand('C3', 0.5)]
const aiReady = (pick: string): AiInfo => ({ status: 'ready', pick, final_pick: pick, rationale: 'The context names the salt.' })
const sug = (id: string, over: Partial<Suggestion> = {}): Suggestion => ({
  id, name: NAMES[id], type: '', confidence: 0.9, source: 'best-combination-r2',
  near_tie: false, unsure: false, ai: null, ...over,
})

const cfg = (over: Record<string, unknown> = {}) => ({
  session_name: 's', annotator: 'a', input_path: '', delimiter: ',', label_column: 'mention',
  info_columns: [], kbs: [{ name: KB, enable_dense: true, enable_lexical: false }],
  doc_id_col: 'doc', span_col: 'span', study_condition: 'C3', enable_graph: true,
  same_word_fill: 'skip', document_check: true, near_tie_llm: true, ...over,
}) as unknown as SessionConfig
const C2 = { study_condition: 'C2', enable_graph: false }

// Row 0 is isolated and unsure, row 1 isolated but sure, row 2 a repeat of row 0.
const threeMentions = (): Mention[] => [
  { idx: 0, label: 'metformin', span: at('metformin'), head: 0, unsure: true },
  { idx: 1, label: 'glucose', span: at('glucose'), head: 1 },
  { idx: 2, label: 'Metformin', span: at('Metformin'), head: 0 },
]

function setup() {
  vi.mocked(api.getDocumentCheck).mockImplementation(async () => ({
    doc_id: 'D1', kb_names: [KB], unsure_cut: 0.5, check: fx.check ? structuredClone(fx.check) : null,
    mentions: fx.mentions.map(m => ({
      idx: m.idx, label: m.label, span: m.span, selected: { [KB]: fx.saved[m.idx] ?? '' },
      filled_from: fx.filled[m.idx] ?? null, head: m.head, confidence: m.unsure ? 0.2 : 0.9,
      near_tie: !!m.near_tie, unsure: !!m.unsure, suggested_id: fx.saved[m.idx] ?? '', ai: m.ai ?? null,
    })),
  }))
  vi.mocked(api.getDocumentGraph).mockImplementation(async (_n, cuis) => {
    const edges = fx.edges.filter(e => cuis.includes(e.source) && cuis.includes(e.target))
    const degree = (id: string) => edges.filter(e => e.source === id || e.target === id).length
    return {
      enabled: true, edges,
      nodes: cuis.map(id => ({
        id, name: NAMES[id] ?? id, is_candidate: true, degree: degree(id), isolated: degree(id) === 0,
      })),
    }
  })
  vi.mocked(api.getRow).mockImplementation(async (_n, idx) => {
    const m = fx.mentions.find(x => x.idx === idx)!
    return {
      idx, total: fx.mentions.length, label: m.label, label_column: 'mention', info: {},
      annotations: { [KB]: fx.saved[idx] ?? '' }, context_text: TEXT, entity_span: m.span,
      doc_progress: null, feedback: null,
      suggestion: sug(fx.saved[idx] || 'C1', { near_tie: !!m.near_tie, ai: m.rowAi ?? m.ai ?? null }),
    }
  })
  vi.mocked(api.getCandidates).mockResolvedValue({ dense: CANDS, lexical: [], llm: null, error: null })
  vi.mocked(api.saveRow).mockImplementation(async (_n, idx, annotations, _llm, _prov, opts) => {
    const value = annotations[KB]
    if (fx.filled[idx] !== undefined && (opts?.split || fx.saved[idx] !== value)) delete fx.filled[idx]
    fx.saved[idx] = value
    const filled: number[] = []
    if (opts?.fill_same_word) {
      for (const m of fx.mentions) {
        if (m.idx !== idx && m.head === idx && fx.filled[m.idx] !== undefined) {
          fx.saved[m.idx] = value
          filled.push(m.idx)
        }
      }
    }
    return { ok: true, filled }
  })
  vi.mocked(api.postCheckEvent).mockImplementation(async (_n, body) => {
    const r: CheckRecord = fx.check ?? {
      doc_id: 'D1', opened_at: '', finished_at: '', flagged: [], opened: [], looks_right: [], changed: [],
    }
    if (body.event === 'open') { r.opened_at ||= 'now'; r.flagged = body.flagged ?? r.flagged }
    else if (body.event === 'finish') r.finished_at = 'now'
    else if (!r[body.event].includes(body.row!)) r[body.event].push(body.row!)
    fx.check = r
    return structuredClone(r)
  })
}

// StrictMode as in main.tsx: effects run twice on mount.
function renderCheck(
  over: Record<string, unknown> = {}, onFinish = vi.fn(),
  qc = new QueryClient({ defaultOptions: { queries: { retry: false } } }),
) {
  render(
    <StrictMode>
      <QueryClientProvider client={qc}>
        <DocumentCheck sessionName="s" cfg={cfg(over)} idx={0} onFinish={onFinish} />
      </QueryClientProvider>
    </StrictMode>,
  )
  return onFinish
}

const region = (name: string) => screen.getByRole('region', { name })
const rows = (name: string) =>
  within(region(name)).queryAllByRole('listitem').map(li => Number(li.getAttribute('data-row')))
const openRow = (idx: number) =>
  fireEvent.click(document.querySelector(`[data-row="${idx}"] button[data-open]`)!)
const card = (id: string) => document.querySelector(`[data-candidate-id="${id}"]`) as HTMLElement | null
const clickCard = (id: string) => fireEvent.click(within(card(id)!).getByText(id))
const lastGraph = () => vi.mocked(GraphPanel).mock.lastCall![0]
const events = (event: string) =>
  vi.mocked(api.postCheckEvent).mock.calls.filter(c => c[1].event === event)
const EARLY = 'This document still has mentions to do. The document check comes after the last one.'
const REFRESH_FAILED = 'Saved. Could not refresh the check.'
const LOST = 'Could not record the check.'
const bodies = () => vi.mocked(api.postCheckEvent).mock.calls.map(c => c[1])
const failNext = () => vi.mocked(api.postCheckEvent).mockRejectedValueOnce(new Error('network down'))

beforeEach(() => {
  vi.resetAllMocks()
  fx = { mentions: threeMentions(), saved: { 0: 'C1', 1: 'C3', 2: 'C1' }, filled: { 2: 0 }, check: null, edges: [] }
  setup()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('DocumentCheck', () => {
  it('C3: an isolated unsure pick is to check, an isolated sure one is not, a repeat is filled', async () => {
    renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    expect(rows('Filled from the same word')).toEqual([2])
    expect(rows('Connected or checked')).toEqual([1])
    expect(within(region('Filled from the same word')).getByText('Filled from mention 1')).toBeInTheDocument()
    expect(api.getDocumentGraph).toHaveBeenCalledWith('s', ['C1', 'C3'])
    // one node per concept, named with its count of mentions (the filled one included)
    const props = lastGraph()
    expect(props.data.nodes.map(n => n.name)).toEqual(['Metformin ×2', 'Glucose ×1'])
    expect(props.isolatedIds).toEqual(new Set(['C1', 'C3']))
  })

  it('C2: the plain variant has no graph, no flags and the two plain groups', async () => {
    renderCheck(C2)
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    expect(rows('Filled from the same word')).toEqual([2])
    expect(screen.queryByRole('region', { name: 'To check' })).toBeNull()
    expect(screen.queryByRole('region', { name: 'Connected or checked' })).toBeNull()
    expect(GraphPanel).not.toHaveBeenCalled()
    expect(api.getDocumentGraph).not.toHaveBeenCalled()
    openRow(0)
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(screen.queryByText(/^links to/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Looks right' })).toBeNull()
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'open', flagged: [] })
  })

  it('Looks right posts the event and moves the row to connected or checked', async () => {
    renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    openRow(0)
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'opened', row: 0 })
    fireEvent.click(await screen.findByRole('button', { name: 'Looks right' }))
    await waitFor(() => expect(rows('Connected or checked')).toEqual([0, 1]))
    expect(rows('To check')).toEqual([])
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'looks_right', row: 0 })
    expect(api.saveRow).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Looks right' })).toBeNull()
    expect(lastGraph().checkedIds).toEqual(new Set(['C1']))
  })

  it('a row marked Looks right before a reload stays checked', async () => {
    fx.check = {
      doc_id: 'D1', opened_at: 'then', finished_at: '', flagged: [0], opened: [0], looks_right: [0], changed: [],
    }
    renderCheck()
    await waitFor(() => expect(rows('Connected or checked')).toEqual([0, 1]))
    expect(rows('To check')).toEqual([])
  })

  it('Different meaning here, then Save, sends split: true even with the same concept', async () => {
    renderCheck()
    await waitFor(() => expect(rows('Filled from the same word')).toEqual([2]))
    fireEvent.click(within(region('Filled from the same word')).getByRole('button', { name: 'Different meaning here' }))
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(1))
    const [, idx, annotations, , , opts] = vi.mocked(api.saveRow).mock.calls[0]
    expect(idx).toBe(2)
    expect(annotations).toEqual({ [KB]: 'C1' })
    expect(opts).toEqual({ fill_same_word: true, split: true })
    await waitFor(() => expect(rows('Filled from the same word')).toEqual([]))
    expect(rows('Connected or checked')).toEqual([1, 2])
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'changed', row: 2 })
  })

  it('a filled row opened without Different meaning here cannot be saved unchanged', async () => {
    renderCheck()
    await waitFor(() => expect(rows('Filled from the same word')).toEqual([2]))
    openRow(2)
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('changing a pick sends fill_same_word: true, then posts changed and refreshes', async () => {
    renderCheck()
    await waitFor(() => expect(rows('Connected or checked')).toEqual([1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    clickCard('C3')
    clickCard('C2')
    expect(card('C2')).toHaveAttribute('data-selected', 'true')
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(1))
    const call = vi.mocked(api.saveRow).mock.calls[0]
    expect(call.slice(0, 4)).toEqual(['s', 1, { [KB]: 'C2' }, null])
    expect(call[5]).toEqual({ fill_same_word: true })
    // the same provenance fields as a mention-screen save
    expect(call[4]).toEqual(expect.objectContaining({
      selected_rank: 2, top1_id: 'C1', user_interacted: true, manual_entry: false,
      panels: [], preselected_id: 'C3',
    }))
    expect(typeof call[4]!.elapsed_ms).toBe('number')
    await waitFor(() => expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'changed', row: 1 }))
    const changedAt = events('changed')[0]
    const order = vi.mocked(api.postCheckEvent).mock.invocationCallOrder[
      vi.mocked(api.postCheckEvent).mock.calls.indexOf(changedAt)]
    expect(vi.mocked(api.saveRow).mock.invocationCallOrder[0]).toBeLessThan(order)
    await waitFor(() => expect(api.getDocumentCheck).toHaveBeenCalledTimes(2))
    await waitFor(() =>
      expect(document.querySelector('[data-row="1"] [data-pick]')).toHaveTextContent('Metformin hydrochloride'))
    expect(events('open')).toHaveLength(1)   // a refresh is not a new open
  })

  it('Finish document posts finish, then calls onFinish', async () => {
    const onFinish = renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    fireEvent.click(screen.getByRole('button', { name: 'Finish document' }))
    await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'finish' })
    const finish = vi.mocked(api.postCheckEvent).mock.calls.findIndex(c => c[1].event === 'finish')
    expect(vi.mocked(api.postCheckEvent).mock.invocationCallOrder[finish])
      .toBeLessThan(onFinish.mock.invocationCallOrder[0])
  })

  it('posts open once, with the flagged rows (isolated and unsure, or an AI note)', async () => {
    fx.mentions.push({ idx: 3, label: 'Insulin', span: at('Insulin'), head: 3, near_tie: true, ai: aiReady('C4') })
    fx.saved[3] = 'C4'
    renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0, 3]))
    expect(api.postCheckEvent).toHaveBeenCalledWith('s', { idx: 0, event: 'open', flagged: [0, 3] })
    expect(lastGraph().aiIds).toEqual(new Set(['C4']))
    openRow(0)
    fireEvent.click(await screen.findByRole('button', { name: 'Looks right' }))
    await waitFor(() => expect(rows('To check')).toEqual([3]))
    expect(events('open')).toHaveLength(1)
  })

  it('a near tie without an AI answer is not flagged', async () => {
    fx.mentions.push({ idx: 3, label: 'Insulin', span: at('Insulin'), head: 3, near_tie: true, ai: null })
    fx.saved[3] = 'C4'
    fx.edges = [{ source: 'C3', target: 'C4', rel: 'RO' }]
    renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    expect(rows('Connected or checked')).toEqual([1, 3])
    expect(events('open')[0][1]).toEqual({ idx: 0, event: 'open', flagged: [0] })
  })

  it('an opened mention adds its candidates to the graph; isolation stays from the picks alone', async () => {
    fx.edges = [{ source: 'C1', target: 'C2', rel: 'RO' }]
    renderCheck()
    await waitFor(() => expect(rows('Connected or checked')).toEqual([1]))
    openRow(1)
    await waitFor(() => expect(api.getDocumentGraph).toHaveBeenCalledTimes(2))
    expect(vi.mocked(api.getDocumentGraph).mock.calls[1][1]).toEqual(['C1', 'C3', 'C2'])
    await waitFor(() => expect(lastGraph().suggestionIds).toEqual(new Set(['C2'])))
    expect(lastGraph().isolatedIds).toEqual(new Set(['C1', 'C3']))
    expect(lastGraph().selectedId).toBe('C3')
    // links-to lines name the other mentions' picks
    expect(await screen.findByText('links to Metformin')).toBeInTheDocument()
    expect(screen.getAllByText('links to nothing picked so far')).toHaveLength(2)
    // the opened mention in its document, its repeats outlined
    expect(document.querySelector('mark[data-current]')).toHaveTextContent('glucose')
  })

  it('C2: the AI note offers Use this when the AI pick differs, and the save records what was shown', async () => {
    fx.mentions[1] = { ...fx.mentions[1], near_tie: true, ai: aiReady('C2') }
    renderCheck(C2)
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(screen.getByRole('button', { name: 'Use this' }))
    expect(card('C2')).toHaveAttribute('data-selected', 'true')
    expect(card('C3')).toHaveAttribute('data-selected', 'false')
    expect(screen.queryByRole('button', { name: 'Use this' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toEqual(expect.objectContaining({
      ai_status_shown: 'ready', preselected_id: 'C3', user_interacted: true,
    }))
  })

  it('opened while mentions remain, it records nothing and offers Back to the mentions', async () => {
    fx.saved = { 0: 'C1', 2: 'C1' }   // row 1 not done yet
    const onFinish = renderCheck()
    expect(await screen.findByText(EARLY)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Finish document' })).toBeNull()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    openRow(0)
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(screen.queryByRole('button', { name: 'Looks right' })).toBeNull()
    clickCard('C1')
    clickCard('C2')
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.getDocumentCheck).toHaveBeenCalledTimes(2))
    expect(api.saveRow).toHaveBeenCalledTimes(1)   // saves still go through
    fireEvent.click(screen.getByRole('button', { name: 'Back to the mentions' }))
    await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
    expect(api.postCheckEvent).not.toHaveBeenCalled()
  })

  it('saving the last open mention turns the view into the check: open once, no changed for a first decision', async () => {
    fx.saved = { 0: 'C1', 2: 'C1' }
    const onFinish = renderCheck()
    await screen.findByText(EARLY)
    openRow(1)
    await waitFor(() => expect(card('C3')).not.toBeNull())
    clickCard('C3')
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(events('open')).toHaveLength(1))
    expect(events('open')[0][1]).toEqual({ idx: 0, event: 'open', flagged: [0] })
    expect(vi.mocked(api.saveRow).mock.calls[0].slice(1, 3)).toEqual([1, { [KB]: 'C3' }])
    // a v2 save always says what was pre-selected ('' = nothing), unlike the old view
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toEqual(expect.objectContaining({ preselected_id: '' }))
    expect(screen.queryByText(EARLY)).toBeNull()
    fireEvent.click(await screen.findByRole('button', { name: 'Finish document' }))
    await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.postCheckEvent).mock.calls.map(c => c[1].event)).toEqual(['open', 'finish'])
  })

  it('a failed refresh after a save allows no second save; Try again only refreshes', async () => {
    renderCheck()
    await waitFor(() => expect(rows('Connected or checked')).toEqual([1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    clickCard('C3')
    clickCard('C2')
    vi.mocked(api.getDocumentCheck).mockRejectedValueOnce(new Error('network down'))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(await screen.findByText(REFRESH_FAILED)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(api.saveRow).toHaveBeenCalledTimes(1)
    expect(events('changed')).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.queryByText(REFRESH_FAILED)).toBeNull())
    expect(api.getDocumentCheck).toHaveBeenCalledTimes(3)
    expect(api.saveRow).toHaveBeenCalledTimes(1)
    expect(events('changed')).toHaveLength(1)
    expect(document.querySelector('[data-row="1"] [data-pick]')).toHaveTextContent('Metformin hydrochloride')
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()   // nothing changed since
  })

  it('records the AI status of the fresh row fetch, not the older document fetch', async () => {
    fx.mentions[1] = {
      ...fx.mentions[1], near_tie: true,
      ai: { status: 'pending', pick: '', final_pick: '', rationale: '' }, rowAi: aiReady('C2'),
    }
    renderCheck(C2)
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(screen.getByRole('button', { name: 'Use this' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toEqual(expect.objectContaining({ ai_status_shown: 'ready' }))
  })

  it("links-to lines leave out the opened mention's own repeats", async () => {
    fx.edges = [{ source: 'C1', target: 'C2', rel: 'RO' }, { source: 'C2', target: 'C3', rel: 'RO' }]
    renderCheck()
    await waitFor(() => expect(rows('To check')).toEqual([0]))
    openRow(0)   // its repeat, row 2, also has C1
    expect(await screen.findByText('links to Glucose')).toBeInTheDocument()
    expect(screen.queryByText(/^links to .*Metformin/)).toBeNull()
    expect(screen.getAllByText('links to nothing picked so far')).toHaveLength(2)
  })

  it('C2: the plain check names a pick from the candidate lists already fetched, else shows its id', async () => {
    fx.saved = { 0: 'C1', 1: 'C7', 2: 'C1' }   // C7 is in no candidate list
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    qc.setQueryData(['v2-candidates', 's', 0], { dense: CANDS, lexical: [], llm: null, error: null })
    renderCheck(C2, vi.fn(), qc)
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    const pick = (row: number) => document.querySelector(`[data-row="${row}"] [data-pick]`)
    expect(pick(0)).toHaveTextContent('Metformin')
    expect(pick(2)).toHaveTextContent('Metformin')
    expect(pick(1)).toHaveTextContent('C7')
  })

  it('C1 shows no AI note', async () => {
    fx.mentions[1] = { ...fx.mentions[1], near_tie: true, ai: aiReady('C2') }
    renderCheck({ study_condition: 'C1', enable_graph: false })
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    expect(screen.queryByText(/AI pick:/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Use this' })).toBeNull()
  })

  describe('check events never fail silently', () => {
    it('a failed open is posted again, with its flags, before finish', async () => {
      failNext()
      const onFinish = renderCheck()
      await waitFor(() => expect(rows('To check')).toEqual([0]))
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      fireEvent.click(screen.getByRole('button', { name: 'Finish document' }))
      await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
      expect(bodies()).toEqual([
        { idx: 0, event: 'open', flagged: [0] },
        { idx: 0, event: 'open', flagged: [0] },
        { idx: 0, event: 'finish' },
      ])
      expect(fx.check).toEqual(expect.objectContaining({ opened_at: 'now', finished_at: 'now', flagged: [0] }))
      expect(screen.queryByText(LOST)).toBeNull()
    })

    it('finish is never posted while open is not recorded; Try again sends both', async () => {
      failNext()
      const onFinish = renderCheck()
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      failNext()   // the re-post of open fails too
      fireEvent.click(screen.getByRole('button', { name: 'Finish document' }))
      await waitFor(() => expect(events('open')).toHaveLength(2))
      expect(screen.getByText(LOST)).toBeInTheDocument()
      expect(events('finish')).toHaveLength(0)
      expect(onFinish).not.toHaveBeenCalled()
      expect(screen.getByRole('button', { name: 'Finish document' })).toBeEnabled()
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
      await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
      expect(bodies().map(b => b.event)).toEqual(['open', 'open', 'open', 'finish'])
    })

    it('a failed changed post shows the message, does not block, and Try again sends it again', async () => {
      renderCheck()
      await waitFor(() => expect(rows('Connected or checked')).toEqual([1]))
      openRow(1)
      await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
      clickCard('C3')
      clickCard('C2')
      failNext()
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      expect(events('changed')).toHaveLength(1)
      // the person can go on: open another mention and change it
      openRow(0)
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      clickCard('C1')
      clickCard('C3')
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(2))
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
      await waitFor(() => expect(screen.queryByText(LOST)).toBeNull())
      expect(events('changed').map(c => c[1])).toEqual([
        { idx: 0, event: 'changed', row: 1 },
        { idx: 0, event: 'changed', row: 0 },
        { idx: 0, event: 'changed', row: 1 },
      ])
      expect(fx.check!.changed).toEqual([0, 1])
    })

    it('a failed opened post is sent again before finish', async () => {
      const onFinish = renderCheck()
      await waitFor(() => expect(rows('To check')).toEqual([0]))
      await waitFor(() => expect(events('open')).toHaveLength(1))
      failNext()
      openRow(1)
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      fireEvent.click(screen.getByRole('button', { name: 'Finish document' }))
      await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
      expect(bodies()).toEqual([
        { idx: 0, event: 'open', flagged: [0] },
        { idx: 0, event: 'opened', row: 1 },
        { idx: 0, event: 'opened', row: 1 },
        { idx: 0, event: 'finish' },
      ])
      expect(fx.check!.opened).toEqual([1])
    })

    it('a failed Looks right still marks the row checked here and is sent again with Try again', async () => {
      renderCheck()
      await waitFor(() => expect(rows('To check')).toEqual([0]))
      openRow(0)
      failNext()
      fireEvent.click(await screen.findByRole('button', { name: 'Looks right' }))
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      expect(rows('To check')).toEqual([])
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
      await waitFor(() => expect(screen.queryByText(LOST)).toBeNull())
      expect(events('looks_right')).toHaveLength(2)
      expect(fx.check!.looks_right).toEqual([0])
    })

    it('a failed finish shows the message; Try again sends finish and moves on', async () => {
      const onFinish = renderCheck()
      await waitFor(() => expect(events('open')).toHaveLength(1))
      failNext()
      fireEvent.click(screen.getByRole('button', { name: 'Finish document' }))
      expect(await screen.findByText(LOST)).toBeInTheDocument()
      expect(onFinish).not.toHaveBeenCalled()
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
      await waitFor(() => expect(onFinish).toHaveBeenCalledTimes(1))
      expect(bodies().map(b => b.event)).toEqual(['open', 'finish', 'finish'])
    })
  })

  it('records ready_late when the answer reaches the opened mention before the save', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.mentions[1] = {
      ...fx.mentions[1], near_tie: true, ai: { status: 'pending', pick: '', final_pick: '', rationale: '' },
    }
    renderCheck(C2)
    await waitFor(() => expect(rows('All picks')).toEqual([0, 1]))
    openRow(1)
    await waitFor(() => expect(card('C3')).toHaveAttribute('data-selected', 'true'))
    expect(screen.getByText('AI is checking…')).toBeInTheDocument()
    fx.mentions[1].rowAi = aiReady('C2')
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    fireEvent.click(await screen.findByRole('button', { name: 'Use this' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(api.saveRow).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toEqual(expect.objectContaining({ ai_status_shown: 'ready_late' }))
  })
})
