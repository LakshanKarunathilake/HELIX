import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, act, within } from '@testing-library/react'
import { MemoryRouter, Routes, Route } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { AiInfo, Candidate, CheckRecord, Suggestion } from '@/types'

vi.mock('@/api/client', () => ({
  getSession: vi.fn(),
  getProgress: vi.fn(),
  getRow: vi.fn(),
  getDocumentCheck: vi.fn(),
  getCandidates: vi.fn(),
  getDocumentGraph: vi.fn(),
  askAi: vi.fn(),
  saveRow: vi.fn(),
  listDocuments: vi.fn(),
  lookupEntity: vi.fn(),
  getFeedbackOptions: vi.fn(),
  saveFeedback: vi.fn(),
  getReflection: vi.fn(),
  saveReflection: vi.fn(),
  exportCSV: vi.fn(),
  postCheckEvent: vi.fn(),
}))

import * as api from '@/api/client'
import { AnnotateV2 } from './AnnotateV2'

const KB = 'umls'
const TEXT = 'Patients took metformin. Metformin lowers glucose. Later metformin again.'
const at = (word: string, from = 0) => {
  const i = TEXT.indexOf(word, from)
  return `${i}-${i + word.length}`
}

/** `doc` defaults to D1. */
interface Mention { idx: number; label: string; span: string; head: number; doc?: string }

/** The server as the tests see it: what is saved, filled and suggested. */
interface Fixture {
  mentions: Mention[]
  saved: Record<number, string>
  filled: Record<number, number>
  check: CheckRecord | null
  suggestion: Record<number, Suggestion>
  /** The AI answer of every near-tie row, read on each getRow. */
  ai: AiInfo | null
}

let fx: Fixture

const fourMentions = (): Mention[] => [
  { idx: 0, label: 'metformin', span: at('metformin'), head: 0 },
  { idx: 1, label: 'glucose', span: at('glucose'), head: 1 },
  { idx: 2, label: 'Metformin', span: at('Metformin'), head: 0 },
  { idx: 3, label: 'metformin', span: at('metformin', 30), head: 0 },
]

const cand = (id: string, label: string, score: number): Candidate => ({
  id, label, score, matched_alias: '', aliases: [], semantic_groups: '', semantic_types: '', definition: '',
})
// C2 has the top score, so the search alone would pre-select it.
const CANDS = [cand('C1', 'Metformin', 0.9), cand('C2', 'Metformin hydrochloride', 0.95), cand('C3', 'Glucose', 0.5)]

const sug = (id: string, over: Partial<Suggestion> = {}): Suggestion => ({
  id, name: 'Metformin', type: '', confidence: 0.9, source: 'best-combination-r2',
  near_tie: false, unsure: false, ai: null, ...over,
})
const aiInfo = (status: AiInfo['status'], pick = '', final_pick = '', rationale = ''): AiInfo => ({
  status, pick, rationale, final_pick,
})

const cfg = (over: Record<string, unknown> = {}) => ({
  session_name: 's', annotator: 'a', input_path: '', delimiter: ',', label_column: 'mention',
  info_columns: [], kbs: [{ name: KB, enable_dense: true, enable_lexical: false }],
  doc_id_col: 'doc', span_col: 'span', auto_select_secs: 30, enable_auto_select: true,
  study_condition: 'C2', collect_feedback: false, same_word_fill: 'skip', document_check: true,
  near_tie_llm: false, enable_graph: false, llm_provider: 'openai', ...over,
})

function setup(cfgOver: Record<string, unknown> = {}) {
  vi.mocked(api.getSession).mockResolvedValue(cfg(cfgOver) as never)
  vi.mocked(api.getProgress).mockImplementation(async () => {
    const total = fx.mentions.length
    const open = fx.mentions.find(m => !fx.saved[m.idx])
    const done = fx.mentions.filter(m => fx.saved[m.idx]).length
    return { total, done, resume_idx: open ? open.idx : total }
  })
  vi.mocked(api.getRow).mockImplementation(async (_n, idx) => {
    const m = fx.mentions.find(x => x.idx === idx)!
    const s = fx.suggestion[idx]
    return {
      idx, total: fx.mentions.length, label: m.label, label_column: 'mention', info: {},
      annotations: { [KB]: fx.saved[idx] ?? '' }, context_text: TEXT, entity_span: m.span,
      doc_progress: null, feedback: null,
      suggestion: s ? { ...s, ai: s.near_tie ? fx.ai : null } : null,
    }
  })
  const docOf = (m: Mention) => m.doc ?? 'D1'
  vi.mocked(api.getDocumentCheck).mockImplementation(async (_n, idx) => {
    const doc = docOf(fx.mentions.find(m => m.idx === idx)!)
    return {
    doc_id: doc, kb_names: [KB], unsure_cut: null, check: fx.check,
    mentions: fx.mentions.filter(m => docOf(m) === doc).map(m => ({
      idx: m.idx, label: m.label, span: m.span, selected: { [KB]: fx.saved[m.idx] ?? '' },
      filled_from: fx.filled[m.idx] ?? null, head: m.head, confidence: null,
      near_tie: false, unsure: false, suggested_id: fx.suggestion[m.idx]?.id ?? '', ai: null,
    })),
    }
  })
  vi.mocked(api.saveRow).mockImplementation(async (_n, idx, annotations, _llm, _prov, opts) => {
    const value = annotations[KB]
    fx.saved[idx] = value
    const filled: number[] = []
    if (opts?.fill_same_word) {
      for (const m of fx.mentions) {
        if (m.idx === idx || m.head !== idx) continue
        if (fx.saved[m.idx] && fx.filled[m.idx] === undefined) continue
        fx.saved[m.idx] = value
        fx.filled[m.idx] = idx
        filled.push(m.idx)
      }
    }
    return { ok: true, filled }
  })
  vi.mocked(api.getCandidates).mockResolvedValue({ dense: CANDS, lexical: [], llm: null, error: null })
  vi.mocked(api.listDocuments).mockImplementation(async () => {
    const docs: { doc_id: string; first_idx: number; mentions: number }[] = []
    for (const m of fx.mentions) {
      const d = docs.find(x => x.doc_id === docOf(m))
      if (d) d.mentions += 1
      else docs.push({ doc_id: docOf(m), first_idx: m.idx, mentions: 1 })
    }
    return docs
  })
  vi.mocked(api.askAi).mockResolvedValue({ asked: [], pending: [] })
  vi.mocked(api.getDocumentGraph).mockResolvedValue({ nodes: [], edges: [], enabled: true })
  vi.mocked(api.getFeedbackOptions).mockResolvedValue({ hints: [], confidence: [] })
  vi.mocked(api.getReflection).mockResolvedValue(null)
  vi.mocked(api.postCheckEvent).mockImplementation(async (_n, body) => ({
    doc_id: 'D1', opened_at: 'now', finished_at: body.event === 'finish' ? 'now' : '',
    flagged: [], opened: [], looks_right: [], changed: [],
  }))
}

function renderPage() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={['/annotate/s']}>
        <Routes>
          <Route path="/annotate/:sessionName" element={<AnnotateV2 />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

const card = (id: string) => document.querySelector(`[data-candidate-id="${id}"]`)
const saveButton = () => screen.getByRole('button', { name: /Save & next/ })
const SAME_WORD_LINE = 'Same word, 2 more times in this document (outlined). They get the pick you make '
  + 'here and are skipped. One can be split off in the document check.'

beforeEach(() => {
  vi.resetAllMocks()
  fx = { mentions: fourMentions(), saved: {}, filled: {}, check: null, suggestion: {}, ai: null }
})
afterEach(() => {
  vi.useRealTimers()
})

describe('AnnotateV2', () => {
  it('shows the whole document with the mention highlighted and repeats outlined', async () => {
    setup()
    const { container } = renderPage()
    expect(await screen.findByText(SAME_WORD_LINE)).toBeInTheDocument()
    const current = container.querySelectorAll('mark[data-current]')
    expect(current).toHaveLength(1)
    expect(current[0].textContent).toBe('metformin')
    expect(container.querySelectorAll('mark[data-same]')).toHaveLength(2)
    expect(screen.getByText('Mention 1 of 2')).toBeInTheDocument()   // the two repeats get the head's pick
  })

  it('Mention k of n leaves out repeats of an unsaved head, so n stays when the head is saved', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    expect(await screen.findByText('Mention 1 of 2')).toBeInTheDocument()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(screen.getByText('Mention 2 of 2')).toBeInTheDocument()
  })

  it('with fills off, Mention k of n counts every mention', async () => {
    setup({ same_word_fill: 'off' })
    renderPage()
    expect(await screen.findByText('Mention 1 of 4')).toBeInTheDocument()
  })

  it('a repeat saved by a person still counts while its head is unsaved', async () => {
    fx.saved = { 2: 'C7' }
    setup()
    renderPage()
    expect(await screen.findByText('Mention 1 of 3')).toBeInTheDocument()
  })

  it('pre-selects the prepared suggestion', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(card('C2')).toHaveAttribute('data-selected', 'false')
    expect(screen.getByText(/Auto-selected top candidate/)).toBeInTheDocument()
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(api.saveRow).toHaveBeenCalledWith(
      's', 0, { [KB]: 'C1' }, null,
      expect.objectContaining({
        preselected_id: 'C1', top1_id: 'C1', selected_rank: 1,
        user_interacted: false, manual_entry: false,
      }),
      { fill_same_word: true },
    )
  })

  // ── study capture: what saved the row and what was on screen ──────────────
  it('Save & next on the untouched pick reports next, the list shown, the search wait and time away', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    const prov = vi.mocked(api.saveRow).mock.calls[0][4]!
    expect(prov).toMatchObject({
      trigger: 'next', user_interacted: false, search_failed: false,
      candidates: [{ id: 'C1', score: 0.9 }, { id: 'C2', score: 0.95 }, { id: 'C3', score: 0.5 }],
    })
    expect(prov.search_ms).toEqual(expect.any(Number))
    expect(prov.away_ms).toEqual(expect.any(Number))
  })

  it('a changed pick is saved as touched', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(within(card('C1') as HTMLElement).getByText('C1'))   // off
    fireEvent.click(within(card('C2') as HTMLElement).getByText('C2'))   // on
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({ trigger: 'next', user_interacted: true })
  })

  it('a retried search replaces the failure it recorded', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    vi.mocked(api.getCandidates).mockRejectedValueOnce(new Error('search down'))
    renderPage()
    fireEvent.click(await screen.findByText('retry'))
    await waitFor(() => expect(card('C2')).not.toBeNull())
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({
      search_failed: false, candidates: [{ id: 'C1', score: 0.9 }, { id: 'C2', score: 0.95 }, { id: 'C3', score: 0.5 }],
    })
  })

  it('the countdown saves the untouched pick as countdown', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1')
    setup({ auto_select_secs: 2 })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    await act(async () => { await vi.advanceTimersByTimeAsync(2100) })
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({
      trigger: 'countdown', user_interacted: false,
    })
  })

  it('C1 has nothing pre-selected and no countdown', async () => {
    setup({ study_condition: 'C1', enable_auto_select: false })
    renderPage()
    await waitFor(() => expect(card('C3')).not.toBeNull())
    for (const id of ['C1', 'C2', 'C3']) expect(card(id)).toHaveAttribute('data-selected', 'false')
    expect(screen.queryByText(/Auto-selected top candidate/)).toBeNull()
    // a v2 save always says what was pre-selected ('' = nothing), unlike the old view
    fireEvent.click(within(card('C3') as HTMLElement).getByText('C3'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toEqual(expect.objectContaining({ preselected_id: '' }))
  })

  it('moves to the next unvisited mention', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(await vi.mocked(api.saveRow).mock.results[0].value).toEqual({ ok: true, filled: [2, 3] })
    expect(screen.getByText('Mention 2 of 2')).toBeInTheDocument()
    expect(screen.getByText('2 more filled from the same word')).toBeInTheDocument()
    expect(screen.queryByTestId('document-check')).toBeNull()
  })

  it('opens the check when only the head is left', async () => {
    fx.mentions = [
      { idx: 0, label: 'metformin', span: at('metformin'), head: 0 },
      { idx: 1, label: 'Metformin', span: at('Metformin'), head: 0 },
      { idx: 2, label: 'metformin', span: at('metformin', 30), head: 0 },
      { idx: 3, label: 'metformin', span: '', head: 0 },
    ]
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    expect(await screen.findByTestId('document-check')).toBeInTheDocument()
    expect(api.getRow).not.toHaveBeenCalledWith('s', 1)
  })

  it('opens the check on load when the document is done but its check is not finished', async () => {
    fx.saved = { 0: 'C1', 1: 'C3', 2: 'C1', 3: 'C1' }
    fx.filled = { 2: 0, 3: 0 }
    setup()
    renderPage()
    expect(await screen.findByTestId('document-check')).toBeInTheDocument()
    expect(api.getRow).not.toHaveBeenCalled()
  })

  it('shows the finish message on load when every document is done and checked', async () => {
    fx.saved = { 0: 'C1', 1: 'C3', 2: 'C1', 3: 'C1' }
    fx.filled = { 2: 0, 3: 0 }
    fx.check = {
      doc_id: 'D1', opened_at: '2026-12-20T10:00:00', finished_at: '2026-12-20T10:05:00',
      flagged: [], opened: [], looks_right: [], changed: [],
    }
    setup()
    renderPage()
    expect(await screen.findByTestId('finished')).toBeInTheDocument()
    expect(screen.queryByTestId('document-check')).toBeNull()
  })

  it('late AI answer offers Use this without changing the selection', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('pending')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(screen.getByText('AI is checking…')).toBeInTheDocument()
    fx.ai = aiInfo('ready', 'C2', 'C2', 'The context names the salt.')
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    expect(await screen.findByText('Use this')).toBeInTheDocument()
    expect(card('C1')).toHaveAttribute('data-selected', 'true')
    expect(card('C2')).toHaveAttribute('data-selected', 'false')
    fireEvent.click(screen.getByText('Use this'))
    expect(card('C2')).toHaveAttribute('data-selected', 'true')
    expect(card('C1')).toHaveAttribute('data-selected', 'false')
  })

  it('records ready_late when the answer arrived after the screen opened and was shown before the save', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('pending')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fx.ai = aiInfo('ready', 'C2', 'C2')
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    await screen.findByText('Use this')
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({
      ai_status_shown: 'ready_late', preselected_id: 'C1',
    })
  })

  it('records ready when the answer was ready when the screen opened', async () => {
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('ready', 'C2', 'C2')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C2')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({
      ai_status_shown: 'ready', preselected_id: 'C2',
    })
  })

  it('records the status at open when the answer was never shown', async () => {
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('pending')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][4]).toMatchObject({
      ai_status_shown: 'pending', preselected_id: 'C1',
    })
  })

  it('unavailable AI shows the fallback text', async () => {
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('unavailable')
    setup({ near_tie_llm: true })
    renderPage()
    expect(await screen.findByText("The AI could not be reached; the ranker's suggestion stands."))
      .toBeInTheDocument()
  })

  it('C3 shows links-to lines', async () => {
    fx.saved = { 1: 'C5' }
    setup({ study_condition: 'C3', enable_graph: true })
    vi.mocked(api.getDocumentGraph).mockResolvedValue({
      enabled: true,
      nodes: [
        { id: 'C1', name: 'Metformin', is_candidate: true },
        { id: 'C5', name: 'Insulin resistance', is_candidate: false },
      ],
      edges: [{ source: 'C5', target: 'C1', rel: 'RO' }],
    })
    renderPage()
    expect(await screen.findByText('links to Insulin resistance')).toBeInTheDocument()
    expect(screen.getAllByText('links to nothing picked so far')).toHaveLength(2)
    expect(api.getDocumentGraph).toHaveBeenCalledTimes(1)
    expect(vi.mocked(api.getDocumentGraph).mock.calls[0][1])
      .toEqual(expect.arrayContaining(['C1', 'C2', 'C3', 'C5']))
  })

  it('C2 shows no links-to lines', async () => {
    fx.saved = { 1: 'C5' }
    setup()
    renderPage()
    await waitFor(() => expect(card('C3')).not.toBeNull())
    expect(screen.queryByText(/^links to/)).toBeNull()
    expect(api.getDocumentGraph).not.toHaveBeenCalled()
  })

  it('asks the model once per document when near_tie_llm is on', async () => {
    fx.suggestion[0] = sug('C1')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(api.askAi).toHaveBeenCalledWith('s', 0))
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    await waitFor(() => expect(card('C2')).toHaveAttribute('data-selected', 'true'))
    expect(api.askAi).toHaveBeenCalledTimes(1)
  })

  it('never asks the model through a provider the server does not ask (not openai)', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('none')
    setup({ near_tie_llm: true, llm_provider: 'anthropic' })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    await act(async () => { await vi.advanceTimersByTimeAsync(25_000) })
    expect(api.askAi).not.toHaveBeenCalled()
  })

  it('an AI pick missing from the search results gets a card of its own', async () => {
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('ready', 'C9', 'C9', 'The context names another concept.')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C9')).toHaveAttribute('data-selected', 'true'))
    expect(screen.getByText('AI pick (not in the search results)')).toBeInTheDocument()
    expect(card('C1')).toHaveAttribute('data-selected', 'false')
  })

  it('the AI note says its pick was pre-selected when the answer was ready at open', async () => {
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('ready', 'C2', 'C2', 'The context names the salt.')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C2')).toHaveAttribute('data-selected', 'true'))
    expect(screen.getByText('Pre-selected.')).toBeInTheDocument()
  })

  it('a late AI answer does not say Pre-selected', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('pending')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fx.ai = aiInfo('ready', 'C2', 'C2')
    await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
    await screen.findByText('Use this')
    expect(screen.queryByText('Pre-selected.')).toBeNull()
  })

  it('never asks the model when near_tie_llm is off', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    await waitFor(() => expect(card('C2')).toHaveAttribute('data-selected', 'true'))
    expect(api.askAi).not.toHaveBeenCalled()
  })

  it('asks again for a near-tie row back at none, at most once per 10 s', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fx.suggestion[0] = sug('C1', { near_tie: true })
    fx.ai = aiInfo('none')
    setup({ near_tie_llm: true })
    renderPage()
    await waitFor(() => expect(api.askAi).toHaveBeenCalledTimes(1))
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(api.askAi).toHaveBeenCalledTimes(1)
    await act(async () => { await vi.advanceTimersByTimeAsync(5500) })
    expect(api.askAi).toHaveBeenCalledTimes(2)
    expect(api.askAi).toHaveBeenLastCalledWith('s', 0)
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(api.askAi).toHaveBeenCalledTimes(2)
    await act(async () => { await vi.advanceTimersByTimeAsync(5500) })
    expect(api.askAi).toHaveBeenCalledTimes(3)
  })

  it('with the check off, goes on to the next document', async () => {
    fx.mentions = [
      { idx: 0, label: 'metformin', span: at('metformin'), head: 0 },
      { idx: 1, label: 'Metformin', span: at('Metformin'), head: 0 },
      { idx: 2, label: 'glucose', span: at('glucose'), head: 2, doc: 'D2' },
      { idx: 3, label: 'glucose', span: '', head: 2, doc: 'D2' },
    ]
    fx.suggestion[0] = sug('C1')
    setup({ document_check: false })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(screen.queryByTestId('document-check')).toBeNull()
    expect(screen.getByText('Document')).toHaveTextContent('Document D2')
    expect(screen.getByText('Mention 1 of 1')).toBeInTheDocument()   // its repeat gets its pick
  })

  it('Finish document in the check goes on to the next document', async () => {
    fx.mentions = [
      { idx: 0, label: 'metformin', span: at('metformin'), head: 0 },
      { idx: 1, label: 'Metformin', span: at('Metformin'), head: 0 },
      { idx: 2, label: 'glucose', span: at('glucose'), head: 2, doc: 'D2' },
    ]
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Finish document' }))
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
  })

  it('the header shows the picks so far before the document is done, recording nothing', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(await screen.findByRole('button', { name: 'Document check' }))
    expect(await screen.findByTestId('document-check')).toBeInTheDocument()
    expect(screen.queryByTestId('mention-label')).toBeNull()
    expect(api.getDocumentCheck).toHaveBeenLastCalledWith('s', 0)
    expect(await screen.findByRole('button', { name: 'Back to the mentions' })).toBeInTheDocument()
    expect(screen.getByText('This document still has mentions to do. The document check comes after the last one.'))
      .toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Finish document' })).toBeNull()
    expect(api.postCheckEvent).not.toHaveBeenCalled()
    expect(api.saveRow).not.toHaveBeenCalled()
  })

  it('after a header visit, the check at the end of the document posts open once and Finish posts finish', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Document check' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Back to the mentions' }))
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    await waitFor(() => expect(card('C2')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Finish document' }))
    expect(await screen.findByTestId('finished')).toBeInTheDocument()
    expect(vi.mocked(api.postCheckEvent).mock.calls.map(c => c[1])).toEqual([
      { idx: 1, event: 'open', flagged: [] },
      { idx: 1, event: 'finish' },
    ])
  })

  it('Back to the mentions in a check opened from the header returns to the open mention', async () => {
    fx.mentions = [
      { idx: 0, label: 'metformin', span: at('metformin'), head: 0 },
      { idx: 1, label: 'Metformin', span: at('Metformin'), head: 0 },
      { idx: 2, label: 'glucose', span: at('glucose'), head: 2, doc: 'D2' },
    ]
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Document check' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Back to the mentions' }))
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('metformin'))
    expect(screen.queryByTestId('document-check')).toBeNull()
    expect(screen.getByText('Document')).toHaveTextContent('Document D1')
    expect(api.postCheckEvent).not.toHaveBeenCalled()
    expect(api.saveRow).not.toHaveBeenCalled()
  })

  it('has no header check button when the check is off', async () => {
    setup({ document_check: false })
    renderPage()
    await waitFor(() => expect(card('C3')).not.toBeNull())
    expect(screen.queryByRole('button', { name: 'Document check' })).toBeNull()
  })

  it('a shown repeat says which mention it was filled from', async () => {
    fx.saved = { 0: 'C1', 2: 'C1' }
    fx.filled = { 2: 0 }
    setup()
    vi.mocked(api.getProgress).mockResolvedValue({ total: 4, done: 2, resume_idx: 2 })
    renderPage()
    expect(await screen.findByText('Filled from mention 1')).toBeInTheDocument()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(screen.queryByText(/^Same word,/)).toBeNull()
  })

  it('with same-word filling off there is no same-word line and no fill request', async () => {
    fx.suggestion[0] = sug('C1')
    setup({ same_word_fill: 'off' })
    const { container } = renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    expect(container.querySelectorAll('mark[data-same]')).toHaveLength(2)
    expect(screen.queryByText(/^Same word,/)).toBeNull()
    fireEvent.click(saveButton())
    await waitFor(() => expect(api.saveRow).toHaveBeenCalled())
    expect(vi.mocked(api.saveRow).mock.calls[0][5]).toEqual({ fill_same_word: false })
  })

  it('a failed step after saving never saves again; Try again moves on', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    // the save goes through; the request for the next step fails once
    vi.mocked(api.getDocumentCheck).mockRejectedValueOnce(new Error('network down'))
    fireEvent.click(saveButton())
    expect(await screen.findByText('Saved. Could not open the next step.')).toBeInTheDocument()
    expect(saveButton()).toBeDisabled()
    fireEvent.click(saveButton())
    fireEvent.keyDown(window, { key: 'n' })
    expect(api.saveRow).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(api.saveRow).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('Saved. Could not open the next step.')).toBeNull()
  })

  it('a failed save keeps the row and lets the person save again', async () => {
    fx.suggestion[0] = sug('C1')
    setup()
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    vi.mocked(api.saveRow).mockRejectedValueOnce(new Error('Server unavailable'))
    fireEvent.click(saveButton())
    expect(await screen.findByText('Server unavailable')).toBeInTheDocument()
    expect(saveButton()).toBeEnabled()
    fireEvent.click(saveButton())
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(api.saveRow).toHaveBeenCalledTimes(2)
  })

  it('asks for feedback after a save before moving on', async () => {
    fx.suggestion[0] = sug('C1')
    setup({ collect_feedback: true })
    vi.mocked(api.getFeedbackOptions).mockResolvedValue({
      hints: [{ code: 'context', label: 'The document context' }],
      confidence: [{ code: 'sure', label: 'Sure' }],
    })
    vi.mocked(api.saveFeedback).mockResolvedValue({ ok: true })
    renderPage()
    await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
    fireEvent.click(saveButton())
    fireEvent.click(await screen.findByText('The document context'))
    expect(screen.getByTestId('mention-label')).toHaveTextContent('metformin')
    fireEvent.click(screen.getByText('Sure'))
    await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
    expect(api.saveFeedback).toHaveBeenCalledWith('s', 0, 'context', 'sure')
  })

  describe('the AI reason in the feedback prompt', () => {
    const AI_LABEL = 'The AI suggestion and its explanation'
    const optionsFor = (ai: boolean) => ({
      hints: [{ code: 'context', label: 'The document context' },
        ...(ai ? [{ code: 'ai_suggestion', label: AI_LABEL }] : [])],
      confidence: [{ code: 'sure', label: 'Sure' }],
    })
    const prep = (over: Record<string, unknown> = {}) => {
      setup({ collect_feedback: true, near_tie_llm: true, ...over })
      vi.mocked(api.getFeedbackOptions).mockImplementation(async ai => optionsFor(!!ai))
      vi.mocked(api.saveFeedback).mockResolvedValue({ ok: true })
    }

    it('lists it when the answer was ready at open', async () => {
      fx.suggestion[0] = sug('C1', { near_tie: true })
      fx.ai = aiInfo('ready', 'C1', 'C1', 'The context names the drug.')
      prep()
      renderPage()
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      fireEvent.click(saveButton())
      expect(await screen.findByText('The document context')).toBeInTheDocument()
      expect(screen.getByText(AI_LABEL)).toBeInTheDocument()
    })

    it('lists it when the answer arrived while the mention was on screen', async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true })
      fx.suggestion[0] = sug('C1', { near_tie: true })
      fx.ai = aiInfo('pending')
      prep()
      renderPage()
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      fx.ai = aiInfo('ready', 'C2', 'C2')
      await act(async () => { await vi.advanceTimersByTimeAsync(3100) })
      await screen.findByText('Use this')
      fireEvent.click(saveButton())
      expect(await screen.findByText('The document context')).toBeInTheDocument()
      expect(screen.getByText(AI_LABEL)).toBeInTheDocument()
    })

    it.each(['none', 'unavailable'] as const)('leaves it out when the AI status was %s', async status => {
      fx.suggestion[0] = sug('C1', { near_tie: true })
      fx.ai = aiInfo(status)
      prep()
      renderPage()
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      fireEvent.click(saveButton())
      expect(await screen.findByText('The document context')).toBeInTheDocument()
      expect(screen.queryByText(AI_LABEL)).toBeNull()
    })

    it('leaves it out on a mention that is not a near tie', async () => {
      fx.suggestion[0] = sug('C1')
      prep()
      renderPage()
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      fireEvent.click(saveButton())
      expect(await screen.findByText('The document context')).toBeInTheDocument()
      expect(screen.queryByText(AI_LABEL)).toBeNull()
    })

    it('asks for no feedback when collect_feedback is off', async () => {
      fx.suggestion[0] = sug('C1', { near_tie: true })
      fx.ai = aiInfo('ready', 'C1', 'C1')
      prep({ collect_feedback: false })
      renderPage()
      await waitFor(() => expect(card('C1')).toHaveAttribute('data-selected', 'true'))
      fireEvent.click(saveButton())
      await waitFor(() => expect(screen.getByTestId('mention-label')).toHaveTextContent('glucose'))
      expect(api.getFeedbackOptions).not.toHaveBeenCalled()
      expect(screen.queryByText(AI_LABEL)).toBeNull()
    })
  })
})
