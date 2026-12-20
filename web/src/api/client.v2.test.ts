import { afterEach, describe, expect, it, vi } from 'vitest'
import { askAi, getDocumentCheck, postCheckEvent, saveRow } from './client'

function mockFetch(payload: unknown = {}) {
  const f = vi.fn(async () => ({ ok: true, status: 200, json: async () => payload }))
  vi.stubGlobal('fetch', f)
  return f
}
const call = (f: ReturnType<typeof mockFetch>) =>
  (f.mock.calls as unknown as [string, RequestInit | undefined][])[0]

afterEach(() => vi.unstubAllGlobals())

describe('annotation flow v2 calls', () => {
  it('askAi posts the row index', async () => {
    const f = mockFetch({ asked: [1], pending: [2] })
    const out = await askAi('s1', 7)
    const [url, init] = call(f)
    expect(url).toBe('/api/sessions/s1/documents/ask-ai')
    expect(init?.method).toBe('POST')
    expect(JSON.parse(init?.body as string)).toEqual({ idx: 7 })
    expect(out).toEqual({ asked: [1], pending: [2] })
  })

  it('getDocumentCheck gets the check by idx', async () => {
    const f = mockFetch({ doc_id: 'd', kb_names: [], unsure_cut: null, mentions: [], check: null })
    await getDocumentCheck('s1', 3)
    const [url, init] = call(f)
    expect(url).toBe('/api/sessions/s1/documents/check?idx=3')
    expect(init?.method).toBeUndefined()
  })

  it('postCheckEvent posts the body unchanged', async () => {
    const f = mockFetch({})
    await postCheckEvent('s1', { idx: 3, event: 'open', flagged: [4, 5] })
    const [url, init] = call(f)
    expect(url).toBe('/api/sessions/s1/documents/check')
    expect(init?.method).toBe('POST')
    expect(JSON.parse(init?.body as string)).toEqual({ idx: 3, event: 'open', flagged: [4, 5] })
  })
})

describe('saveRow flags', () => {
  const body = (f: ReturnType<typeof mockFetch>) => call(f)[1]?.body as string

  it('without opts sends neither flag', async () => {
    const f = mockFetch({ ok: true })
    await saveRow('s1', 2, { UMLS: 'C1' }, null)
    expect(body(f)).toBe(JSON.stringify({ annotations: { UMLS: 'C1' }, llm_used: null }))
  })

  it('auto keeps its old body', async () => {
    const f = mockFetch({ ok: true })
    await saveRow('s1', 2, { UMLS: 'C1' }, null, undefined, { auto: true })
    expect(body(f)).toBe(JSON.stringify({ annotations: { UMLS: 'C1' }, llm_used: null, auto: true }))
  })

  it('fill_same_word is sent alone when true', async () => {
    const f = mockFetch({ ok: true, filled: [3] })
    const out = await saveRow('s1', 2, { UMLS: 'C1' }, null, undefined, { fill_same_word: true })
    const sent = JSON.parse(body(f))
    expect(sent.fill_same_word).toBe(true)
    expect('split' in sent).toBe(false)
    expect(out.filled).toEqual([3])
  })

  it('false flags are not sent; provenance fields pass through', async () => {
    const f = mockFetch({ ok: true })
    await saveRow('s1', 2, {}, null, { preselected_id: 'C9', ai_status_shown: 'ready' },
      { fill_same_word: false, split: true })
    const sent = JSON.parse(body(f))
    expect('fill_same_word' in sent).toBe(false)
    expect(sent.split).toBe(true)
    expect(sent.preselected_id).toBe('C9')
    expect(sent.ai_status_shown).toBe('ready')
  })
})
