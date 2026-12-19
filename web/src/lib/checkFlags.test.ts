import { describe, expect, it } from 'vitest'
import { flaggedRows, groupMentions } from '@/lib/checkFlags'
import type { CheckMention } from '@/types'

const m = (idx: number, o: Partial<CheckMention> = {}): CheckMention => ({
  idx, label: 'x', span: '', selected: { kb: `ID${idx}` }, filled_from: null, head: idx,
  confidence: null, near_tie: false, unsure: false, suggested_id: '', ai: null, ...o,
})

describe('flaggedRows', () => {
  const iso = new Set(['ID0', 'ID1', 'ID2', 'ID3'])
  it('flags isolated and unsure', () => {
    expect(flaggedRows([m(0, { unsure: true })], iso, 'kb')).toEqual(new Set([0]))
  })
  it('does not flag isolated and sure', () => {
    expect(flaggedRows([m(1)], iso, 'kb').size).toBe(0)
  })
  it('flags near ties and ready AI answers', () => {
    const ai = { status: 'ready' as const, pick: 'a', rationale: '', final_pick: 'a' }
    expect(flaggedRows([m(4, { near_tie: true }), m(5, { ai })], new Set(), 'kb')).toEqual(new Set([4, 5]))
  })
  it('never flags filled rows', () => {
    expect(flaggedRows([m(2, { unsure: true, near_tie: true, filled_from: 0 })], iso, 'kb').size).toBe(0)
  })
})

describe('groupMentions', () => {
  const ms = [m(0), m(1), m(2, { filled_from: 0 }), m(3)]
  it('groups for C3', () => {
    const g = groupMentions(ms, new Set([0, 1]), new Set([1]), true)
    expect(g.toCheck.map(x => x.idx)).toEqual([0])
    expect(g.filled.map(x => x.idx)).toEqual([2])
    expect(g.rest.map(x => x.idx)).toEqual([1, 3])
  })
  it('groups for C1/C2 without toCheck', () => {
    const g = groupMentions(ms, new Set([0]), new Set(), false)
    expect(g.toCheck).toEqual([])
    expect(g.filled.map(x => x.idx)).toEqual([2])
    expect(g.rest.map(x => x.idx)).toEqual([0, 1, 3])
  })
})
