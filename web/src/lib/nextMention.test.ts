import { describe, expect, it } from 'vitest'
import { nextToVisit } from '@/lib/nextMention'
import type { CheckMention } from '@/types'

const m = (idx: number, selected: Record<string, string> = {}, filled_from: number | null = null): CheckMention => ({
  idx, label: 'x', span: '', selected, filled_from, head: idx, confidence: null,
  near_tie: false, unsure: false, suggested_id: '', ai: null,
})

describe('nextToVisit', () => {
  it('skips filled and saved rows', () => {
    const ms = [m(0), m(1, { kb: 'A' }), m(2, {}, 0), m(3)]
    expect(nextToVisit(ms, 0)).toBe(3)
  })
  it('wraps to an earlier unsaved row', () => {
    const ms = [m(0), m(1, { kb: 'A' }), m(2, { kb: 'B' })]
    expect(nextToVisit(ms, 2)).toBe(0)
  })
  it('treats whitespace-only values as unsaved', () => {
    expect(nextToVisit([m(0, { kb: '  ' }), m(1)], 1)).toBe(0)
  })
  it("returns 'check' when only filled or saved rows remain", () => {
    const ms = [m(0, { kb: 'A' }), m(1, {}, 0), m(2, {}, 0)]
    expect(nextToVisit(ms, 0)).toBe('check')
  })
})
