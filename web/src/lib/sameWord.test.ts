import { describe, expect, it } from 'vitest'
import { normLabel, parseSpan } from '@/lib/sameWord'

describe('normLabel', () => {
  it.each([
    ['Metformin', 'metformin'],
    ['metformin,', 'metformin'],
    ['Type-2 DM', 'type 2 dm'],
    ['type 2 dm', 'type 2 dm'],
    ['  NSAID ', 'nsaid'],
    ['', ''],
    ['β-blocker', 'blocker'],
    ['Na+/K+ ATPase', 'na k atpase'],
  ])('%j -> %j', (input, expected) => {
    expect(normLabel(input)).toBe(expected)
  })
})

describe('parseSpan', () => {
  it('parses a valid span', () => expect(parseSpan('4-11', 20)).toEqual([4, 11]))
  it('rejects empty, malformed, reversed and outside spans', () => {
    expect(parseSpan('', 20)).toBeNull()
    expect(parseSpan(null, 20)).toBeNull()
    expect(parseSpan(undefined, 20)).toBeNull()
    expect(parseSpan('x', 20)).toBeNull()
    expect(parseSpan('9-3', 20)).toBeNull()
    expect(parseSpan('5-5', 20)).toBeNull()
    expect(parseSpan('0-999', 20)).toBeNull()
  })
})
