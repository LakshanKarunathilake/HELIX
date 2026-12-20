import { describe, expect, it } from 'vitest'
import { pickBest } from '@/lib/pickBest'
import type { Candidate } from '@/types'

const c = (id: string, score: number | null, groups = ''): Candidate => ({
  id, label: id, score, matched_alias: '', aliases: [], semantic_groups: groups,
  semantic_types: '', definition: '',
})

describe('pickBest', () => {
  it('returns null with no candidates', () => expect(pickBest([], [], '', 0.02)).toBeNull())
  it('takes the top score', () => {
    expect(pickBest([c('A', 0.9), c('B', 0.5)], [], '', 0.02)?.id).toBe('A')
  })
  it('prefers an entity-type match within the tie threshold', () => {
    expect(pickBest([c('A', 0.9, 'DISO'), c('B', 0.89, 'CHEM')], [], 'CHEM', 0.02)?.id).toBe('B')
  })
  it('ignores a type match outside the threshold', () => {
    expect(pickBest([c('A', 0.9, 'DISO'), c('B', 0.5, 'CHEM')], [], 'CHEM', 0.02)?.id).toBe('A')
  })
  it('deduplicates by id keeping the higher score', () => {
    expect(pickBest([c('A', 0.2), c('B', 0.5)], [c('A', 0.8)], '', 0.02)?.id).toBe('A')
  })
})
