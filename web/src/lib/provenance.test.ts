import { describe, it, expect } from 'vitest'
import { buildProvenance, parseIds } from '@/lib/provenance'
import type { Candidate } from '@/types'

const cand = (id: string): Candidate => ({
  id, label: id, score: 1, matched_alias: '', aliases: [], semantic_groups: '', semantic_types: '', definition: '',
})

describe('parseIds', () => {
  it('splits pipe-joined ids and drops NIL and blanks', () => {
    expect(parseIds('A| B |')).toEqual(['A', 'B'])
    expect(parseIds('NIL')).toEqual([])
    expect(parseIds('')).toEqual([])
    expect(parseIds(undefined)).toEqual([])
  })
})

describe('buildProvenance', () => {
  it('ranks the first selected id among the dense candidates', () => {
    expect(buildProvenance({
      selection: 'B|C', interacted: true, dense: [cand('A'), cand('B')], elapsedMs: 1234.6,
      manualEntry: false, panels: ['definition'], preselectedId: 'A', aiStatusShown: 'ready',
    })).toEqual({
      elapsed_ms: 1235, selected_rank: 2, top1_id: 'A', user_interacted: true, manual_entry: false,
      panels: ['definition'], preselected_id: 'A', ai_status_shown: 'ready',
    })
  })

  it('has no rank for NIL or an id outside the list, and no AI status when none was shown', () => {
    const p = buildProvenance({
      selection: 'NIL', interacted: false, dense: [], elapsedMs: 10,
      manualEntry: true, panels: [], preselectedId: '',
    })
    expect(p).toEqual({
      elapsed_ms: 10, selected_rank: null, top1_id: '', user_interacted: false, manual_entry: true,
      panels: [], preselected_id: '',
    })
    expect('ai_status_shown' in p).toBe(false)
    expect(buildProvenance({
      selection: 'Z', interacted: true, dense: [cand('A')], elapsedMs: 0,
      manualEntry: false, panels: [], preselectedId: 'A',
    }).selected_rank).toBeNull()
  })
})
