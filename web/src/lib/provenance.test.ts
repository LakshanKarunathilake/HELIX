import { describe, it, expect } from 'vitest'
import { aiStatusForSave, buildProvenance, parseIds } from '@/lib/provenance'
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

describe('aiStatusForSave', () => {
  it('is ready_late when the answer was not ready at open but shown before the save', () => {
    expect(aiStatusForSave('pending', true)).toBe('ready_late')
    expect(aiStatusForSave('none', true)).toBe('ready_late')
    expect(aiStatusForSave('unavailable', true)).toBe('ready_late')
  })
  it('keeps the status at open in every other case', () => {
    expect(aiStatusForSave('ready', true)).toBe('ready')
    expect(aiStatusForSave('pending', false)).toBe('pending')
    expect(aiStatusForSave('none', false)).toBe('none')
    expect(aiStatusForSave('unavailable', false)).toBe('unavailable')
    expect(aiStatusForSave(undefined, true)).toBeUndefined()
  })
})
