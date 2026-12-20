import { describe, expect, it } from 'vitest'
import { preselect } from '@/lib/preselect'
import type { AiInfo, Candidate, Suggestion } from '@/types'

const cand = (id: string, score: number): Candidate => ({
  id, label: id, score, matched_alias: '', aliases: [], semantic_groups: '',
  semantic_types: '', definition: '',
})
const sug = (ai: AiInfo | null): Suggestion => ({
  id: 'S', name: 'S', type: '', confidence: 0.9, source: 'ranker',
  near_tie: false, unsure: false, ai,
})
const ai = (status: AiInfo['status'], final_pick: string): AiInfo => ({
  status, pick: final_pick, rationale: '', final_pick,
})
const cands = { dense: [cand('D', 0.8)], lexical: [] as Candidate[] }
const base = { enableAutoSelect: true, candidates: cands, entityType: '', threshold: 0.02 }

describe('preselect', () => {
  it('selects nothing when auto-select is off (C1)', () => {
    expect(preselect({ ...base, enableAutoSelect: false, suggestion: sug(null) }))
      .toEqual({ id: '', source: 'none' })
  })
  it('uses the AI final pick when ready', () => {
    expect(preselect({ ...base, suggestion: sug(ai('ready', 'X')) })).toEqual({ id: 'X', source: 'ai' })
  })
  it('reports rankers when the model said NIL (final pick equals suggestion)', () => {
    expect(preselect({ ...base, suggestion: sug(ai('ready', 'S')) })).toEqual({ id: 'S', source: 'rankers' })
  })
  it('uses the suggestion while the AI is pending', () => {
    expect(preselect({ ...base, suggestion: sug(ai('pending', '')) })).toEqual({ id: 'S', source: 'rankers' })
  })
  it('falls back to search candidates without a suggestion', () => {
    expect(preselect({ ...base, suggestion: null })).toEqual({ id: 'D', source: 'search' })
  })
  it('selects nothing without suggestion or candidates', () => {
    expect(preselect({ ...base, suggestion: null, candidates: undefined })).toEqual({ id: '', source: 'none' })
  })
})
