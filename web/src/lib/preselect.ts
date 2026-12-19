import type { Candidate, Suggestion } from '@/types'
import { pickBest } from '@/lib/pickBest'

export type PreselectSource = 'none' | 'search' | 'rankers' | 'ai'

export interface PreselectInput {
  enableAutoSelect: boolean
  suggestion: Suggestion | null
  candidates: { dense: Candidate[]; lexical: Candidate[] } | undefined
  entityType: string
  threshold: number
}

/** What the mention screen pre-selects, and where it came from. */
export function preselect(input: PreselectInput): { id: string; source: PreselectSource } {
  const none = { id: '', source: 'none' as const }
  if (!input.enableAutoSelect) return none
  const s = input.suggestion
  if (s) {
    if (s.ai?.status === 'ready' && s.ai.final_pick) {
      return { id: s.ai.final_pick, source: s.ai.final_pick === s.id ? 'rankers' : 'ai' }
    }
    return { id: s.id, source: 'rankers' }
  }
  if (input.candidates) {
    const best = pickBest(
      input.candidates.dense ?? [], input.candidates.lexical ?? [],
      input.entityType, input.threshold,
    )
    if (best) return { id: best.id, source: 'search' }
  }
  return none
}
