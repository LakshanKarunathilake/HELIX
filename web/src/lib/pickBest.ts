import type { Candidate } from '@/types'
import { hasSemanticGroup } from '@/lib/semantic'

/** Copy of pickBest in pages/Annotate.tsx: highest score, then an entity-type match within the tie threshold. */
export function pickBest(
  dense: Candidate[], lexical: Candidate[],
  entityType: string, threshold: number,
): Candidate | null {
  const all = [...dense, ...lexical]
  if (!all.length) return null
  const byId = new Map<string, Candidate>()
  for (const c of all) {
    const prev = byId.get(c.id)
    if (!prev || (c.score ?? 0) > (prev.score ?? 0)) byId.set(c.id, c)
  }
  const pool = [...byId.values()].sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
  const topScore = pool[0].score ?? 0
  const tied = pool.filter(c => topScore - (c.score ?? 0) <= threshold)
  if (entityType) {
    const typeMatch = tied.find(c => hasSemanticGroup(c.semantic_groups, entityType))
    if (typeMatch) return typeMatch
  }
  return pool[0]
}
