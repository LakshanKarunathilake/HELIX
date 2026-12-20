import type { CheckMention } from '@/types'

/**
 * Rows the end-of-document check asks the person to look at (spec 5.6): an isolated and
 * unsure pick, or a row that carries an AI note (`aiNotes`: near_tie_llm on; the row has a
 * stored answer). A near tie with no answer is not flagged. Filled rows never are (their head is).
 */
export function flaggedRows(
  mentions: CheckMention[], isolated: Set<string>, kb: string, aiNotes: boolean,
): Set<number> {
  const out = new Set<number>()
  for (const m of mentions) {
    if (m.filled_from !== null) continue
    const pick = m.selected?.[kb] ?? ''
    const hasAi = aiNotes && m.ai?.status === 'ready'
    if (hasAi || (m.unsure && pick !== '' && isolated.has(pick))) out.add(m.idx)
  }
  return out
}

export function groupMentions(
  mentions: CheckMention[], flagged: Set<number>, checked: Set<number>, graphMode: boolean,
): { toCheck: CheckMention[]; filled: CheckMention[]; rest: CheckMention[] } {
  const toCheck: CheckMention[] = []
  const filled: CheckMention[] = []
  const rest: CheckMention[] = []
  for (const m of mentions) {
    if (m.filled_from !== null) filled.push(m)
    else if (graphMode && flagged.has(m.idx) && !checked.has(m.idx)) toCheck.push(m)
    else rest.push(m)
  }
  return { toCheck, filled, rest }
}
