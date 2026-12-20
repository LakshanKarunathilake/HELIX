import type { CheckMention } from '@/types'

export function hasSavedValue(m: CheckMention): boolean {
  return Object.values(m.selected ?? {}).some(v => (v ?? '').trim() !== '')
}

/** Next mention (document order) with no saved value and no fill; wraps once; otherwise 'check'. */
export function nextToVisit(mentions: CheckMention[], currentIdx: number): number | 'check' {
  const open = (m: CheckMention) => !hasSavedValue(m) && m.filled_from === null
  const after = mentions.find(m => m.idx > currentIdx && open(m))
  if (after) return after.idx
  const before = mentions.find(m => m.idx < currentIdx && open(m))
  return before ? before.idx : 'check'
}
