import type { AiStatusShown, RowProvenance } from '@/api/client'
import type { AiInfo, Candidate, PanelName } from '@/types'

/** Stored selections are pipe-joined ids; "NIL" and "" are single-valued sentinels. */
export const parseIds = (v?: string): string[] =>
  v && v !== 'NIL' ? v.split('|').map(s => s.trim()).filter(Boolean) : []

/** The list on screen as the server stores it (it keeps at most 200), as `api.shownList`. */
const shownList = (list: Candidate[]) =>
  list.slice(0, 200).map(c => ({ id: c.id, score: c.score ?? null }))

export interface ProvenanceInput {
  /** The value being saved (pipe-joined ids, or NIL). */
  selection: string
  interacted: boolean
  /** The dense list as shown; rank 1 is the old screen's `top1_id`. */
  dense: Candidate[]
  /** Time on this mention so far. */
  elapsedMs: number
  manualEntry: boolean
  panels: PanelName[]
  /** What the screen showed as the pick when the mention opened ('' = nothing). */
  preselectedId: string
  /** The AI note's state when the mention opened, or `ready_late` (see `aiStatusForSave`);
   *  left out when no note was shown. */
  aiStatusShown?: AiStatusShown
  /** What saved the row (study sessions record it as `_trigger`). */
  trigger?: 'next' | 'countdown' | 'document_check'
  /** The search's answer for this mention, once it came: ms since the mention opened (left
   *  out when not measured) and whether it failed. With it the list on screen (`dense`) is
   *  reported, [] when nothing came; without it, no list is reported. */
  search?: { ms?: number; failed: boolean }
  /** Time the page was hidden or out of focus while the mention was open. */
  awayMs?: number
}

/**
 * The `_ai_status` a save records: the AI answer's state when the mention opened, or
 * `ready_late` when it was not ready then (none, pending or unavailable) but the answer
 * was shown on screen before the save. Undefined when the mention had no AI note.
 */
export function aiStatusForSave(
  atOpen: AiInfo['status'] | undefined, shownBeforeSave: boolean,
): AiStatusShown | undefined {
  if (atOpen && atOpen !== 'ready' && shownBeforeSave) return 'ready_late'
  return atOpen
}

/**
 * The pilot-study signals sent with a person's save, the same on the mention
 * screen and in the document check. The server derives the method label from them.
 */
export function buildProvenance(p: ProvenanceInput): RowProvenance {
  const rank = p.dense.findIndex(c => c.id === (parseIds(p.selection)[0] ?? ''))
  return {
    elapsed_ms: Math.round(p.elapsedMs),
    selected_rank: rank >= 0 ? rank + 1 : null,
    top1_id: p.dense[0]?.id ?? '',
    user_interacted: p.interacted,
    manual_entry: p.manualEntry,
    panels: p.panels,
    preselected_id: p.preselectedId,
    ...(p.aiStatusShown ? { ai_status_shown: p.aiStatusShown } : {}),
    ...(p.trigger ? { trigger: p.trigger } : {}),
    ...(p.search ? {
      candidates: shownList(p.dense),
      ...(p.search.ms !== undefined ? { search_ms: Math.round(p.search.ms) } : {}),
      search_failed: p.search.failed,
    } : {}),
    ...(p.awayMs !== undefined ? { away_ms: Math.round(p.awayMs) } : {}),
  }
}
