import type { AiStatusShown, RowProvenance } from '@/api/client'
import type { AiInfo, Candidate, PanelName } from '@/types'

/** Stored selections are pipe-joined ids; "NIL" and "" are single-valued sentinels. */
export const parseIds = (v?: string): string[] =>
  v && v !== 'NIL' ? v.split('|').map(s => s.trim()).filter(Boolean) : []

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
  }
}
