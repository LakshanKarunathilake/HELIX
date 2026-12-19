import type { SessionConfig } from '@/types'

/** The new annotation screen needs one KB and a document column, and none of the
 *  modes it does not cover (review queue, live LLM re-rank, gold preview). */
export function usesFlowV2(cfg: SessionConfig): boolean {
  return (
    cfg.kbs.length === 1 &&
    !!cfg.doc_id_col &&
    !cfg.review_mode &&
    !cfg.enable_llm_rerank &&
    !cfg.debug_show_gold
  )
}
