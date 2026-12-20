import { describe, it, expect } from 'vitest'
import { usesFlowV2 } from '@/lib/flowV2'
import type { SessionConfig } from '@/types'

const base = { kbs: [{}], doc_id_col: 'doc' } as unknown as SessionConfig
const cfg = (o: Record<string, unknown>) => ({ ...base, ...o }) as SessionConfig

describe('usesFlowV2', () => {
  it('is true for one KB and a document column', () => {
    expect(usesFlowV2(base)).toBe(true)
  })
  it('is false for two KBs', () => {
    expect(usesFlowV2(cfg({ kbs: [{}, {}] }))).toBe(false)
  })
  it('is false without a document column', () => {
    expect(usesFlowV2(cfg({ doc_id_col: '' }))).toBe(false)
    expect(usesFlowV2(cfg({ doc_id_col: null }))).toBe(false)
  })
  it.each(['review_mode', 'enable_llm_rerank', 'debug_show_gold'])('is false with %s', (k) => {
    expect(usesFlowV2(cfg({ [k]: true }))).toBe(false)
  })
})
