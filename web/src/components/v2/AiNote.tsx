import type { AiInfo, Suggestion } from '@/types'

export function AiNote({ ai, selectedId, candidateName, onUse, late, preselected = false }: {
  ai: AiInfo | null
  suggestion: Suggestion | null
  selectedId: string | null
  candidateName: (id: string) => string | null | undefined
  onUse: (id: string) => void
  late: boolean
  /** The answer was ready when the mention opened and its final pick was pre-selected (spec 5.10). */
  preselected?: boolean
}) {
  if (!ai || ai.status === 'none') return null
  const box = 'rounded-lg border border-brand-200 bg-brand-50 px-3 py-2 text-sm text-gray-700 break-words'
  if (ai.status === 'pending') return <div className={box}>AI is checking…</div>
  if (ai.status === 'unavailable') {
    return <div className={box}>The AI could not be reached; the ranker's suggestion stands.</div>
  }
  const show = (id: string) => (id === 'NIL' ? 'no match (NIL)' : candidateName(id) || id)
  const offer = late && ai.final_pick !== selectedId
  return (
    <div className={`${box} space-y-1`}>
      <p>
        <span className="font-semibold">AI pick:</span> {show(ai.pick)}
        {preselected && (
          <span className="text-gray-500">
            {' '}{ai.pick === ai.final_pick ? 'Pre-selected.' : "The ranker's pick is pre-selected."}
          </span>
        )}
      </p>
      {ai.rationale && <p className="text-gray-600">{ai.rationale}</p>}
      {offer && (
        <button type="button" className="btn-secondary text-xs" onClick={() => onUse(ai.final_pick)}>
          Use this
        </button>
      )}
    </div>
  )
}
