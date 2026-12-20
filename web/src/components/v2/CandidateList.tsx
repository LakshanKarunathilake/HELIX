import { CandidateCard } from '@/components/CandidateCard'
import { LinksTo } from './LinksTo'
import type { Candidate, PanelName, Suggestion } from '@/types'

/** A prepared suggestion the search did not return, shown as a card of its own (spec 5.3). */
function suggestedOnly(s: Suggestion | null, listed: Set<string>): Candidate[] {
  if (!s || !s.id || s.id === 'NIL' || listed.has(s.id)) return []
  return [{
    id: s.id, label: s.name || s.id, score: null, matched_alias: '', aliases: [],
    semantic_groups: '', semantic_types: s.type ?? '', definition: '',
  }]
}

/** The AI's final pick when neither the search nor the prepared suggestion has it (it comes
 *  from round 2's first ten, which can differ from the live search): a card of its own. */
function aiOnly(id: string | null | undefined, listed: Set<string>): Candidate[] {
  if (!id || id === 'NIL' || listed.has(id)) return []
  return [{
    id, label: id, score: null, matched_alias: '', aliases: [],
    semantic_groups: '', semantic_types: '', definition: '',
  }]
}

/**
 * The mention's candidates as on the old screen, each wrapped with its selected
 * state (`data-selected`), a "Suggested" tag on the prepared suggestion and, in
 * C3, the "links to" line under it.
 */
export function CandidateList({
  dense, lexical, suggestion, selectedIds, onSelect, onPanelOpen, aiPickId, aiFinalPick, links,
}: {
  dense: Candidate[]
  lexical: Candidate[]
  suggestion: Suggestion | null
  selectedIds: string[]
  onSelect: (id: string) => void
  onPanelOpen: (panel: PanelName) => void
  aiPickId: string | null
  /** The AI answer's final pick (when ready); shown as its own card if not listed. */
  aiFinalPick?: string | null
  /** Names of the document's picks a candidate links to; null = no lines (not C3, or no graph). */
  links: ((id: string) => string[]) | null
}) {
  const listed = new Set([...dense, ...lexical].map(c => c.id))
  const extra = suggestedOnly(suggestion, listed)
  const aiExtra = aiOnly(aiFinalPick, new Set([...listed, ...extra.map(c => c.id), suggestion?.id ?? '']))
  const showBoth = dense.length > 0 && lexical.length > 0

  const group = (list: Candidate[], title: string, titleClass: string) => (
    <div>
      {title && <p className={`text-xs font-semibold uppercase tracking-wide mb-2 ${titleClass}`}>{title}</p>}
      <div className="space-y-2">
        {list.map((c, j) => {
          const selected = selectedIds.includes(c.id)
          const suggested = !!suggestion && c.id === suggestion.id
          return (
            <div key={c.id + j} data-candidate-id={c.id} data-selected={selected ? 'true' : 'false'} className="min-w-0 space-y-1">
              <CandidateCard
                candidate={c}
                rank={j + 1}
                selected={selected}
                onSelect={onSelect}
                onPanelOpen={onPanelOpen}
                aiPick={!!aiPickId && c.id === aiPickId}
              />
              {(suggested || links) && (
                <div className="px-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0">
                  {suggested && (
                    <span className="text-[11px] font-semibold text-emerald-800 bg-emerald-100 rounded-full px-2">
                      Suggested
                    </span>
                  )}
                  {links && <LinksTo candidateId={c.id} links={links(c.id)} />}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )

  if (!dense.length && !lexical.length && !extra.length && !aiExtra.length) {
    return <p className="text-sm text-gray-500">No candidates found.</p>
  }
  return (
    <div className="space-y-5">
      {aiExtra.length > 0 && group(aiExtra, 'AI pick (not in the search results)', 'text-violet-700')}
      {extra.length > 0 && group(extra, 'Suggested (not in the search results)', 'text-emerald-700')}
      {dense.length > 0 && group(dense, showBoth ? 'Dense search (FAISS)' : '', 'text-brand-600')}
      {lexical.length > 0 && group(lexical, showBoth ? 'Lexical search (BM25 + n-gram)' : '', 'text-violet-600')}
    </div>
  )
}
