import { useState } from 'react'
import { AlertCircle, CheckCircle2 } from 'lucide-react'
import * as api from '@/api/client'
import { describeSemantics } from '@/lib/semantic'

type Lookup = { state: 'loading' } | { state: 'done'; result: api.EntityLookup }

/**
 * A typed KB id, resolved against the index before it is accepted (as on the old
 * screen). A miss is not an error: the annotator is told and can still commit it.
 */
export function ManualIdEntry({ sessionName, kbName, onPick, onLookup }: {
  sessionName: string
  kbName: string
  /** The id to add to the selection (typed by hand). */
  onPick: (id: string) => void
  /** A lookup was started (logged as the "lookup" panel). */
  onLookup: () => void
}) {
  const [value, setValue] = useState('')
  const [lookup, setLookup] = useState<Lookup | undefined>()

  const resolve = async () => {
    const id = value.trim()
    if (!id) return
    onLookup()
    setLookup({ state: 'loading' })
    try {
      const result = await api.lookupEntity(sessionName, kbName, id)
      setLookup({ state: 'done', result })
      if (result.found) {
        onPick(result.id)
        setValue('')
      }
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e)
      setLookup({ state: 'done', result: { found: false, id, message } })
    }
  }

  const useAnyway = (id: string) => {
    onPick(id)
    setValue('')
    setLookup(undefined)
  }

  const r = lookup?.state === 'done' ? lookup.result : null
  return (
    <div className="pt-1 space-y-2">
      <div className="flex gap-2">
        <input
          className="input text-sm flex-1 min-w-0"
          placeholder="Or enter a KB id manually…"
          value={value}
          onChange={e => { setValue(e.target.value); setLookup(undefined) }}
          onKeyDown={e => { if (e.key === 'Enter') void resolve() }}
        />
        <button
          className="btn-secondary text-sm"
          disabled={!value.trim() || lookup?.state === 'loading'}
          onClick={() => void resolve()}
        >
          {lookup?.state === 'loading' ? '…' : 'Look up'}
        </button>
      </div>

      {r?.found && (
        <div className="border border-emerald-300 bg-emerald-50 rounded-lg px-3 py-2">
          <div className="flex items-center gap-2 max-sm:flex-wrap">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 flex-shrink-0" />
            <span className="text-sm font-semibold text-emerald-800 break-words min-w-0">{r.label}</span>
            <code className="text-xs font-mono text-emerald-700">{r.id}</code>
          </div>
          {describeSemantics(r.semantic_groups, r.semantic_types) && (
            <p className="text-xs text-emerald-700 mt-1">{describeSemantics(r.semantic_groups, r.semantic_types)}</p>
          )}
          {r.aliases?.length > 1 && (
            <p className="text-xs text-emerald-600 mt-1 break-words">
              {r.aliases.length} aliases: {r.aliases.slice(0, 4).join(', ')}
              {r.aliases.length > 4 ? ' …' : ''}
            </p>
          )}
          {r.definition && <p className="text-xs text-emerald-700 mt-1 line-clamp-3">{r.definition}</p>}
        </div>
      )}
      {r && !r.found && (
        <div className="border border-amber-400 bg-amber-50 rounded-lg px-3 py-2">
          <div className="flex items-start gap-2 max-sm:flex-wrap">
            <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
            <div className="flex-1 min-w-0">
              <p className="text-sm font-semibold text-amber-800">Not in the index</p>
              <p className="text-xs text-amber-700 break-words">{r.message}</p>
              <p className="text-xs text-amber-600 mt-1">
                Check for a typo — or commit it anyway if the concept is genuinely absent from the dictionary.
              </p>
            </div>
            <button className="btn-secondary text-xs flex-shrink-0" onClick={() => useAnyway(r.id)}>
              Use anyway
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
