/** The line under the document context on a head with repeats (spec 5.4); "1 more time" for one. */
export function SameWordLine({ count }: { count: number }) {
  return (
    <p className="text-sm text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 break-words">
      {`Same word, ${count} more ${count === 1 ? 'time' : 'times'} in this document (outlined). They get the pick you make here and are skipped. One can be split off in the document check.`}
    </p>
  )
}

/** On a shown repeat: which mention (1-based position in the document) its pick came from. */
export function FilledFromNote({ position }: { position: number }) {
  return (
    <p className="mt-3 text-sm text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-1.5">
      {`Filled from mention ${position}`}
    </p>
  )
}
