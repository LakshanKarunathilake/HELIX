import { CheckCircle2, ClipboardCheck, Download, NotebookPen } from 'lucide-react'

/** The mention screen's top bar: where the annotator is in the session and the document. */
export function MentionHeader({ sessionName, docId, position, filled, reflection, onExport, onOpenCheck }: {
  sessionName: string
  docId?: string
  /** k of n among the mentions this annotator visits; null while the document loads. */
  position: { k: number; n: number } | null
  /** Other mentions of the document filled from the same word. */
  filled: number
  /** Feedback sessions only. */
  reflection?: { done: boolean; open: () => void }
  onExport: () => void
  /** Opens the document check (spec 5.6: it "can be reopened from the header"); absent = no button. */
  onOpenCheck?: () => void
}) {
  return (
    <div className="bg-white border-b border-gray-200 px-6 py-3 max-md:px-3 max-md:py-2 flex-shrink-0">
      <div className="max-w-4xl mx-auto flex items-center justify-between gap-3 max-md:flex-col max-md:items-stretch max-md:gap-2">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 min-w-0">
          <span className="text-xs text-gray-500 bg-gray-100 rounded px-2 py-0.5 break-all">{sessionName}</span>
          {docId && (
            <span className="text-xs text-gray-500 break-all">
              Document <span className="font-mono">{docId}</span>
            </span>
          )}
          {position && position.k > 0 && (
            <span className="text-sm font-semibold text-gray-900">{`Mention ${position.k} of ${position.n}`}</span>
          )}
          {filled > 0 && (
            <span className="text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-full px-2.5 py-0.5">
              {`${filled} more filled from the same word`}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 flex-shrink-0">
          {reflection && (
            <button
              className="btn-secondary text-xs py-1"
              onClick={reflection.open}
              title="Rank the hints by usefulness for this session"
            >
              <NotebookPen className="w-3.5 h-3.5" /> Reflection
              {reflection.done && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />}
            </button>
          )}
          {onOpenCheck && (
            <button className="btn-secondary text-xs py-1" onClick={onOpenCheck}>
              <ClipboardCheck className="w-3.5 h-3.5" /> Document check
            </button>
          )}
          <button className="btn-secondary text-xs py-1" onClick={onExport}>
            <Download className="w-3.5 h-3.5" /> <span className="max-md:sr-only">CSV</span>
          </button>
        </div>
      </div>
    </div>
  )
}
