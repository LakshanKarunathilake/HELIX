import { useEffect, useMemo, useRef } from 'react'
import { parseSpan } from '@/lib/sameWord'

interface Piece { start: number; end: number; kind: 'current' | 'same' }

function buildPieces(
  text: string, current: string | null, outlined: string[], label?: string,
): Piece[] {
  const pieces: Piece[] = []
  let cur = parseSpan(current, text.length)
  if (!cur && label) {
    const i = text.toLowerCase().indexOf(label.toLowerCase())
    if (i >= 0) cur = [i, i + label.length]
  }
  if (cur) pieces.push({ start: cur[0], end: cur[1], kind: 'current' })
  for (const s of outlined) {
    const sp = parseSpan(s, text.length)
    if (!sp) continue
    if (pieces.some(p => sp[0] < p.end && p.start < sp[1])) continue
    pieces.push({ start: sp[0], end: sp[1], kind: 'same' })
  }
  return pieces.sort((a, b) => a.start - b.start)
}

export function DocumentContext({ text, current, outlined, label, compact }: {
  text: string | null
  current: string | null
  outlined: string[]
  label?: string
  compact?: boolean
}) {
  const box = useRef<HTMLParagraphElement>(null)
  const pieces = useMemo(
    () => (text == null ? [] : buildPieces(text, current, outlined, label)),
    [text, current, outlined, label],
  )
  useEffect(() => {
    const mark = box.current?.querySelector('mark[data-current]') as HTMLElement | null
    mark?.scrollIntoView?.({ block: 'center' })
  }, [text, current, label])

  if (text == null) {
    return (
      <div className="card p-4">
        <p className="text-sm text-gray-500">No document context for this mention.</p>
      </div>
    )
  }
  const nodes: React.ReactNode[] = []
  let pos = 0
  pieces.forEach((p, i) => {
    if (p.start > pos) nodes.push(<span key={`t${i}`}>{text.slice(pos, p.start)}</span>)
    const chunk = text.slice(p.start, p.end)
    nodes.push(p.kind === 'current'
      ? <mark key={`m${i}`} data-current className="bg-yellow-200 text-yellow-900 rounded px-0.5">{chunk}</mark>
      : <mark key={`m${i}`} data-same className="bg-transparent text-inherit rounded px-0.5 outline-dashed outline-1 outline-amber-500">{chunk}</mark>)
    pos = p.end
  })
  if (pos < text.length) nodes.push(<span key="tail">{text.slice(pos)}</span>)

  return (
    <div className="card p-4 space-y-2">
      <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Document context</p>
      <p
        ref={box}
        className={`text-sm text-gray-700 leading-relaxed whitespace-pre-wrap break-words overflow-y-auto ${compact ? 'max-h-44' : 'max-h-96 max-md:max-h-44'}`}
      >
        {nodes}
      </p>
    </div>
  )
}
