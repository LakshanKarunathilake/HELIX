/** Same rule as eltool/graph_client.py: lower-case, runs of non [0-9a-z] -> one space, trim. */
export function normLabel(text: string): string {
  return text.toLowerCase().replace(/[^0-9a-z]+/g, ' ').trim()
}

/** "4-11" -> [4, 11]; null when malformed, empty, start >= end or outside [0, textLength]. */
export function parseSpan(
  span: string | null | undefined,
  textLength: number,
): [number, number] | null {
  if (!span) return null
  const m = /^\s*(\d+)\s*-\s*(\d+)\s*$/.exec(span)
  if (!m) return null
  const start = Number(m[1])
  const end = Number(m[2])
  if (start >= end || end > textLength) return null
  return [start, end]
}
