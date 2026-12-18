import { Fragment } from 'react'
import type { ReactNode } from 'react'
import { Link, Navigate, useParams } from 'react-router-dom'
import ReactMarkdown from 'react-markdown'
import type { Components } from 'react-markdown'
import { ArrowLeft } from 'lucide-react'
// The guides are the repository's own Markdown files, imported as text so there is one copy.
// `../../../docs/guides` is the same relative path in the repository (web/src/pages -> docs/guides)
// and in the Docker build stage (/web/src/pages -> /docs/guides, see docker/Dockerfile.web).
import searchServerGuide from '../../../docs/guides/search-server-setup.md?raw'
import neo4jGuide from '../../../docs/guides/neo4j-setup.md?raw'

const GUIDES = {
  'search-server': { file: 'search-server-setup.md', source: searchServerGuide },
  neo4j: { file: 'neo4j-setup.md', source: neo4jGuide },
} as const
type GuideKey = keyof typeof GUIDES

const GUIDE_BY_FILE: Record<string, GuideKey> = Object.fromEntries(
  (Object.keys(GUIDES) as GuideKey[]).map(k => [GUIDES[k].file, k]),
)

// ── links ────────────────────────────────────────────────────────────────────

/** A guide's links: the other guide opens inside the app, https links open in a new tab, and
 *  a path to a repository file (for example `../kb-contract.md`) is shown as plain text, since
 *  the app does not serve repository files and the repository may be private. */
const A: Components['a'] = ({ href = '', children }) => {
  const [path, hash = ''] = href.split('#')
  const guide = GUIDE_BY_FILE[path.replace(/^\.\//, '')]
  if (guide) return <Link className="text-brand-600 hover:underline" to={`/help/${guide}${hash ? `#${hash}` : ''}`}>{children}</Link>
  if (/^https:\/\//i.test(href)) {
    return (
      <a className="text-brand-600 hover:underline break-words" href={href}
         target="_blank" rel="noopener noreferrer">{children}</a>
    )
  }
  return <span title={path}>{children}</span>
}

// ── tables ───────────────────────────────────────────────────────────────────
// react-markdown alone does not read pipe tables (that is a separate plugin), and the
// guides use them, so table blocks are cut out here and drawn as real tables; every
// cell is still rendered as Markdown (inline code, links).

type Block =
  | { kind: 'md'; text: string }
  | { kind: 'table'; head: string[]; rows: string[][] }

const cells = (line: string) =>
  line.trim().replace(/^\|/, '').replace(/\|$/, '').split(/(?<!\\)\|/).map(c => c.trim().replace(/\\\|/g, '|'))
const isRow = (line: string | undefined) => line !== undefined && /^\|.*\|\s*$/.test(line)
const isRule = (line: string | undefined) => line !== undefined && /^\|[\s:|-]+\|\s*$/.test(line) && line.includes('-')

export function splitTables(source: string): Block[] {
  const lines = source.split('\n')
  const blocks: Block[] = []
  let md: string[] = []
  let fenced = false
  const flush = () => { if (md.length) blocks.push({ kind: 'md', text: md.join('\n') }); md = [] }
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced
    if (!fenced && isRow(line) && isRule(lines[i + 1])) {
      flush()
      const head = cells(line)
      const rows: string[][] = []
      i += 2
      while (i < lines.length && isRow(lines[i])) rows.push(cells(lines[i++]))
      i--
      blocks.push({ kind: 'table', head, rows })
    } else {
      md.push(line)
    }
  }
  flush()
  return blocks
}

// ── elements ─────────────────────────────────────────────────────────────────

const components: Components = {
  a: A,
  h1: ({ children }) => <h1 className="text-2xl font-bold text-gray-900 mb-4">{children}</h1>,
  h2: ({ children }) => <h2 className="text-lg font-semibold text-gray-900 mt-8 mb-3">{children}</h2>,
  h3: ({ children }) => <h3 className="text-base font-semibold text-gray-900 mt-6 mb-2">{children}</h3>,
  p: ({ children }) => <p className="text-sm text-gray-700 leading-relaxed my-3">{children}</p>,
  ul: ({ children }) => <ul className="list-disc pl-6 my-3 space-y-1 text-sm text-gray-700">{children}</ul>,
  ol: ({ children }) => <ol className="list-decimal pl-6 my-3 space-y-1 text-sm text-gray-700">{children}</ol>,
  blockquote: ({ children }) => (
    <blockquote className="border-l-4 border-gray-200 pl-4 text-gray-600 my-3">{children}</blockquote>
  ),
  hr: () => <hr className="my-6 border-gray-200" />,
  // A fenced block arrives as <pre><code>; inline code as <code> alone.
  pre: ({ children }) => (
    <pre className="bg-gray-900 text-gray-100 text-xs rounded-lg p-4 my-3 overflow-x-auto [&>code]:bg-transparent [&>code]:p-0 [&>code]:text-gray-100">
      {children}
    </pre>
  ),
  code: ({ children }) => <code className="bg-gray-100 text-gray-800 rounded px-1 py-0.5 text-[0.85em]">{children}</code>,
  strong: ({ children }) => <strong className="font-semibold text-gray-900">{children}</strong>,
  // Raw HTML in a guide is never rendered, and neither are images.
  img: () => null,
}

// Inside a table cell the paragraph is just text.
const cellComponents: Components = { ...components, p: ({ children }) => <>{children}</> }

function Table({ head, rows }: { head: string[]; rows: string[][] }) {
  const cell = (text: string): ReactNode => (
    <ReactMarkdown components={cellComponents}>{text}</ReactMarkdown>
  )
  return (
    <div className="overflow-x-auto my-4 rounded-lg border border-gray-200">
      <table className="w-full text-sm">
        <thead className="bg-gray-50 text-left text-xs uppercase tracking-wide text-gray-500">
          <tr>{head.map((h, i) => <th key={i} className="px-3 py-2 font-medium">{cell(h)}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-gray-100">
          {rows.map((r, i) => (
            <tr key={i} className="align-top">
              {r.map((c, j) => <td key={j} className="px-3 py-2 text-gray-700">{cell(c)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Help() {
  const { guide = '' } = useParams<{ guide: string }>()
  if (!Object.prototype.hasOwnProperty.call(GUIDES, guide)) return <Navigate to="/" replace />
  const { source } = GUIDES[guide as GuideKey]
  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 py-6 sm:py-10">
      <Link to="/" className="inline-flex items-center gap-1 text-sm text-gray-500 hover:text-gray-800 mb-4">
        <ArrowLeft className="w-4 h-4" /> Back
      </Link>
      <article className="card p-5 sm:p-8 break-words">
        {splitTables(source).map((b, i) => (
          <Fragment key={i}>
            {b.kind === 'table'
              ? <Table head={b.head} rows={b.rows} />
              : <ReactMarkdown components={components}>{b.text}</ReactMarkdown>}
          </Fragment>
        ))}
      </article>
    </div>
  )
}
