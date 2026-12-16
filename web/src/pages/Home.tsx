import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router-dom'
import { ClipboardCheck, PenLine, Settings, ArrowRight, PlusCircle, Loader2, Download, ChevronDown, CheckCircle2 } from 'lucide-react'
import * as api from '@/api/client'
import { useAuth } from '@/hooks/useAuth'

const reviewPath = (name: string) => `/review/${encodeURIComponent(name)}`

/** A self-service session is stored as `u<owner id>-<slug>`; its owner sees just the slug. */
const ownName = (name: string) => name.replace(/^u\d+-/, '')

/** What a card shows besides its progress: the tag, the shown name and an admin's owner line. */
interface CardInfo {
  label: string
  tag?: 'Own' | 'Shared'
  owner?: string
}

export function Home() {
  const navigate = useNavigate()
  const { isAdmin, auth, user, loading } = useAuth()
  // Reviewing exists only with accounts: never offered when auth is off or still loading.
  const role = !loading && auth ? user?.role : undefined
  const { data, isLoading, error } = useQuery({
    queryKey: ['sessions'],
    queryFn: api.getSessions,
  })
  const { data: info } = useQuery({ queryKey: ['info'], queryFn: api.getInfo, staleTime: Infinity })
  const sessions = data?.sessions
  const owned = new Set(data?.owned ?? [])   // missing with auth off
  const quota = data?.quota ?? null          // missing with auth off, null for admins
  // Admins always create; annotators only while the server lets anyone sign up.
  const canCreate = isAdmin || (role === 'annotator' && !!info?.open_signup)
  const showQuota = role === 'annotator' && canCreate && quota !== null
  const full = quota !== null && quota.used >= quota.max
  const tagged = role === 'admin' || role === 'annotator'   // tags need accounts: never auth off
  const cardInfo = (name: string): CardInfo => {
    const own = owned.has(name)
    const tag = tagged ? (own ? 'Own' : 'Shared') : undefined
    if (role === 'annotator' && own) return { label: ownName(name), tag }
    return { label: name, tag, owner: role === 'admin' ? data?.owners?.[name] : undefined }
  }
  const card = (name: string) => role === 'reviewer' ? (
    <ReviewerCard key={name} name={name} />
  ) : (
    <SessionCard
      key={name}
      name={name}
      info={cardInfo(name)}
      canConfigure={isAdmin || (role === 'annotator' && owned.has(name))}
      canReview={role === 'admin'}
    />
  )
  // An annotator with sessions of their own sees the ones shared with them apart.
  const mine = (sessions ?? []).filter(n => owned.has(n))
  const sharedWithMe = (sessions ?? []).filter(n => !owned.has(n))
  const split = role === 'annotator' && mine.length > 0 && sharedWithMe.length > 0

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 py-6 sm:py-10">
      {/* hero */}
      <div className="mb-10">
        <h1 className="text-3xl font-bold mb-1 w-fit bg-gradient-to-r from-cyan-500 via-blue-600 to-fuchsia-500 bg-clip-text text-transparent">
          HELIX
        </h1>
        <p className="text-sm font-medium text-gray-400 mb-2">
          Hybrid Entity Linking with Interactive eXpert-in-the-loop Annotation
        </p>
        <p className="text-gray-500">
          A configurable, human-in-the-loop tool for linking entity mentions to a knowledge base —
          combining hybrid dense + lexical retrieval, grounded LLM re-ranking, and knowledge-graph-aware review.
        </p>
      </div>

      {/* actions */}
      <div className="flex items-center justify-between mb-6 max-sm:flex-wrap max-sm:gap-2">
        <h2 className="text-lg font-semibold text-gray-800">Sessions</h2>
        {canCreate && (
          <div className="flex items-center gap-3 max-sm:flex-wrap">
            {showQuota && quota && (
              <span className="text-sm text-gray-500">{quota.used} of {quota.max} sessions used</span>
            )}
            <button className="btn-primary" onClick={() => navigate('/configure')}>
              <PlusCircle className="w-4 h-4" />
              New session
            </button>
          </div>
        )}
      </div>
      {showQuota && full && quota && (
        <p className="text-sm text-amber-700 mb-4 -mt-3 text-right">
          You have {quota.used} of {quota.max} sessions. Delete one to create another.
        </p>
      )}

      {/* list */}
      {isLoading && (
        <div className="flex items-center justify-center py-20 text-gray-400 gap-2">
          <Loader2 className="w-5 h-5 animate-spin" /> Loading…
        </div>
      )}
      {error && (
        <div className="card p-6 text-red-600 text-sm">
          Could not load sessions — is the API server running?{' '}
          <code className="text-xs">uvicorn api.main:app --reload --port 8000</code>
        </div>
      )}
      {sessions && sessions.length === 0 && (
        role === 'annotator' && canCreate ? (
          <div className="card p-12 flex flex-col items-center gap-4 text-center">
            <PenLine className="w-10 h-10 text-gray-300" />
            <h3 className="text-lg font-semibold text-gray-800">Start your first session</h3>
            <p className="text-gray-500">
              Upload a CSV of mentions, then point it at your own search server, graph and LLM.
            </p>
            <div className="flex items-center gap-4">
              <button className="btn-primary" onClick={() => navigate('/configure')}>
                <PlusCircle className="w-4 h-4" /> New session
              </button>
              <Link className="text-sm font-medium text-brand-700 hover:underline" to="/help/search-server">
                Setup guides
              </Link>
            </div>
          </div>
        ) : (
          <div className="card p-12 flex flex-col items-center gap-4 text-center">
            <PenLine className="w-10 h-10 text-gray-300" />
            <p className="text-gray-500">
              {isAdmin ? 'No sessions yet. Create one to get started.' : 'No sessions yet. An admin will add you to one.'}
            </p>
            {isAdmin && (
              <button className="btn-primary" onClick={() => navigate('/configure')}>
                <PlusCircle className="w-4 h-4" /> New session
              </button>
            )}
          </div>
        )
      )}
      {sessions && sessions.length > 0 && !split && <div className="grid gap-3">{sessions.map(card)}</div>}
      {sessions && split && (
        <div className="grid gap-3">
          {mine.map(card)}
          <h3 className="text-sm font-semibold text-gray-500 mt-4">Shared with you</h3>
          {sharedWithMe.map(card)}
        </div>
      )}
    </div>
  )
}

function SessionCard({ name, info, canConfigure, canReview }: {
  name: string
  info: CardInfo
  canConfigure: boolean
  canReview: boolean
}) {
  const navigate = useNavigate()
  const { data: progress } = useQuery({
    queryKey: ['progress', name],
    queryFn: () => api.getProgress(name),
    refetchOnMount: 'always',
    staleTime: 0,
  })

  const complete = !!progress && progress.total > 0 && progress.done >= progress.total

  return (
    <div className="card p-4 sm:p-5 flex items-center gap-4 max-sm:flex-col max-sm:items-stretch max-sm:gap-3 hover:shadow-md transition-shadow">
      <div className="flex-1 min-w-0">
        <CardTitle name={info.label} complete={complete} tag={info.tag} owner={info.owner} />
        {progress ? (
          <ProgressBar done={progress.done} total={progress.total} unit="annotated" />
        ) : (
          <p className="text-xs text-gray-400 mt-1 animate-pulse">Loading progress…</p>
        )}
      </div>
      <div className="flex items-center gap-2 flex-shrink-0 max-sm:flex-wrap">
        <ExportMenu name={name} />
        {canReview && (
          <Link className="btn-secondary" to={reviewPath(name)}>
            <ClipboardCheck className="w-4 h-4" /> Review
          </Link>
        )}
        {canConfigure && (
          <button
            className="btn-secondary"
            onClick={() => navigate(`/configure/${name}`)}
            title="Edit configuration"
          >
            <Settings className="w-4 h-4" />
          </button>
        )}
        <button
          className="btn-primary max-sm:flex-1 max-sm:justify-center"
          onClick={() => navigate(`/annotate/${name}`)}
        >
          Annotate <ArrowRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  )
}

/** A reviewer's card: how many rows are decided, and the way into the review. */
function ReviewerCard({ name }: { name: string }) {
  const { data: summary, isError } = useQuery({
    queryKey: ['review-summary', name],
    queryFn: () => api.getReviewSummary(name),
    refetchOnMount: 'always',
    staleTime: 0,
  })
  const complete = !!summary && summary.total > 0 && summary.decided === summary.total

  return (
    <div className="card p-5 flex flex-wrap items-center gap-4 hover:shadow-md transition-shadow">
      <div className="flex-1 min-w-[10rem]">
        <CardTitle name={name} complete={complete} />
        {summary ? (
          <ProgressBar done={summary.decided} total={summary.total} unit="decided" />
        ) : isError ? (
          <p className="text-xs text-red-600 mt-1">Could not load review progress.</p>
        ) : (
          <p className="text-xs text-gray-400 mt-1 animate-pulse">Loading progress…</p>
        )}
      </div>
      <Link className="btn-primary flex-shrink-0" to={reviewPath(name)}>
        <ClipboardCheck className="w-4 h-4" /> Review
      </Link>
    </div>
  )
}

function CardTitle({ name, complete, tag, owner }: {
  name: string
  complete: boolean
  tag?: 'Own' | 'Shared'
  owner?: string
}) {
  return (
    <div className="flex items-center gap-2 max-sm:flex-wrap">
      <p className="font-semibold text-gray-900 truncate max-sm:whitespace-normal max-sm:break-all">{name}</p>
      {tag && (
        <span className="text-[10px] font-semibold uppercase tracking-wide text-gray-600 bg-gray-50 border border-gray-200 rounded-full px-2 py-0.5">
          {tag}
        </span>
      )}
      {owner && <span className="text-xs text-gray-400 truncate">{owner}</span>}
      {complete && (
        <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-full px-2 py-0.5">
          <CheckCircle2 className="w-3 h-3" /> Complete
        </span>
      )}
    </div>
  )
}

function ProgressBar({ done, total, unit }: { done: number; total: number; unit: string }) {
  const pct = total > 0 ? Math.round((done / total) * 100) : 0
  return (
    <div className="mt-2">
      <div className="flex items-center justify-between text-xs text-gray-500 mb-1">
        <span>{done} / {total} {unit}</span>
        <span>{pct}%</span>
      </div>
      <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
        <div
          className="h-full bg-brand-500 rounded-full transition-all"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}

function ExportMenu({ name }: { name: string }) {
  const [open, setOpen] = useState(false)
  const { data: stages } = useQuery({
    queryKey: ['snapshots', name],
    queryFn: () => api.listSnapshots(name),
    staleTime: 0,
  })
  const has = (s: string) => (stages ?? []).includes(s)
  const pick = (stage?: string) => { api.exportCSV(name, stage); setOpen(false) }

  const item = 'w-full text-left px-3 py-1.5 text-sm hover:bg-gray-50 flex items-center gap-2'
  return (
    <div className="relative">
      <button className="btn-secondary" onClick={() => setOpen(o => !o)} title="Export annotations">
        <Download className="w-4 h-4" /> <ChevronDown className="w-3 h-3" />
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
          <div className="absolute right-0 max-sm:right-auto max-sm:left-0 mt-1 z-20 w-56 bg-white border border-gray-200 rounded-lg shadow-lg py-1">
            <button className={item} onClick={() => pick()}>
              <Download className="w-3.5 h-3.5 text-gray-400" /> Annotations (final)
            </button>
            {has('retrieval') && (
              <button className={item} onClick={() => pick('retrieval')}>
                <Download className="w-3.5 h-3.5 text-gray-400" /> Retrieval — step 1
              </button>
            )}
            {has('graph') && (
              <button className={item} onClick={() => pick('graph')}>
                <Download className="w-3.5 h-3.5 text-violet-400" /> Graph match — step 2
              </button>
            )}
            {!has('retrieval') && !has('graph') && (
              <p className="px-3 py-1 text-[11px] text-gray-400">
                Run Auto-annotate to create per-step versions.
              </p>
            )}
          </div>
        </>
      )}
    </div>
  )
}
