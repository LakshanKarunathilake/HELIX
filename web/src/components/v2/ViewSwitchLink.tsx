import { useQuery } from '@tanstack/react-query'
import { ArrowLeftRight } from 'lucide-react'
import * as api from '@/api/client'
import { useAuth } from '@/hooks/useAuth'
import { switchViewHref, useView } from '@/lib/view'

/** Old view / New view. Shown with sign-in off, to admins, and to the session's owner.
 *  Below `sm` it is an icon (named by its aria-label), so the bar fits a 375 px phone. */
export function ViewSwitchLink({ sessionName }: { sessionName: string }) {
  const { auth, isAdmin } = useAuth()
  const view = useView()
  const open = !auth || isAdmin
  const { data } = useQuery({ queryKey: ['sessions'], queryFn: api.getSessions, enabled: !open })
  const owner = !!data?.owned?.includes(sessionName)
  if (!open && !owner) return null
  const to = view === 'v1' ? 'v2' : 'v1'
  const label = view === 'v1' ? 'New view' : 'Old view'
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className="flex items-center gap-1.5 px-2 py-2 sm:py-1.5 rounded-lg text-sm font-medium text-gray-600 hover:bg-gray-100 hover:text-gray-900 transition-colors whitespace-nowrap"
      onClick={() =>
        window.location.assign(
          switchViewHref(window.location.pathname, window.location.search, to),
        )
      }
    >
      <ArrowLeftRight className="w-4 h-4" />
      <span className="hidden sm:inline">{label}</span>
    </button>
  )
}
