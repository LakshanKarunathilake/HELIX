import { useQuery } from '@tanstack/react-query'
import * as api from '@/api/client'
import { useAuth } from '@/hooks/useAuth'
import { switchViewHref, useView } from '@/lib/view'

/** Old view / New view. Shown with sign-in off, to admins, and to the session's owner. */
export function ViewSwitchLink({ sessionName }: { sessionName: string }) {
  const { auth, isAdmin } = useAuth()
  const view = useView()
  const open = !auth || isAdmin
  const { data } = useQuery({ queryKey: ['sessions'], queryFn: api.getSessions, enabled: !open })
  const owner = !!data?.owned?.includes(sessionName)
  if (!open && !owner) return null
  const to = view === 'v1' ? 'v2' : 'v1'
  return (
    <button
      type="button"
      className="px-2 py-1.5 rounded-lg text-xs sm:text-sm font-medium text-gray-600 hover:bg-gray-100 hover:text-gray-900 transition-colors whitespace-nowrap"
      onClick={() =>
        window.location.assign(
          switchViewHref(window.location.pathname, window.location.search, to),
        )
      }
    >
      {view === 'v1' ? 'New view' : 'Old view'}
    </button>
  )
}
