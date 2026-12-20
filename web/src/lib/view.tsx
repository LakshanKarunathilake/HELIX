import { createContext, useContext, type ReactNode } from 'react'

export type View = 'v1' | 'v2'

/** 'v1' iff the address is /v1 or starts with /v1/ (the old screens). */
export function viewFromPath(pathname: string): View {
  return pathname === '/v1' || pathname.startsWith('/v1/') ? 'v1' : 'v2'
}

/** The same page in the other view: adds or removes the /v1 prefix, keeps the rest and the query. */
export function switchViewHref(pathname: string, search: string, to: View): string {
  const bare = viewFromPath(pathname) === 'v1' ? pathname.slice('/v1'.length) || '/' : pathname
  const path = to === 'v1' ? `/v1${bare === '/' ? '' : bare}` : bare
  return `${path}${search}`
}

const ViewContext = createContext<View>('v2')

export function ViewProvider({ view, children }: { view: View; children: ReactNode }) {
  return <ViewContext.Provider value={view}>{children}</ViewContext.Provider>
}

export function useView(): View {
  return useContext(ViewContext)
}
