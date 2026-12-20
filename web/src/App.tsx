import { BrowserRouter, Routes, Route, Navigate, useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { NavBar } from '@/components/NavBar'
import { SourceNotice } from '@/components/SourceNotice'
import { Home } from '@/pages/Home'
import { Configure } from '@/pages/Configure'
import { Annotate } from '@/pages/Annotate'
import { AnnotateV2 } from '@/pages/AnnotateV2'
import * as api from '@/api/client'
import { usesFlowV2 } from '@/lib/flowV2'
import { ViewProvider, useView, viewFromPath } from '@/lib/view'
import { Login } from '@/pages/Login'
import { Users } from '@/pages/Users'
import { Review } from '@/pages/Review'
import { Help } from '@/pages/Help'
import { AuthProvider, AuthSpinner, RequireAuth, RequireRole } from '@/hooks/useAuth'

const adminOnly = (page: JSX.Element) => (
  <RequireRole roles={['admin']} fallback={<Navigate to="/" replace />}>{page}</RequireRole>
)

/** Configure: admins, and annotators (who may only reach their own sessions; the server decides). */
const creatorOrOwner = (page: JSX.Element) => (
  <RequireRole roles={['admin', 'annotator']} fallback={<Navigate to="/" replace />}>{page}</RequireRole>
)

/** The annotation page, except for a signed-in reviewer, who cannot annotate and is
 *  sent to the session's review instead. With auth off it is always the page. */
export function AnnotateRoute() {
  const { sessionName = '' } = useParams<{ sessionName: string }>()
  const view = useView()
  // Same key as the pages use, so the config is fetched once. If it cannot be loaded
  // (404, 403, ...), the old page shows its own "Session not found" instead of a spinner;
  // a failed background refetch keeps the config already loaded (and its page).
  // The old page refetches this query on mount, and in react-query v5 that puts a query with
  // no data back to pending (error null), which would show the spinner, unmount the old page,
  // and loop. errorUpdateCount survives the refetch, so it latches the fallback.
  const { data: cfg, errorUpdateCount } = useQuery({ queryKey: ['session', sessionName], queryFn: () => api.getSession(sessionName) })
  const page =
    view === 'v1' || (!cfg && errorUpdateCount > 0) ? <Annotate />
      : !cfg ? <AuthSpinner /> : usesFlowV2(cfg) ? <AnnotateV2 /> : <Annotate />
  return (
    <RequireRole
      roles={['admin', 'annotator']}
      fallback={<Navigate to={`/review/${encodeURIComponent(sessionName)}`} replace />}
    >
      {page}
    </RequireRole>
  )
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route element={<RequireAuth />}>
        <Route path="/" element={<Home />} />
        <Route path="/configure" element={creatorOrOwner(<Configure />)} />
        <Route path="/configure/:sessionName" element={creatorOrOwner(<Configure />)} />
        <Route path="/help/:guide" element={<Help />} />
        <Route path="/admin/users" element={adminOnly(<Users />)} />
        <Route path="/annotate/:sessionName" element={<AnnotateRoute />} />
        <Route
          path="/review/:sessionName"
          element={
            <RequireRole roles={['admin', 'reviewer']} fallback={<Navigate to="/" replace />}>
              <Review />
            </RequireRole>
          }
        />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}

export default function App() {
  const view = viewFromPath(window.location.pathname)
  return (
    <ViewProvider view={view}>
    <BrowserRouter basename={view === 'v1' ? '/v1' : undefined}>
      <AuthProvider>
        <div className="min-h-screen flex flex-col bg-gray-50">
          <NavBar />
          <main className="flex-1">
            <AppRoutes />
          </main>
          <SourceNotice />
        </div>
      </AuthProvider>
    </BrowserRouter>
    </ViewProvider>
  )
}
