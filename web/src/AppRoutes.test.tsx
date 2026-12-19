import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const auth = vi.hoisted(() => ({ value: {} as Record<string, unknown> }))
vi.mock('@/hooks/useAuth', () => ({
  useAuth: () => auth.value,
  AuthProvider: ({ children }: { children: unknown }) => children,
  RequireAuth: () => null,
  AuthSpinner: () => <div>loading</div>,
  RequireRole: ({ children }: { children: unknown }) => children,
}))
vi.mock('@/pages/Annotate', () => ({ Annotate: () => <div>old annotate</div> }))
vi.mock('@/pages/AnnotateV2', () => ({ AnnotateV2: () => <div>new annotate</div> }))
vi.mock('@/api/client', () => ({ getSession: vi.fn(), getSessions: vi.fn() }))

import * as api from '@/api/client'
import { AnnotateRoute } from '@/App'
import { ViewProvider } from '@/lib/view'
import { ViewSwitchLink } from '@/components/v2/ViewSwitchLink'

const eligible = { kbs: [{}], doc_id_col: 'doc' }

function wrap(ui: JSX.Element, opts: { basename?: string; path: string }) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter basename={opts.basename} initialEntries={[opts.path]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  )
}

import { Routes, Route } from 'react-router-dom'
const routes = (
  <Routes><Route path="/annotate/:sessionName" element={<AnnotateRoute />} /></Routes>
)

beforeEach(() => {
  vi.resetAllMocks()
  auth.value = { auth: false, user: null, loading: false, isAdmin: true }
})

describe('AnnotateRoute', () => {
  it('renders the old page in v1', async () => {
    vi.mocked(api.getSession).mockResolvedValue(eligible as never)
    wrap(<ViewProvider view="v1">{routes}</ViewProvider>, { basename: '/v1', path: '/v1/annotate/s' })
    expect(await screen.findByText('old annotate')).toBeInTheDocument()
  })
  it('renders the new page in v2 for an eligible session', async () => {
    vi.mocked(api.getSession).mockResolvedValue(eligible as never)
    wrap(<ViewProvider view="v2">{routes}</ViewProvider>, { path: '/annotate/s' })
    expect(await screen.findByText('new annotate')).toBeInTheDocument()
  })
  it('renders the old page in v2 for an ineligible session', async () => {
    vi.mocked(api.getSession).mockResolvedValue({ ...eligible, review_mode: true } as never)
    wrap(<ViewProvider view="v2">{routes}</ViewProvider>, { path: '/annotate/s' })
    expect(await screen.findByText('old annotate')).toBeInTheDocument()
  })
})

describe('ViewSwitchLink', () => {
  it('is hidden for an annotator who does not own the session', async () => {
    auth.value = { auth: true, user: { role: 'annotator' }, loading: false, isAdmin: false }
    vi.mocked(api.getSessions).mockResolvedValue({ sessions: ['s'], owned: [] })
    wrap(<ViewProvider view="v2"><ViewSwitchLink sessionName="s" /></ViewProvider>, { path: '/annotate/s' })
    await waitFor(() => expect(api.getSessions).toHaveBeenCalled())
    expect(screen.queryByText('Old view')).toBeNull()
  })
  it('shows for an admin and switches the address', async () => {
    auth.value = { auth: true, user: { role: 'admin' }, loading: false, isAdmin: true }
    vi.mocked(api.getSessions).mockResolvedValue({ sessions: ['s'], owned: [] })
    const assign = vi.fn()
    vi.stubGlobal('location', { ...window.location, pathname: '/annotate/s', search: '?row=3', assign })
    wrap(<ViewProvider view="v2"><ViewSwitchLink sessionName="s" /></ViewProvider>, { path: '/annotate/s' })
    fireEvent.click(await screen.findByText('Old view'))
    expect(assign).toHaveBeenCalledWith('/v1/annotate/s?row=3')
    vi.unstubAllGlobals()
  })
  it('shows "New view" in v1 for an owner', async () => {
    auth.value = { auth: true, user: { role: 'annotator' }, loading: false, isAdmin: false }
    vi.mocked(api.getSessions).mockResolvedValue({ sessions: ['s'], owned: ['s'] })
    wrap(<ViewProvider view="v1"><ViewSwitchLink sessionName="s" /></ViewProvider>, { basename: '/v1', path: '/v1/annotate/s' })
    expect(await screen.findByText('New view')).toBeInTheDocument()
  })
})
