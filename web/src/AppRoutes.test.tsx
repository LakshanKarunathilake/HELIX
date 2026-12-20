import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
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
// Like the real old page for this purpose: it subscribes to the same ['session', name]
// query (which refetches on mount) and shows its own "Session not found" on an error.
vi.mock('@/pages/Annotate', async () => {
  const { useQuery } = await import('@tanstack/react-query')
  const { useParams } = await import('react-router-dom')
  const client = await import('@/api/client')
  return {
    Annotate: () => {
      const { sessionName = '' } = useParams<{ sessionName: string }>()
      const { isError } = useQuery({ queryKey: ['session', sessionName], queryFn: () => client.getSession(sessionName) })
      return <div>{isError ? 'Session not found' : 'old annotate'}</div>
    },
  }
})
vi.mock('@/pages/AnnotateV2', () => ({ AnnotateV2: () => <div>new annotate</div> }))
vi.mock('@/api/client', () => ({ getSession: vi.fn(), getSessions: vi.fn() }))

import * as api from '@/api/client'
import { AnnotateRoute } from '@/App'
import { ViewProvider } from '@/lib/view'
import { ViewSwitchLink } from '@/components/v2/ViewSwitchLink'
import { NavBar } from '@/components/NavBar'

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
  it('shows the old page\'s "Session not found" and stops fetching when the config fails to load', async () => {
    vi.mocked(api.getSession).mockRejectedValue(new Error('Not found'))
    wrap(<ViewProvider view="v2">{routes}</ViewProvider>, { path: '/annotate/nope' })
    expect(await screen.findByText('Session not found')).toBeInTheDocument()
    await new Promise(r => setTimeout(r, 300))   // a loop would keep refetching and flip to the spinner
    expect(screen.getByText('Session not found')).toBeInTheDocument()
    expect(screen.queryByText('loading')).toBeNull()
    expect(vi.mocked(api.getSession).mock.calls.length).toBeLessThanOrEqual(4)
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

describe('NavBar on a phone (375 px), sign-in off', () => {
  it('shows the view switch as an icon below sm, its label from sm up, and tighter links', async () => {
    wrap(<ViewProvider view="v2"><NavBar /></ViewProvider>, { path: '/annotate/s' })
    const button = await screen.findByRole('button', { name: 'Old view' })
    expect(button).toHaveAttribute('title', 'Old view')
    expect(button.querySelector('svg')).not.toBeNull()
    const label = within(button).getByText('Old view')
    expect(label).toHaveClass('hidden', 'sm:inline')
    for (const name of ['Sessions', 'Configure']) {
      const link = screen.getByRole('link', { name })
      expect(link).toHaveClass('px-2', 'sm:px-3')
      expect(within(link).getByText(name)).not.toHaveClass('hidden')   // labels stay from 360 px
    }
  })
})
