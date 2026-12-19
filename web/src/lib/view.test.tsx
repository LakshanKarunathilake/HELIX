import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Link } from 'react-router-dom'
import { viewFromPath, switchViewHref, ViewProvider, useView } from '@/lib/view'

describe('viewFromPath', () => {
  it.each([
    ['/v1', 'v1'],
    ['/v1/', 'v1'],
    ['/v1/annotate/x', 'v1'],
    ['/v1x', 'v2'],
    ['/', 'v2'],
    ['/annotate/v1', 'v2'],
  ])('%s -> %s', (p, v) => {
    expect(viewFromPath(p)).toBe(v)
  })
})

describe('switchViewHref', () => {
  it('adds the prefix and keeps the query', () => {
    expect(switchViewHref('/annotate/s', '?row=3', 'v1')).toBe('/v1/annotate/s?row=3')
  })
  it('removes the prefix', () => {
    expect(switchViewHref('/v1/annotate/s', '', 'v2')).toBe('/annotate/s')
    expect(switchViewHref('/v1', '', 'v2')).toBe('/')
  })
})

describe('ViewProvider', () => {
  it('provides the view', () => {
    function Show() { return <span>{useView()}</span> }
    render(<ViewProvider view="v1"><Show /></ViewProvider>)
    expect(screen.getByText('v1')).toBeInTheDocument()
  })
  it('links under basename /v1 keep the prefix', () => {
    render(
      <MemoryRouter basename="/v1" initialEntries={['/v1/']}>
        <Link to="/configure">c</Link>
      </MemoryRouter>,
    )
    expect(screen.getByText('c')).toHaveAttribute('href', '/v1/configure')
  })
})
