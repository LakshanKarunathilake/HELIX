import { describe, it, expect, beforeAll } from 'vitest'
import { render, screen } from '@testing-library/react'
import { GraphPanel } from './GraphPanel'
import type { GraphData } from '@/types'

const data: GraphData = {
  enabled: true,
  nodes: [
    { id: 'A', name: 'Alpha', is_candidate: true, degree: 1 },
    { id: 'B', name: 'Beta', is_candidate: true, degree: 1 },
    { id: 'C', name: 'Gamma', is_candidate: true, degree: 0, isolated: true },
  ],
  edges: [{ source: 'A', target: 'B', rel: 'RO' }],
}

beforeAll(() => {
  // jsdom has no ResizeObserver; GraphPanel only needs observe/disconnect.
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver
})

describe('GraphPanel rings', () => {
  it('rings AI-note nodes violet and checked nodes green', () => {
    const { container } = render(
      <GraphPanel data={data} aiIds={new Set(['A'])} checkedIds={new Set(['B', 'A'])} />,
    )
    const ai = container.querySelectorAll('circle[data-ring="ai"]')
    expect(ai).toHaveLength(1)
    expect(ai[0].getAttribute('stroke')).toBe('#7c3aed')
    expect(ai[0].getAttribute('fill')).toBe('none')
    const checked = container.querySelectorAll('circle[data-ring="checked"]')
    expect(checked).toHaveLength(2)
    for (const c of checked) expect(c.getAttribute('stroke')).toBe('#10b981')
    // a node with both rings draws them apart
    const rA = Number(ai[0].getAttribute('r'))
    const rings = [...checked].map(c => Number(c.getAttribute('r')))
    expect(Math.max(...rings)).toBeGreaterThan(rA)
    expect(screen.getByText('AI note')).toBeInTheDocument()
    expect(screen.getByText('checked')).toBeInTheDocument()
  })

  it('draws exactly as before without the two props', () => {
    const { container } = render(<GraphPanel data={data} isolatedIds={new Set(['C'])} />)
    expect(container.querySelectorAll('svg > g > circle')).toHaveLength(3)   // one per node
    expect(container.querySelector('[data-ring]')).toBeNull()
    expect(screen.queryByText('AI note')).toBeNull()
    expect(screen.queryByText('checked')).toBeNull()
    // taken from GraphPanel before the props existed
    expect(container.innerHTML).toMatchSnapshot()
  })

  it('draws nothing extra for empty sets', () => {
    const plain = render(<GraphPanel data={data} />).container.innerHTML
    const empty = render(<GraphPanel data={data} aiIds={new Set()} checkedIds={new Set()} />).container.innerHTML
    expect(empty).toBe(plain)
  })
})
