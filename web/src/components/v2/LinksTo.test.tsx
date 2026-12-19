import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { LinksTo } from './LinksTo'

describe('LinksTo', () => {
  it('lists names', () => {
    render(<LinksTo candidateId="X" links={['A', 'B']} />)
    expect(screen.getByText('links to A, B')).toBeTruthy()
  })
  it('says nothing picked', () => {
    render(<LinksTo candidateId="X" links={[]} />)
    expect(screen.getByText('links to nothing picked so far')).toBeTruthy()
  })
})
