import { describe, it, expect } from 'vitest'
import { render } from '@testing-library/react'
import { SameWordLine } from './SameWordNotes'

const TAIL = ' in this document (outlined). They get the pick you make here and are skipped. '
  + 'One can be split off in the document check.'

describe('SameWordLine', () => {
  it('uses the singular for one more mention', () => {
    const { container } = render(<SameWordLine count={1} />)
    expect(container.textContent).toBe(`Same word, 1 more time${TAIL}`)
  })
  it('uses the plural for two or more', () => {
    const { container } = render(<SameWordLine count={2} />)
    expect(container.textContent).toBe(`Same word, 2 more times${TAIL}`)
  })
})
