import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import { DocumentContext } from './DocumentContext'

const TEXT = 'The metformin dose and metformin again, then metformin.'

describe('DocumentContext', () => {
  it('highlights the current span', () => {
    const { container } = render(<DocumentContext text={TEXT} current="4-13" outlined={[]} />)
    const mark = container.querySelector('mark[data-current]')
    expect(mark?.textContent).toBe(TEXT.slice(4, 13))
    expect(container.textContent).toContain(TEXT)
  })

  it('outlines other spans', () => {
    const { container } = render(<DocumentContext text={TEXT} current="4-13" outlined={['23-32', '44-53']} />)
    expect(container.querySelectorAll('mark[data-same]').length).toBe(2)
    expect(container.querySelectorAll('mark[data-current]').length).toBe(1)
  })

  it('skips overlapping outlines', () => {
    const { container } = render(<DocumentContext text={TEXT} current="4-13" outlined={['8-15', '23-32', '25-30']} />)
    expect(container.querySelectorAll('mark[data-same]').length).toBe(1)
  })

  it('ignores spans outside the text', () => {
    const { container } = render(<DocumentContext text="short" current="10-20" outlined={['30-40']} />)
    expect(container.querySelector('mark')).toBeNull()
    expect(container.textContent).toContain('short')
  })

  it('falls back to the label when the span is missing', () => {
    const { container } = render(<DocumentContext text={TEXT} current={null} outlined={[]} label="METFORMIN" />)
    expect(container.querySelector('mark[data-current]')?.textContent).toBe('metformin')
  })

  it('falls back to the label when the span is invalid', () => {
    const { container } = render(<DocumentContext text={TEXT} current="900-950" outlined={[]} label="dose" />)
    expect(container.querySelector('mark[data-current]')?.textContent).toBe('dose')
  })

  it('shows no-context message', () => {
    render(<DocumentContext text={null} current="4-13" outlined={[]} />)
    expect(screen.getByText('No document context for this mention.')).toBeTruthy()
  })
})
