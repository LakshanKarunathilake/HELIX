import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { FeedbackPrompt } from './FeedbackPrompt'

const hints = Array.from({ length: 9 }, (_, i) => ({ code: `h${i + 1}`, label: `Hint ${i + 1}` }))
const AI = { code: 'ai_suggestion', label: 'The AI suggestion and its explanation' }
const options = (ai: boolean) => ({
  hints: ai ? [...hints, AI] : hints,
  confidence: [{ code: 'sure', label: 'Sure' }],
})

describe('FeedbackPrompt', () => {
  it('marks the tenth reason "AI" (it shows in C3 too), on key 0', () => {
    render(<FeedbackPrompt term="metformin" options={options(true)} onSubmit={vi.fn()} />)
    const button = screen.getByText(AI.label).closest('button')!
    expect(button.querySelector('kbd')).toHaveTextContent('0')
    expect(button).toHaveTextContent(/AI$/)
    expect(screen.queryByText('C4 only')).toBeNull()
    fireEvent.keyDown(window, { key: '0' })
    expect(screen.getByText(/How sure are you about/)).toBeInTheDocument()
  })
  it('has no AI badge with nine reasons', () => {
    render(<FeedbackPrompt term="metformin" options={options(false)} onSubmit={vi.fn()} />)
    expect(screen.queryByText('AI')).toBeNull()
  })
})
