import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { AiNote } from './AiNote'
import type { AiInfo, Suggestion } from '@/types'

const sug: Suggestion = {
  id: 'A', name: 'A', type: '', confidence: 0.5, source: 'ranker',
  near_tie: true, unsure: false, ai: null,
}
const mk = (status: AiInfo['status'], pick = 'B', final_pick = 'B'): AiInfo => ({
  status, pick, rationale: 'Because of context.', final_pick,
})
const name = (id: string) => (id === 'B' ? 'Bee' : id)
const base = { suggestion: sug, selectedId: 'A', candidateName: name, onUse: () => {}, late: false }

describe('AiNote', () => {
  it('renders nothing without ai', () => {
    const { container } = render(<AiNote {...base} ai={null} />)
    expect(container.innerHTML).toBe('')
  })
  it('renders nothing for status none', () => {
    const { container } = render(<AiNote {...base} ai={mk('none')} />)
    expect(container.innerHTML).toBe('')
  })
  it('shows pending', () => {
    render(<AiNote {...base} ai={mk('pending')} />)
    expect(screen.getByText('AI is checking…')).toBeTruthy()
  })
  it('shows unavailable', () => {
    render(<AiNote {...base} ai={mk('unavailable')} />)
    expect(screen.getByText("The AI could not be reached; the ranker's suggestion stands.")).toBeTruthy()
  })
  it('shows pick name and rationale', () => {
    render(<AiNote {...base} ai={mk('ready')} />)
    expect(screen.getByText(/Bee/)).toBeTruthy()
    expect(screen.getByText(/Because of context/)).toBeTruthy()
    expect(screen.queryByText('Use this')).toBeNull()
  })
  it('shows NIL as no match', () => {
    render(<AiNote {...base} ai={mk('ready', 'NIL', 'NIL')} />)
    expect(screen.getByText(/no match \(NIL\)/)).toBeTruthy()
  })
  it('offers Use this only when late and different', () => {
    const onUse = vi.fn()
    const { rerender } = render(<AiNote {...base} ai={mk('ready')} late={false} onUse={onUse} />)
    expect(screen.queryByText('Use this')).toBeNull()
    rerender(<AiNote {...base} ai={mk('ready', 'B', 'A')} late onUse={onUse} selectedId="A" />)
    expect(screen.queryByText('Use this')).toBeNull()
    rerender(<AiNote {...base} ai={mk('ready')} late onUse={onUse} />)
    fireEvent.click(screen.getByText('Use this'))
    expect(onUse).toHaveBeenCalledWith('B')
  })
  it('says the pick was pre-selected when told so', () => {
    const { rerender } = render(<AiNote {...base} ai={mk('ready')} selectedId="B" preselected />)
    expect(screen.getByText('Pre-selected.')).toBeTruthy()
    rerender(<AiNote {...base} ai={mk('ready', 'NIL', 'A')} preselected />)
    expect(screen.getByText("The ranker's pick is pre-selected.")).toBeTruthy()
    rerender(<AiNote {...base} ai={mk('ready')} selectedId="B" />)
    expect(screen.queryByText('Pre-selected.')).toBeNull()
  })
})
