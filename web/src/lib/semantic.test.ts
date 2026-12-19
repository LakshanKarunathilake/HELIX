import { describe, expect, it } from 'vitest'
import { parseSemanticTypes } from '@/lib/semantic'

describe('parseSemanticTypes', () => {
  it('keeps commas inside a type name and splits only before a type id', () => {
    expect(
      parseSemanticTypes('T116:Amino Acid, Peptide, or Protein||T047:Disease or Syndrome, T191:Neoplastic Process'),
    ).toEqual([
      'T116:Amino Acid, Peptide, or Protein',
      'T047:Disease or Syndrome',
      'T191:Neoplastic Process',
    ])
  })
})
