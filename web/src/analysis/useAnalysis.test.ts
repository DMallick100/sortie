import { describe, expect, it } from 'vitest'
import type { Mission } from '../domain/mission'
import { analysisFor, type AnalysisState } from './useAnalysis'

const mission: Mission = { name: 'm', routes: [], keepOutZones: [] }

describe('analysisFor', () => {
  const state: AnalysisState = { status: 'error', mission, report: null, error: 'boom' }

  it('keeps results for the mission they were run on', () => {
    expect(analysisFor(state, mission)).toBe(state)
  })

  it('hides results once the mission is edited or replaced', () => {
    const edited: Mission = { ...mission, name: 'edited' }
    expect(analysisFor(state, edited)).toEqual({ status: 'idle', mission: null, report: null, error: null })
  })
})
