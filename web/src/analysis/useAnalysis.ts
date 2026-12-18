import { useCallback, useEffect, useRef, useState } from 'react'
import type { Mission } from '../domain/mission'
import { requestAnalysis } from './api'
import type { BatchReport, Preset } from './report'

export const DEFAULT_RUNS = 100
export const DEFAULT_SEED = 1

export interface AnalysisState {
  readonly status: 'idle' | 'running' | 'done' | 'error'
  /** The mission this state belongs to. Results for any other mission are stale. */
  readonly mission: Mission | null
  readonly report: BatchReport | null
  readonly error: string | null
}

export interface Analysis extends AnalysisState {
  /** `mission` is what the results belong to; `flyable` is what the server rehearses. */
  readonly run: (mission: Mission, flyable: Mission, preset: Preset) => void
}

const IDLE: AnalysisState = { status: 'idle', mission: null, report: null, error: null }

/** One Monte Carlo request at a time; a new run cancels the one in flight. */
export function useAnalysis(): Analysis {
  const [state, setState] = useState<AnalysisState>(IDLE)
  const inFlight = useRef<AbortController | null>(null)

  const run = useCallback((mission: Mission, flyable: Mission, preset: Preset) => {
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    setState({ status: 'running', mission, report: null, error: null })
    requestAnalysis({ mission: flyable, preset, runs: DEFAULT_RUNS, seed: DEFAULT_SEED }, controller.signal)
      .then((report) => setState({ status: 'done', mission, report, error: null }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return // replaced by a newer run, or unmounted
        const message = error instanceof Error ? error.message : String(error)
        setState({ status: 'error', mission, report: null, error: message })
      })
  }, [])

  useEffect(() => () => inFlight.current?.abort(), [])

  return { ...state, run }
}

/** The state if it belongs to `mission`, otherwise idle: editing or loading clears old results. */
export function analysisFor(state: AnalysisState, mission: Mission): AnalysisState {
  return state.mission === mission ? state : IDLE
}
