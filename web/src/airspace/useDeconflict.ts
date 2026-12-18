import { useCallback, useEffect, useRef, useState } from 'react'
import type { Mission } from '../domain/mission'
import { requestDeconflict } from './api'
import type { DeconflictReport } from './report'

export interface DeconflictState {
  readonly status: 'idle' | 'running' | 'done' | 'error'
  /** The mission this state belongs to. Results for any other mission are stale. */
  readonly mission: Mission | null
  readonly report: DeconflictReport | null
  readonly error: string | null
}

export interface Deconflict extends DeconflictState {
  /** `mission` is what the results belong to; `flyable` is what the server checks. */
  readonly run: (mission: Mission, flyable: Mission, groundElevationM: number) => void
}

export const IDLE_DECONFLICT: DeconflictState = { status: 'idle', mission: null, report: null, error: null }

/** One conflict check at a time; a new check cancels the one in flight. */
export function useDeconflict(): Deconflict {
  const [state, setState] = useState<DeconflictState>(IDLE_DECONFLICT)
  const inFlight = useRef<AbortController | null>(null)

  const run = useCallback((mission: Mission, flyable: Mission, groundElevationM: number) => {
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    setState({ status: 'running', mission, report: null, error: null })
    requestDeconflict({ mission: flyable, groundElevationM, includeTraffic: true }, controller.signal)
      .then((report) => setState({ status: 'done', mission, report, error: null }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return
        const message = error instanceof Error ? error.message : String(error)
        setState({ status: 'error', mission, report: null, error: message })
      })
  }, [])

  useEffect(() => () => inFlight.current?.abort(), [])

  return { ...state, run }
}

/** The state if it belongs to `mission`, otherwise idle: applying a fix clears old conflicts. */
export function deconflictFor(state: DeconflictState, mission: Mission): DeconflictState {
  return state.mission === mission ? state : IDLE_DECONFLICT
}
