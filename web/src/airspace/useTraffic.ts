import { useEffect, useState } from 'react'
import { fetchTraffic } from './api'
import type { BoundingBox, TrafficSnapshot } from './traffic'

/** OpenSky refreshes every 10 s; polling a little slower spares the anonymous daily credits. */
export const TRAFFIC_POLL_MS = 15_000

export interface TrafficState {
  readonly snapshot: TrafficSnapshot | null
  readonly error: string | null
}

const NONE: TrafficState = { snapshot: null, error: null }

export interface KeyedState extends TrafficState {
  /** The box these results belong to, as a string, so a new box hides the old aircraft. */
  readonly key: string | null
}

/** Polls GET /api/traffic for `box` while `enabled`; off (or no box) means no aircraft. */
export function useTraffic(enabled: boolean, box: BoundingBox | null): TrafficState {
  const [state, setState] = useState<KeyedState>({ ...NONE, key: null })
  // A string key: the box object changes on every mission edit, the area usually doesn't.
  const key = enabled && box ? JSON.stringify(box) : null

  useEffect(() => {
    if (key === null) return
    const area = JSON.parse(key) as BoundingBox
    let controller: AbortController | null = null
    const poll = () => {
      controller?.abort()
      const current = new AbortController()
      controller = current
      fetchTraffic(area, current.signal)
        .then((snapshot) => setState({ snapshot, error: null, key }))
        .catch((error: unknown) => {
          if (current.signal.aborted) return
          const message = error instanceof Error ? error.message : String(error)
          // Keep the last aircraft on screen; the badge time shows how old they are.
          setState((previous) => ({ snapshot: previous.key === key ? previous.snapshot : null, error: message, key }))
        })
    }
    poll()
    const timer = setInterval(poll, TRAFFIC_POLL_MS)
    return () => {
      clearInterval(timer)
      controller?.abort()
    }
  }, [key])

  return trafficFor(state, key)
}

/** The results if they belong to `key`, otherwise nothing. */
export function trafficFor(state: KeyedState, key: string | null): TrafficState {
  return key !== null && state.key === key ? { snapshot: state.snapshot, error: state.error } : NONE
}
