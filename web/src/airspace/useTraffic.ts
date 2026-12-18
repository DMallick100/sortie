import { useEffect, useState } from 'react'
import { fetchTraffic } from './api'
import type { BoundingBox, TrafficSnapshot } from './traffic'
import { boxArea, creditCost, pollIntervalMs, sameBox } from './viewport'

export interface TrafficState {
  readonly snapshot: TrafficSnapshot | null
  readonly error: string | null
}

const NONE: TrafficState = { snapshot: null, error: null }

export interface KeyedState extends TrafficState {
  /** The box these results belong to, as a string. */
  readonly key: string | null
}

const EMPTY: KeyedState = { ...NONE, key: null }

/**
 * Polls GET /api/traffic for `box` while `enabled`. A new box (the camera moved) fetches right
 * away and cancels the old request; pricier boxes poll less often (see pollIntervalMs). Off, or
 * no box (zoomed out too far), means no aircraft.
 */
export function useTraffic(enabled: boolean, box: BoundingBox | null): TrafficState {
  const [state, setState] = useState<KeyedState>(EMPTY)
  // A string key: the box object changes on every camera move, the grid box usually doesn't.
  const key = enabled && box ? JSON.stringify(box) : null
  // Turning traffic off or zooming out too far forgets the aircraft, so they can't reappear later
  // somewhere stale. (Adjusting state during render: React re-renders before painting.)
  if (key === null && state !== EMPTY) setState(EMPTY)

  useEffect(() => {
    if (key === null) return
    const area = JSON.parse(key) as BoundingBox
    let controller: AbortController | null = null
    const poll = () => {
      controller?.abort()
      const current = new AbortController()
      controller = current
      fetchTraffic(area, current.signal)
        .then((snapshot) => {
          if (isCurrentAnswer(snapshot, area, current.signal)) setState({ snapshot, error: null, key })
        })
        .catch((error: unknown) => {
          if (current.signal.aborted) return
          const message = error instanceof Error ? error.message : String(error)
          // Keep the last aircraft on screen; the badge time shows how old they are.
          setState((previous) => ({ snapshot: previous.snapshot, error: message, key }))
        })
    }
    poll()
    const timer = setInterval(poll, pollIntervalMs(creditCost(boxArea(area))))
    return () => {
      clearInterval(timer)
      controller?.abort()
    }
  }, [key])

  return trafficFor(state, key)
}

/** An answer counts only if it wasn't cancelled and is for the box we asked about. */
export function isCurrentAnswer(snapshot: TrafficSnapshot, requested: BoundingBox, signal: AbortSignal): boolean {
  return !signal.aborted && sameBox(snapshot.bbox, requested)
}

/**
 * What to show for `key`. While a new box loads, the previous answer stays (the map only draws
 * the aircraft inside the current view, so nothing appears in the wrong place); its error doesn't.
 */
export function trafficFor(state: KeyedState, key: string | null): TrafficState {
  if (key === null) return NONE
  return { snapshot: state.snapshot, error: state.key === key ? state.error : null }
}
