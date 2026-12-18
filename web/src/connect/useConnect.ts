import { useCallback, useEffect, useRef, useState } from 'react'
import type { Mission, Route } from '../domain/mission'
import type { FrameMessage } from '../sim/messages'
import { fetchCotStatus, ingestCot, previewCot } from './api'
import type { IngestResult } from './ingest'
import { previewVehicle } from './preview'
import type { CotStatus } from './status'
import { buildInvestigateTaskCot } from './taskCot'

export interface TaskRequest {
  readonly mission: Mission
  /** What the server simulates: only routes it can fly (see flyableMission). */
  readonly flyable: Mission
  readonly assetId: string
  readonly latDeg: number
  readonly lonDeg: number
  readonly frame: FrameMessage | null
}

export interface ConnectState {
  readonly status: CotStatus | null
  readonly previewXml: string | null
  /** The CoT task the browser sent, shown so the demo is transparent. */
  readonly sentTaskXml: string | null
  readonly taskResult: IngestResult | null
  readonly busy: boolean
  readonly error: string | null
}

export interface Connect extends ConnectState {
  readonly refreshStatus: () => void
  readonly preview: (mission: Mission, assetId: string, frame: FrameMessage | null) => void
  readonly sendTask: (request: TaskRequest) => void
}

const INITIAL: ConnectState = {
  status: null,
  previewXml: null,
  sentTaskXml: null,
  taskResult: null,
  busy: false,
  error: null,
}

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error))

/**
 * CoT output status, "Preview CoT", and "Simulate incoming task". A feasible re-plan is handed
 * to `onReplan`, which swaps the route into the plan. One request at a time; a new one cancels
 * the last.
 */
export function useConnect(onReplan: (route: Route, mission: Mission) => void): Connect {
  const [state, setState] = useState<ConnectState>(INITIAL)
  const inFlight = useRef<AbortController | null>(null)
  const onReplanRef = useRef(onReplan)
  useEffect(() => {
    onReplanRef.current = onReplan
  })

  const begin = useCallback((): AbortController => {
    inFlight.current?.abort()
    const controller = new AbortController()
    inFlight.current = controller
    return controller
  }, [])

  const fail = useCallback((controller: AbortController, error: unknown) => {
    if (!controller.signal.aborted) setState((s) => ({ ...s, busy: false, error: messageOf(error) }))
  }, [])

  const refreshStatus = useCallback(() => {
    fetchCotStatus()
      .then((status) => setState((s) => ({ ...s, status })))
      .catch((error: unknown) => setState((s) => ({ ...s, error: messageOf(error) })))
  }, [])

  const preview = useCallback(
    (mission: Mission, assetId: string, frame: FrameMessage | null) => {
      const vehicle = previewVehicle(mission, assetId, frame)
      if (!vehicle) {
        setState((s) => ({ ...s, error: `${assetId} has no waypoints to preview yet.` }))
        return
      }
      const controller = begin()
      setState((s) => ({ ...s, busy: true, error: null }))
      previewCot(vehicle, controller.signal)
        .then((result) => setState((s) => ({ ...s, busy: false, previewXml: result.xml })))
        .catch((error: unknown) => fail(controller, error))
    },
    [begin, fail],
  )

  const sendTask = useCallback(
    (request: TaskRequest) => {
      let xml: string
      try {
        xml = buildInvestigateTaskCot({ ...request, taskId: `web-task-${crypto.randomUUID()}`, now: new Date() })
      } catch (error) {
        setState((s) => ({ ...s, error: messageOf(error) }))
        return
      }
      const controller = begin()
      setState((s) => ({ ...s, busy: true, error: null, sentTaskXml: xml, taskResult: null }))
      ingestCot({ xml, mission: request.flyable, missionTSec: request.frame?.tSec ?? 0 }, controller.signal)
        .then((result) => {
          setState((s) => ({ ...s, busy: false, taskResult: result }))
          if (result.kind === 'task' && result.replan?.feasible) {
            onReplanRef.current(result.replan.route, request.mission)
          }
        })
        .catch((error: unknown) => fail(controller, error))
    },
    [begin, fail],
  )

  useEffect(() => {
    refreshStatus()
    return () => inFlight.current?.abort()
  }, [refreshStatus])

  return { ...state, refreshStatus, preview, sendTask }
}
