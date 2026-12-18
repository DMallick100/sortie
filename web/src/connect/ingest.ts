/**
 * POST /api/cot/ingest and /api/cot/preview answers (sim/src/sortie/cot_wire.py), validated.
 */
import { parseRoute } from '../airspace/report'
import type { Route } from '../domain/mission'
import { asObject, bool, num, optStr, ServerMessageError, str, type Json } from '../sim/validate'

export interface CotEventInfo {
  readonly uid: string
  readonly type: string
  readonly how: string
  readonly time: string
  readonly stale: string
  readonly callsign: string | null
}

export interface Replan {
  readonly assetId: string
  /** Where the target was inserted in the route's waypoint list. */
  readonly insertedIndex: number
  readonly addedDistanceM: number
  readonly addedTimeSec: number
  /** The whole new route; apply it only when `feasible`. */
  readonly route: Route
  /** True when the server re-simulated the new mission and the drone finished cleanly. */
  readonly feasible: boolean
  readonly outcome: string
  readonly finishTSec: number
  readonly batteryFrac: number
  readonly reason: string | null
}

export interface IngestedTrack {
  readonly kind: 'track'
  readonly event: CotEventInfo
  readonly trackId: string
  readonly trackKind: string
}

export interface IngestedTask {
  readonly kind: 'task'
  readonly event: CotEventInfo
  readonly taskId: string
  readonly assetId: string
  readonly replan: Replan | null
}

export type IngestResult = IngestedTrack | IngestedTask

export interface CotPreview {
  readonly xml: string
  readonly uid: string
  readonly type: string
}

export function parseIngestResult(data: unknown): IngestResult {
  const obj = asObject(data, 'ingest result')
  const event = parseEvent(obj.event)
  if (obj.kind === 'track') {
    const track = asObject(obj.track, 'track')
    return { kind: 'track', event, trackId: str(track, 'trackId'), trackKind: str(track, 'kind') }
  }
  if (obj.kind === 'task') {
    const task = asObject(obj.task, 'task')
    return {
      kind: 'task',
      event,
      taskId: str(task, 'taskId'),
      assetId: str(task, 'assetId'),
      replan: obj.replan === null ? null : parseReplan(obj.replan),
    }
  }
  throw new ServerMessageError(`Unknown ingest result kind: ${String(obj.kind)}`)
}

export function parsePreview(data: unknown): CotPreview {
  const obj = asObject(data, 'CoT preview')
  return { xml: str(obj, 'xml'), uid: str(obj, 'uid'), type: str(obj, 'type') }
}

function parseEvent(value: unknown): CotEventInfo {
  const obj: Json = asObject(value, 'event')
  return {
    uid: str(obj, 'uid'),
    type: str(obj, 'type'),
    how: str(obj, 'how'),
    time: str(obj, 'time'),
    stale: str(obj, 'stale'),
    callsign: optStr(obj, 'callsign'),
  }
}

function parseReplan(value: unknown): Replan {
  const obj = asObject(value, 'replan')
  return {
    assetId: str(obj, 'assetId'),
    insertedIndex: num(obj, 'insertedIndex'),
    addedDistanceM: num(obj, 'addedDistanceM'),
    addedTimeSec: num(obj, 'addedTimeSec'),
    route: parseRoute(obj.route),
    feasible: bool(obj, 'feasible'),
    outcome: str(obj, 'outcome'),
    finishTSec: num(obj, 'finishTSec'),
    batteryFrac: num(obj, 'batteryFrac'),
    reason: optStr(obj, 'reason'),
  }
}

