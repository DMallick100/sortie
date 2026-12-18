/**
 * The POST /api/deconflict result (sim/src/sortie/airspace_wire.py), validated at the boundary.
 * Times ending in TSec are mission seconds (T+); ...TimeSec are unix seconds.
 */
import type { Route, Waypoint } from '../domain/mission'
import { asObject, list, num, oneOf, optNum, ServerMessageError, str, type Json } from '../sim/validate'
import { parseSourceInfo, type TrafficSourceInfo } from './traffic'

export const CONFLICT_KINDS = ['aircraft', 'drone', 'zone'] as const
export type ConflictKind = (typeof CONFLICT_KINDS)[number]

export const FIX_KINDS = ['detour', 'delay', 'altitude'] as const
export type FixKind = (typeof FIX_KINDS)[number]

export interface ClosestApproach {
  readonly tSec: number
  readonly horizontalM: number
  readonly verticalM: number
  /** The drone's position at that moment (altitude as in the mission). */
  readonly latDeg: number
  readonly lonDeg: number
  readonly altM: number
}

export interface Conflict {
  readonly id: string
  readonly kind: ConflictKind
  readonly assetId: string
  /** Callsign (or ICAO24 address), another drone's asset id, or a zone id. */
  readonly other: string
  readonly startTSec: number
  readonly endTSec: number
  readonly closest: ClosestApproach
  /** Aircraft only: how far past the aircraft's last report the prediction reaches. */
  readonly predictionAgeSec: number | null
}

export interface Resolution {
  readonly assetId: string
  readonly kinds: readonly FixKind[]
  readonly description: string
  /** The whole new route, already verified conflict-free by the server. */
  readonly route: Route
  readonly addedDelaySec: number
  readonly altitudeOffsetM: number
  readonly addedDistanceM: number
}

export interface SeparationRule {
  readonly horizontalM: number
  readonly verticalM: number
}

export interface DeconflictReport {
  readonly launchTimeUtc: string
  readonly traffic: (TrafficSourceInfo & { readonly aircraftCount: number }) | null
  readonly separation: { readonly aircraft: SeparationRule; readonly drone: SeparationRule }
  readonly groundElevationM: number
  readonly conflicts: readonly Conflict[]
  readonly resolutions: readonly Resolution[]
  readonly unresolved: readonly string[]
}

/** Fixes for the drone in conflict; a drone-drone conflict can be fixed by moving either one. */
export function fixesFor(report: DeconflictReport, conflict: Conflict): readonly Resolution[] {
  const drones = conflict.kind === 'drone' ? [conflict.assetId, conflict.other] : [conflict.assetId]
  return report.resolutions.filter((r) => drones.includes(r.assetId))
}

/** Throws ServerMessageError if `data` isn't a well-formed deconfliction report. */
export function parseDeconflictReport(data: unknown): DeconflictReport {
  const obj = asObject(data, 'deconfliction report')
  const separation = asObject(obj.separation, 'separation')
  return {
    launchTimeUtc: str(obj, 'launchTimeUtc'),
    traffic: obj.traffic === null ? null : trafficInfo(obj.traffic),
    separation: {
      aircraft: separationRule(separation.aircraft),
      drone: separationRule(separation.drone),
    },
    groundElevationM: num(obj, 'groundElevationM'),
    conflicts: list(obj, 'conflicts', conflict),
    resolutions: list(obj, 'resolutions', resolution),
    unresolved: list(obj, 'unresolved', (v) => {
      if (typeof v !== 'string') throw new ServerMessageError('Expected unresolved ids to be strings')
      return v
    }),
  }
}

function trafficInfo(value: unknown): TrafficSourceInfo & { readonly aircraftCount: number } {
  const obj = asObject(value, 'traffic')
  return { ...parseSourceInfo(obj), aircraftCount: num(obj, 'aircraftCount') }
}

function separationRule(value: unknown): SeparationRule {
  const obj = asObject(value, 'separation rule')
  return { horizontalM: num(obj, 'horizontalM'), verticalM: num(obj, 'verticalM') }
}

function conflict(value: unknown): Conflict {
  const obj = asObject(value, 'conflict')
  const closest = asObject(obj.closest, 'closest approach')
  return {
    id: str(obj, 'id'),
    kind: oneOf(obj, 'kind', CONFLICT_KINDS, 'conflict kind'),
    assetId: str(obj, 'assetId'),
    other: str(obj, 'other'),
    startTSec: num(obj, 'startTSec'),
    endTSec: num(obj, 'endTSec'),
    closest: {
      tSec: num(closest, 'tSec'),
      horizontalM: num(closest, 'horizontalM'),
      verticalM: num(closest, 'verticalM'),
      latDeg: num(closest, 'latDeg'),
      lonDeg: num(closest, 'lonDeg'),
      altM: num(closest, 'altM'),
    },
    predictionAgeSec: optNum(obj, 'predictionAgeSec'),
  }
}

function resolution(value: unknown): Resolution {
  const obj = asObject(value, 'resolution')
  return {
    assetId: str(obj, 'assetId'),
    kinds: list(obj, 'kinds', (k) => oneOf({ kind: k }, 'kind', FIX_KINDS, 'fix kind')),
    description: str(obj, 'description'),
    route: parseRoute(obj.route),
    addedDelaySec: num(obj, 'addedDelaySec'),
    altitudeOffsetM: num(obj, 'altitudeOffsetM'),
    addedDistanceM: num(obj, 'addedDistanceM'),
  }
}

/** A whole Route from the server (also used by the Connect re-plan). */
export function parseRoute(value: unknown): Route {
  const obj = asObject(value, 'route')
  return {
    assetId: str(obj, 'assetId'),
    waypoints: list(obj, 'waypoints', waypoint),
    launchDelaySec: num(obj, 'launchDelaySec'),
  }
}

function waypoint(value: unknown): Waypoint {
  const obj: Json = asObject(value, 'waypoint')
  return {
    latDeg: num(obj, 'latDeg'),
    lonDeg: num(obj, 'lonDeg'),
    altM: num(obj, 'altM'),
    tSec: num(obj, 'tSec'),
  }
}
