/**
 * Air traffic from GET /api/traffic (sim/src/sortie/airspace_wire.py), validated at the boundary.
 * `source` is "live" only for a fresh OpenSky answer; "recorded" is a saved snapshot.
 */
import type { Mission } from '../domain/mission'
import { asObject, bool, list, num, oneOf, optNum, optStr, str, type Json } from '../sim/validate'

export const TRAFFIC_SOURCES = ['live', 'recorded'] as const
export type TrafficSource = (typeof TRAFFIC_SOURCES)[number]

/** How far past the mission's edges to look; same as TRAFFIC_MARGIN_DEG in airspace_request.py. */
export const TRAFFIC_MARGIN_DEG = 1
const MAX_LAT_DEG = 90
const MAX_LON_DEG = 180

export interface Aircraft {
  readonly icao24: string
  readonly callsign: string | null
  readonly latDeg: number
  readonly lonDeg: number
  /** Meters above mean sea level; null if the aircraft didn't report one. */
  readonly altM: number | null
  readonly groundSpeedMps: number | null
  /** Clockwise from true north. */
  readonly trackDeg: number | null
  readonly verticalRateMps: number | null
  readonly onGround: boolean
  /** Unix seconds of the last position report. */
  readonly positionTimeSec: number
}

/** Where traffic data came from, shared by both airspace endpoints. */
export interface TrafficSourceInfo {
  readonly source: TrafficSource
  /** Unix seconds the snapshot describes. */
  readonly snapshotTimeSec: number
  /** For recorded data: when it was really captured. */
  readonly recordedAtSec: number | null
  /** Why we fell back to recorded data, if we did. */
  readonly notice: string | null
}

export interface TrafficSnapshot extends TrafficSourceInfo {
  readonly aircraft: readonly Aircraft[]
}

export interface BoundingBox {
  readonly lamin: number
  readonly lomin: number
  readonly lamax: number
  readonly lomax: number
}

/** Throws ServerMessageError if `data` isn't a well-formed traffic snapshot. */
export function parseTrafficSnapshot(data: unknown): TrafficSnapshot {
  const obj = asObject(data, 'traffic')
  return { ...parseSourceInfo(obj), aircraft: list(obj, 'aircraft', parseAircraft) }
}

export function parseSourceInfo(obj: Json): TrafficSourceInfo {
  return {
    source: oneOf(obj, 'source', TRAFFIC_SOURCES, 'traffic source'),
    snapshotTimeSec: num(obj, 'snapshotTimeSec'),
    recordedAtSec: optNum(obj, 'recordedAtSec'),
    notice: optStr(obj, 'notice'),
  }
}

function parseAircraft(value: unknown): Aircraft {
  const obj = asObject(value, 'aircraft')
  return {
    icao24: str(obj, 'icao24'),
    callsign: optStr(obj, 'callsign'),
    latDeg: num(obj, 'latDeg'),
    lonDeg: num(obj, 'lonDeg'),
    altM: optNum(obj, 'altM'),
    groundSpeedMps: optNum(obj, 'groundSpeedMps'),
    trackDeg: optNum(obj, 'trackDeg'),
    verticalRateMps: optNum(obj, 'verticalRateMps'),
    onGround: bool(obj, 'onGround'),
    positionTimeSec: num(obj, 'positionTimeSec'),
  }
}

/** Every waypoint and zone corner plus the margin, or null for an empty mission. */
export function trafficBox(mission: Mission, marginDeg: number = TRAFFIC_MARGIN_DEG): BoundingBox | null {
  const points = [
    ...mission.routes.flatMap((r) => r.waypoints.map((w) => [w.latDeg, w.lonDeg] as const)),
    ...mission.keepOutZones.flatMap((z) => z.polygon),
  ]
  if (points.length === 0) return null
  const lats = points.map(([lat]) => lat)
  const lons = points.map(([, lon]) => lon)
  return {
    lamin: Math.max(-MAX_LAT_DEG, Math.min(...lats) - marginDeg),
    lomin: Math.max(-MAX_LON_DEG, Math.min(...lons) - marginDeg),
    lamax: Math.min(MAX_LAT_DEG, Math.max(...lats) + marginDeg),
    lomax: Math.min(MAX_LON_DEG, Math.max(...lons) + marginDeg),
  }
}
