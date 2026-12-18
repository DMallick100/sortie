/**
 * Air traffic from GET /api/traffic (sim/src/sortie/airspace_wire.py), validated at the boundary.
 * `source` is "live" only for a fresh OpenSky answer; "recorded" is a saved snapshot.
 */
import { asObject, bool, list, num, oneOf, optNum, optStr, str, type Json } from '../sim/validate'

export const TRAFFIC_SOURCES = ['live', 'recorded'] as const
export type TrafficSource = (typeof TRAFFIC_SOURCES)[number]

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

/** OpenSky credits spent today (UTC), as counted by our server. */
export interface CreditUsage {
  /** Credits this server spent since it started today; other users of the IP aren't counted. */
  readonly usedTodayEstimate: number
  /** OpenSky's own count from its last answer, if it sent one. */
  readonly remaining: number | null
  readonly dailyLimit: number
}

export interface TrafficSnapshot extends TrafficSourceInfo {
  /** The box this answer is for (echoed from the request), so stale answers can be dropped. */
  readonly bbox: BoundingBox
  readonly aircraft: readonly Aircraft[]
  readonly credits: CreditUsage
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
  return {
    ...parseSourceInfo(obj),
    bbox: parseBox(obj.bbox),
    aircraft: list(obj, 'aircraft', parseAircraft),
    credits: parseCredits(obj.credits),
  }
}

function parseBox(value: unknown): BoundingBox {
  const obj = asObject(value, 'bbox')
  return { lamin: num(obj, 'lamin'), lomin: num(obj, 'lomin'), lamax: num(obj, 'lamax'), lomax: num(obj, 'lomax') }
}

function parseCredits(value: unknown): CreditUsage {
  const obj = asObject(value, 'credits')
  return {
    usedTodayEstimate: num(obj, 'usedTodayEstimate'),
    remaining: optNum(obj, 'remaining'),
    dailyLimit: num(obj, 'dailyLimit'),
  }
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
