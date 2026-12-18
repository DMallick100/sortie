/** Shared mission types. Mirrors sim/src/sortie/domain.py; keep the two in sync. */

export interface Waypoint {
  readonly latDeg: number
  readonly lonDeg: number
  readonly altM: number
  /** Planned time over the waypoint, seconds from mission start. */
  readonly tSec: number
}

export interface Route {
  readonly assetId: string
  /** Waypoint tSec counts from this route's own launch. */
  readonly waypoints: readonly Waypoint[]
  /** Seconds after mission start that this drone takes off; missing means 0 (KML has none). */
  readonly launchDelaySec?: number
}

/** Same limit as MAX_LAUNCH_DELAY_SEC in sim/src/sortie/mission_io.py. */
export const MAX_LAUNCH_DELAY_SEC = 3600

export interface KeepOutZone {
  readonly id: string
  /** Closed polygon as [lat, lon] pairs. */
  readonly polygon: readonly (readonly [number, number])[]
  readonly floorM: number
  readonly ceilingM: number
}

export interface Mission {
  readonly name: string
  readonly routes: readonly Route[]
  readonly keepOutZones: readonly KeepOutZone[]
}

const EARTH_RADIUS_M = 6_371_008.8

const toRad = (deg: number): number => (deg * Math.PI) / 180

/** Great-circle distance between two waypoints (ignores altitude). */
export function haversineM(a: Waypoint, b: Waypoint): number {
  const dLat = toRad(b.latDeg - a.latDeg)
  const dLon = toRad(b.lonDeg - a.lonDeg)
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(a.latDeg)) * Math.cos(toRad(b.latDeg)) * Math.sin(dLon / 2) ** 2
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)))
}

export function routeLengthM(route: Route): number {
  return route.waypoints.slice(1).reduce(
    (total, wp, i) => total + haversineM(route.waypoints[i], wp),
    0,
  )
}

/** Returns human-readable problems; an empty list means the route is valid. */
export function validateRoute(route: Route): string[] {
  const problems: string[] = []
  if (route.waypoints.length < 2) problems.push(`${route.assetId}: needs at least 2 waypoints`)
  const delay = route.launchDelaySec ?? 0
  if (!Number.isFinite(delay) || delay < 0 || delay > MAX_LAUNCH_DELAY_SEC) {
    problems.push(`${route.assetId}: launch delay must be 0 to ${MAX_LAUNCH_DELAY_SEC} s`)
  }
  route.waypoints.forEach((wp, i) => {
    if (Math.abs(wp.latDeg) > 90) problems.push(`${route.assetId}[${i}]: latitude out of range`)
    if (Math.abs(wp.lonDeg) > 180) problems.push(`${route.assetId}[${i}]: longitude out of range`)
    if (i > 0 && wp.tSec <= route.waypoints[i - 1].tSec) {
      problems.push(`${route.assetId}[${i}]: time must increase along the route`)
    }
  })
  return problems
}
