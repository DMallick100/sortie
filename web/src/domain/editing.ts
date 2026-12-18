/**
 * Pure mission edits. Each returns a NEW Mission and never mutates its input,
 * so React sees a new object and redraws.
 */
import { haversineM, validateRoute, type Mission, type Route, type Waypoint } from './mission'

export const DEFAULT_NEW_WAYPOINT_ALT_M = 120

export interface LatLonAlt {
  readonly latDeg: number
  readonly lonDeg: number
  readonly altM: number
}

/** Recomputes tSec along a route: distance flown so far / cruise speed. */
export function retime(points: readonly LatLonAlt[], cruiseSpeedMps: number): Waypoint[] {
  return points.reduce<Waypoint[]>((waypoints, p) => {
    const previous = waypoints.at(-1)
    const tSec = previous ? previous.tSec + haversineM(previous, { ...p, tSec: 0 }) / cruiseSpeedMps : 0
    return [...waypoints, { latDeg: p.latDeg, lonDeg: p.lonDeg, altM: p.altM, tSec }]
  }, [])
}

function updateRoute(mission: Mission, assetId: string, change: (route: Route) => Route): Mission {
  if (!mission.routes.some((r) => r.assetId === assetId)) {
    throw new Error(`No route named ${assetId}`)
  }
  return {
    ...mission,
    routes: mission.routes.map((r) => (r.assetId === assetId ? change(r) : r)),
  }
}

export function appendWaypoint(
  mission: Mission,
  assetId: string,
  point: LatLonAlt,
  cruiseSpeedMps: number,
): Mission {
  return updateRoute(mission, assetId, (route) => ({
    ...route,
    waypoints: retime([...route.waypoints, point], cruiseSpeedMps),
  }))
}

export function removeWaypoint(
  mission: Mission,
  assetId: string,
  index: number,
  cruiseSpeedMps: number,
): Mission {
  return updateRoute(mission, assetId, (route) => ({
    ...route,
    waypoints: retime(route.waypoints.filter((_, i) => i !== index), cruiseSpeedMps),
  }))
}

/**
 * Swaps in a whole new route for the one with the same asset id, e.g. a verified fix from
 * POST /api/deconflict. Throws if it isn't a valid route, so a bad fix never reaches the plan.
 */
export function replaceRoute(mission: Mission, route: Route): Mission {
  const problems = validateRoute(route)
  if (problems.length > 0) throw new Error(`Can't apply this route: ${problems.join('; ')}`)
  return updateRoute(mission, route.assetId, () => route)
}

/** Adds an empty route with the next free name (uas-1, uas-2, ...). */
export function addRoute(mission: Mission): { mission: Mission; assetId: string } {
  const taken = new Set(mission.routes.map((r) => r.assetId))
  let n = 1
  while (taken.has(`uas-${n}`)) n += 1
  const assetId = `uas-${n}`
  return { mission: { ...mission, routes: [...mission.routes, { assetId, waypoints: [] }] }, assetId }
}
