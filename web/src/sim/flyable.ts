import type { Mission } from '../domain/mission'

/** The simulator can only fly a route with a start point and at least one target. */
export const MIN_WAYPOINTS_TO_FLY = 2

/** A copy of the mission with only the routes the simulator can fly (unfinished routes dropped). */
export function flyableMission(mission: Mission): Mission {
  return { ...mission, routes: mission.routes.filter((r) => r.waypoints.length >= MIN_WAYPOINTS_TO_FLY) }
}

/** Why the mission can't be rehearsed yet, or null if it can. */
export function rehearseBlocker(mission: Mission): string | null {
  return flyableMission(mission).routes.length === 0
    ? `Add a route with at least ${MIN_WAYPOINTS_TO_FLY} waypoints to rehearse.`
    : null
}
