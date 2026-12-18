"""Re-plan on an `investigate` task: fly over the target next, then carry on with the route.

Pure: returns a new Mission and never touches the old one. Timing rule:
- waypoints before the target keep their planned times;
- the target is reached at cruise speed from the waypoint before it;
- every later waypoint shifts by the same extra time, so the rest of the route keeps its pace.
The drone flies over the target at the altitude of the waypoint before it: a CoT point says
where the thing is (often on the ground), not how high to fly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from sortie.domain import Mission, Route, Task, Waypoint
from sortie.geo import haversine_m
from sortie.vehicle import VehicleParams

INVESTIGATE = "investigate"
# Closer than the drone's arrival radius, the target would count as already reached.
MIN_LEG_M = VehicleParams().arrival_radius_m


class ReplanError(ValueError):
    """The task can't be applied to this mission. The message is user-readable."""


@dataclass(frozen=True)
class Replan:
    mission: Mission
    asset_id: str
    inserted_index: int
    added_distance_m: float
    added_time_sec: float

    @property
    def route(self) -> Route:
        return next(r for r in self.mission.routes if r.asset_id == self.asset_id)


def next_waypoint_index(route: Route, mission_t_sec: float) -> int:
    """Index of the waypoint the drone is heading for at mission time `mission_t_sec`, going by
    the plan (waypoint times count from the route's own launch). Past the end -> len(waypoints),
    meaning append. Before launch -> 1, right after the launch point."""
    elapsed = mission_t_sec - route.launch_delay_sec
    for index, waypoint in enumerate(route.waypoints[1:], start=1):
        if waypoint.t_sec > elapsed:
            return index
    return len(route.waypoints)


def insert_investigate(
    mission: Mission,
    task: Task,
    next_index: int,
    cruise_speed_mps: float = VehicleParams().cruise_speed_mps,
) -> Replan:
    """A new mission where `task.asset_id` flies to the target at `next_index`, then continues."""
    if task.kind != INVESTIGATE or task.target is None:
        raise ReplanError(f"Task {task.task_id} is not an investigate task with a target")
    route = _route(mission, task.asset_id)
    waypoints = route.waypoints
    if not 1 <= next_index <= len(waypoints):
        raise ReplanError(f"{route.asset_id}: next waypoint must be 1 to {len(waypoints)}")
    before = waypoints[next_index - 1]
    after = waypoints[next_index] if next_index < len(waypoints) else None
    to_target_m = _distance(before, task.target)
    from_target_m = _distance(task.target, after) if after else 0.0
    if to_target_m < MIN_LEG_M or (after and from_target_m < MIN_LEG_M):
        raise ReplanError(f"{route.asset_id} already flies over that point")
    target = Waypoint(
        lat_deg=task.target.lat_deg,
        lon_deg=task.target.lon_deg,
        alt_m=before.alt_m,
        t_sec=before.t_sec + to_target_m / cruise_speed_mps,
    )
    shift = target.t_sec + from_target_m / cruise_speed_mps - after.t_sec if after else 0.0
    later = tuple(replace(w, t_sec=w.t_sec + shift) for w in waypoints[next_index:])
    new_route = replace(route, waypoints=(*waypoints[:next_index], target, *later))
    original_leg_m = _distance(before, after) if after else 0.0
    return Replan(
        mission=replace(mission, routes=_swap(mission.routes, new_route)),
        asset_id=route.asset_id,
        inserted_index=next_index,
        added_distance_m=to_target_m + from_target_m - original_leg_m,
        added_time_sec=shift if after else target.t_sec - before.t_sec,
    )


def _route(mission: Mission, asset_id: str) -> Route:
    for route in mission.routes:
        if route.asset_id == asset_id:
            return route
    raise ReplanError(f"The mission has no route for {asset_id}")


def _swap(routes: tuple[Route, ...], new_route: Route) -> tuple[Route, ...]:
    return tuple(new_route if r.asset_id == new_route.asset_id else r for r in routes)


def _distance(a: Waypoint, b: Waypoint) -> float:
    return haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
