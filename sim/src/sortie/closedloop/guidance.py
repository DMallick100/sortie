"""Turns a response command into one `vehicle.step`, steering on the navigator's estimate.

`vehicle.step` already steers on `state.believed_position`, which is the dead-reckoning
estimate whenever `state.nav` is set. So each tick we hand it the navigator's estimate as
that `nav` and tell it GPS is out: the unchanged Sortie kinematics (turn-rate limit, climb
rate, wind, battery, waypoint capture, missed-waypoint count) then fly the drone on what it
BELIEVES, while its true latitude/longitude move with the real heading and wind.
"""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from typing import NamedTuple

from sortie.closedloop.navigator import NavMode
from sortie.disturbance import StepEnv, Wind
from sortie.domain import Route, Waypoint
from sortie.navigation import DeadReckoning
from sortie.vehicle import Status, VehicleParams, VehicleState, step

CLIMB_OFFSET_M = 60.0


class Maneuver(StrEnum):
    ROUTE = "route"  # keep flying the planned route
    RETREAT = "retreat"  # back along the track to the previous waypoint, orbit there
    HOLD = "hold"  # orbit the point where the hold began
    RETURN = "return"  # fly to the launch point and end the mission there


class Command(NamedTuple):
    nav_mode: NavMode = NavMode.GNSS
    maneuver: Maneuver = Maneuver.ROUTE
    climb: bool = False


def climbed(route: Route) -> Route:
    """The same route flown CLIMB_OFFSET_M higher."""
    return replace(
        route,
        waypoints=tuple(replace(w, alt_m=w.alt_m + CLIMB_OFFSET_M) for w in route.waypoints),
    )


def steer(
    vehicle: VehicleState,
    route: Route,
    params: VehicleParams,
    dt_sec: float,
    wind: Wind,
    estimate: tuple[float, float],
    command: Command,
    hold_point: tuple[float, float] | None,
) -> VehicleState:
    """One tick of flight. `estimate` is the believed (lat, lon). Returns a NEW state."""
    believing = replace(vehicle, nav=DeadReckoning(estimate[0], estimate[1]))
    env = StepEnv(wind=wind, gps_ok=False)
    flown = climbed(route) if command.climb else route
    if vehicle.status is Status.RETURNING or command.maneuver is Maneuver.RETURN:
        return step(replace(believing, status=Status.RETURNING), flown, params, dt_sec, env)
    if command.maneuver is Maneuver.ROUTE:
        return step(believing, flown, params, dt_sec, env)
    return _orbit(believing, flown, params, dt_sec, env, _orbit_point(flown, vehicle, hold_point))


def _orbit_point(
    route: Route, vehicle: VehicleState, hold_point: tuple[float, float] | None
) -> Waypoint:
    """Where a hold or retreat flies to: the hold point, else the previous waypoint."""
    current = route.waypoints[min(vehicle.next_wp, len(route.waypoints) - 1)]
    if hold_point is None:
        previous = route.waypoints[max(vehicle.next_wp - 1, 0)]
        return replace(previous, alt_m=current.alt_m)
    return Waypoint(hold_point[0], hold_point[1], current.alt_m, 0.0)


def _orbit(
    believing: VehicleState,
    route: Route,
    params: VehicleParams,
    dt_sec: float,
    env: StepEnv,
    point: Waypoint,
) -> VehicleState:
    """Fly toward `point` and keep circling it; route progress is left untouched."""
    detour = Route(route.asset_id, (route.waypoints[0], point))
    moved = step(replace(believing, next_wp=1), detour, params, dt_sec, env)
    if moved.status is Status.BATTERY_DEPLETED:
        return replace(moved, next_wp=believing.next_wp)
    return replace(
        moved,
        next_wp=believing.next_wp,
        status=Status.FLYING,
        speed_mps=believing.speed_mps,
        missed_waypoints=believing.missed_waypoints,
    )
