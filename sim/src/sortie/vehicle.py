"""One simulated drone: its limits, its state, and how its state advances by one time step."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from sortie.disturbance import CALM, StepEnv
from sortie.domain import Route, Waypoint
from sortie.geo import bearing_deg, haversine_m, wrap_180
from sortie.navigation import DeadReckoning, advance_estimate, fly_over_ground, update_fix

SECONDS_PER_HOUR = 3600
# A waypoint the drone believes it reached but was really this far from counts as missed
# (only possible while dead reckoning without GPS).
MISSED_WAYPOINT_M = 100.0


@dataclass(frozen=True)
class VehicleParams:
    """Performance limits shared by every drone in a run (small fixed-wing class by default)."""

    cruise_speed_mps: float = 15.0
    max_turn_rate_dps: float = 30.0
    climb_rate_mps: float = 3.0
    arrival_radius_m: float = 20.0
    battery_wh: float = 100.0
    power_w: float = 150.0

    @property
    def turn_radius_m(self) -> float:
        """Tightest circle the drone can fly: speed / turn rate (in radians per second)."""
        return self.cruise_speed_mps / math.radians(self.max_turn_rate_dps)


class Status(StrEnum):
    WAITING = "waiting"  # on the ground at the launch point until its launch delay passes
    FLYING = "flying"
    RETURNING = "returning"  # lost link: flying back to the launch point
    COMPLETE = "complete"
    BATTERY_DEPLETED = "battery_depleted"
    RETURNED = "returned"  # back at the launch point after a lost link; mission not done
    LOST = "lost"  # attrition: shot down, crashed, or otherwise gone


# In the air and moving. Only these are stepped, and only these can conflict with traffic.
AIRBORNE_STATUSES = frozenset({Status.FLYING, Status.RETURNING})
# Not finished yet: the simulation keeps running while any drone is in one of these.
ACTIVE_STATUSES = AIRBORNE_STATUSES | {Status.WAITING}


@dataclass(frozen=True)
class VehicleState:
    asset_id: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    heading_deg: float
    speed_mps: float
    battery_frac: float
    next_wp: int
    status: Status
    distance_flown_m: float = 0.0
    nav: DeadReckoning | None = None  # set only while GPS is out
    missed_waypoints: int = 0

    @property
    def believed_position(self) -> tuple[float, float]:
        """Where the drone thinks it is: the truth with GPS, its own estimate without."""
        if self.nav is None:
            return self.lat_deg, self.lon_deg
        return self.nav.lat_deg, self.nav.lon_deg


def initial_state(route: Route, params: VehicleParams) -> VehicleState:
    """Start at waypoint 0, pointed at waypoint 1; WAITING if the route has a launch delay."""
    if len(route.waypoints) < 2:
        raise ValueError(f"{route.asset_id}: needs at least 2 waypoints to fly")
    start, first_target = route.waypoints[0], route.waypoints[1]
    return VehicleState(
        asset_id=route.asset_id,
        lat_deg=start.lat_deg,
        lon_deg=start.lon_deg,
        alt_m=start.alt_m,
        heading_deg=bearing_deg(
            start.lat_deg, start.lon_deg, first_target.lat_deg, first_target.lon_deg
        ),
        speed_mps=params.cruise_speed_mps,
        battery_frac=1.0,
        next_wp=1,
        status=Status.WAITING if route.launch_delay_sec > 0 else Status.FLYING,
    )


def launch_if_due(state: VehicleState, route: Route, t_sec: float) -> VehicleState:
    """A waiting drone takes off once mission time reaches its route's launch delay."""
    if state.status is Status.WAITING and t_sec >= route.launch_delay_sec:
        return replace(state, status=Status.FLYING)
    return state


def step(
    state: VehicleState,
    route: Route,
    params: VehicleParams,
    dt_sec: float,
    env: StepEnv = CALM,
) -> VehicleState:
    """Advance one drone by dt_sec through `env`. Returns a NEW state.

    Finished and still-waiting drones are returned unchanged. With the default calm
    environment (no wind, GPS and comms up) this is exactly the day-3 kinematics.
    """
    if state.status not in AIRBORNE_STATUSES:
        return state
    if not env.alive:
        return replace(state, speed_mps=0.0, status=Status.LOST)
    current = _apply_events(state, env)
    target = _target(current, route)
    heading = _turn_toward(current, target.lat_deg, target.lon_deg, params, dt_sec)
    moved = _move(current, heading, target, params, dt_sec, env)
    if moved.battery_frac <= 0:
        return replace(moved, speed_mps=0.0, status=Status.BATTERY_DEPLETED)
    if _reached(moved, target.lat_deg, target.lon_deg, params):
        return _arrive(moved, route, target)
    return moved


def _apply_events(state: VehicleState, env: StepEnv) -> VehicleState:
    """A lost link turns the drone for home; a GPS outage starts (or ends) dead reckoning."""
    lost_link = not env.comms_ok and state.status is Status.FLYING
    return replace(
        state,
        status=Status.RETURNING if lost_link else state.status,
        nav=update_fix(state.nav, env, state.lat_deg, state.lon_deg),
    )


def _target(state: VehicleState, route: Route) -> Waypoint:
    """Next waypoint, or the launch point once the drone is returning home."""
    if state.status is Status.RETURNING:
        return route.waypoints[0]
    return route.waypoints[state.next_wp]


def _move(
    state: VehicleState,
    heading: float,
    target: Waypoint,
    params: VehicleParams,
    dt_sec: float,
    env: StepEnv,
) -> VehicleState:
    """Fly one step: the real track includes wind and any heading error; the estimate doesn't."""
    air_distance = state.speed_mps * dt_sec
    heading_error = state.nav.heading_error_deg if state.nav else 0.0
    lat, lon, ground_distance = fly_over_ground(
        state.lat_deg,
        state.lon_deg,
        (heading + heading_error) % 360,
        air_distance,
        env.wind,
        dt_sec,
    )
    nav = advance_estimate(state.nav, heading, air_distance) if state.nav else None
    battery = state.battery_frac - params.power_w * dt_sec / SECONDS_PER_HOUR / params.battery_wh
    return replace(
        state,
        lat_deg=lat,
        lon_deg=lon,
        alt_m=_climb_toward(state.alt_m, target.alt_m, params.climb_rate_mps * dt_sec),
        heading_deg=heading,
        battery_frac=max(0.0, battery),
        distance_flown_m=state.distance_flown_m + ground_distance,
        nav=nav,
    )


def _turn_toward(
    state: VehicleState, lat: float, lon: float, params: VehicleParams, dt_sec: float
) -> float:
    """Turn toward the target, but no faster than the max turn rate allows."""
    here_lat, here_lon = state.believed_position
    desired = bearing_deg(here_lat, here_lon, lat, lon)
    error = wrap_180(desired - state.heading_deg)  # shortest way round: + right, - left
    max_turn = params.max_turn_rate_dps * dt_sec
    turn = max(-max_turn, min(max_turn, error))
    return (state.heading_deg + turn) % 360


def _climb_toward(alt: float, target_alt: float, max_change: float) -> float:
    change = max(-max_change, min(max_change, target_alt - alt))
    return alt + change


def _reached(state: VehicleState, lat: float, lon: float, params: VehicleParams) -> bool:
    """Close enough, OR the waypoint is behind us inside our turning circle (we flew past it).

    Without the second rule a drone that can't turn tightly enough would orbit a
    waypoint forever, the classic "waypoint capture" bug.
    """
    here_lat, here_lon = state.believed_position
    distance = haversine_m(here_lat, here_lon, lat, lon)
    if distance <= params.arrival_radius_m:
        return True
    off_nose = abs(wrap_180(bearing_deg(here_lat, here_lon, lat, lon) - state.heading_deg))
    return off_nose > 90 and distance <= 2 * params.turn_radius_m


def _arrive(state: VehicleState, route: Route, target: Waypoint) -> VehicleState:
    """The drone believes it reached `target`; count it as missed if it was really far off."""
    if state.status is Status.RETURNING:
        return replace(state, speed_mps=0.0, status=Status.RETURNED)
    true_miss_m = haversine_m(state.lat_deg, state.lon_deg, target.lat_deg, target.lon_deg)
    missed = 1 if true_miss_m > MISSED_WAYPOINT_M else 0
    return _advance_waypoint(
        replace(state, missed_waypoints=state.missed_waypoints + missed), route
    )


def _advance_waypoint(state: VehicleState, route: Route) -> VehicleState:
    next_wp = state.next_wp + 1
    if next_wp >= len(route.waypoints):
        return replace(state, next_wp=next_wp, speed_mps=0.0, status=Status.COMPLETE)
    return replace(state, next_wp=next_wp)
