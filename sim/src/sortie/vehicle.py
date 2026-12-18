"""One simulated drone: its limits, its state, and how its state advances by one time step."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from sortie.domain import Route
from sortie.geo import bearing_deg, destination, haversine_m, wrap_180

SECONDS_PER_HOUR = 3600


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
    FLYING = "flying"
    COMPLETE = "complete"
    BATTERY_DEPLETED = "battery_depleted"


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


def initial_state(route: Route, params: VehicleParams) -> VehicleState:
    """Start at waypoint 0, pointed at waypoint 1."""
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
        status=Status.FLYING,
    )


def step(state: VehicleState, route: Route, params: VehicleParams, dt_sec: float) -> VehicleState:
    """Advance one drone by dt_sec. Returns a NEW state; finished drones are returned unchanged."""
    if state.status is not Status.FLYING:
        return state

    target = route.waypoints[state.next_wp]
    heading = _turn_toward(state, target.lat_deg, target.lon_deg, params, dt_sec)
    distance = state.speed_mps * dt_sec
    lat, lon = destination(state.lat_deg, state.lon_deg, heading, distance)
    alt = _climb_toward(state.alt_m, target.alt_m, params.climb_rate_mps * dt_sec)
    battery = state.battery_frac - params.power_w * dt_sec / SECONDS_PER_HOUR / params.battery_wh

    moved = replace(
        state,
        lat_deg=lat,
        lon_deg=lon,
        alt_m=alt,
        heading_deg=heading,
        battery_frac=max(0.0, battery),
        distance_flown_m=state.distance_flown_m + distance,
    )
    if battery <= 0:
        return replace(moved, speed_mps=0.0, status=Status.BATTERY_DEPLETED)
    if _reached(moved, target.lat_deg, target.lon_deg, params):
        return _advance_waypoint(moved, route)
    return moved


def _turn_toward(
    state: VehicleState, lat: float, lon: float, params: VehicleParams, dt_sec: float
) -> float:
    """Turn toward the target, but no faster than the max turn rate allows."""
    desired = bearing_deg(state.lat_deg, state.lon_deg, lat, lon)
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
    distance = haversine_m(state.lat_deg, state.lon_deg, lat, lon)
    if distance <= params.arrival_radius_m:
        return True
    off_nose = abs(
        wrap_180(bearing_deg(state.lat_deg, state.lon_deg, lat, lon) - state.heading_deg)
    )
    return off_nose > 90 and distance <= 2 * params.turn_radius_m


def _advance_waypoint(state: VehicleState, route: Route) -> VehicleState:
    next_wp = state.next_wp + 1
    if next_wp >= len(route.waypoints):
        return replace(state, next_wp=next_wp, speed_mps=0.0, status=Status.COMPLETE)
    return replace(state, next_wp=next_wp)
