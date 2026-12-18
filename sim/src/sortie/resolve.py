"""Suggest fixes for conflicted drones, each one verified by re-simulating and re-checking.

For each drone with a conflict we look for the SMALLEST change of each type that clears ALL of
its conflicts at once:

- delay: launch later, in DELAY_STEP_SEC steps up to MAX_ADDED_DELAY_SEC;
- altitude: shift every waypoint up or down in ALTITUDE_STEP_M steps, staying inside the legal
  band [MIN_ALT_M, MAX_ALT_M] (heights above the launch area: 400 ft is the US Part 107 ceiling
  for small UAS, and 30 m is our own floor to keep clear of trees, masts, and buildings);
- detour: for keep-out zones, fly round the zone (detour.py), widening the margin if the first
  try still clips it. If a detour alone leaves aircraft or drone conflicts, a delay or altitude
  change is searched on top of the detour.

Every candidate is checked with `find_conflicts(..., only_asset=...)`, never assumed. Inputs are
never changed; each option carries its own new Route.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

from sortie.deconflict import Conflict, ConflictKind, DeconflictConfig, find_conflicts
from sortie.detour import detour_route, route_length_m
from sortie.domain import Mission, Route
from sortie.mission_io import MAX_LAUNCH_DELAY_SEC
from sortie.traffic import Aircraft
from sortie.vehicle import VehicleParams

DELAY_STEP_SEC = 30.0
MAX_ADDED_DELAY_SEC = 600.0
ALTITUDE_STEP_M = 30.0
MIN_ALT_M = 30.0
MAX_ALT_M = 120.0  # 400 ft
DETOUR_MARGINS_M = (150.0, 300.0, 500.0)
SECONDS_PER_MINUTE = 60


@dataclass(frozen=True)
class Resolution:
    """One verified way to clear every conflict of `asset_id`. `route` is the whole new route."""

    asset_id: str
    kinds: tuple[str, ...]  # any of "detour", "delay", "altitude", in the order applied
    description: str
    route: Route
    added_delay_sec: float = 0.0
    altitude_offset_m: float = 0.0
    added_distance_m: float = 0.0


@dataclass(frozen=True)
class _Problem:
    """Everything needed to re-check one drone."""

    mission: Mission
    aircraft: Sequence[Aircraft]
    launch_sec: float
    config: DeconflictConfig

    def remaining(self, route: Route, with_traffic: bool = True) -> tuple[Conflict, ...]:
        """Conflicts `route`'s drone still has if it flies `route` instead."""
        trial = with_route(self.mission, route)
        aircraft = self.aircraft if with_traffic else ()
        return find_conflicts(trial, aircraft, self.launch_sec, self.config, route.asset_id)

    def clears(self, route: Route) -> bool:
        return not self.remaining(route)


def with_route(mission: Mission, route: Route) -> Mission:
    """A NEW mission with the route of the same asset id swapped for `route`."""
    routes = tuple(route if r.asset_id == route.asset_id else r for r in mission.routes)
    return replace(mission, routes=routes)


def suggest_resolutions(
    mission: Mission,
    conflicts: Sequence[Conflict],
    aircraft: Sequence[Aircraft],
    launch_sec: float,
    config: DeconflictConfig | None = None,
) -> tuple[Resolution, ...]:
    """Options for every conflicted drone, in mission route order."""
    problem = _Problem(mission, aircraft, launch_sec, config or DeconflictConfig())
    return tuple(
        option
        for route in mission.routes
        if any(c.involves(route.asset_id) for c in conflicts)
        for option in _options_for(route, conflicts, problem)
    )


def _options_for(
    route: Route, conflicts: Sequence[Conflict], problem: _Problem
) -> Iterator[Resolution]:
    zone_ids = {
        c.other for c in conflicts if c.kind is ConflictKind.ZONE and c.asset_id == route.asset_id
    }
    yield from _delay_and_altitude(route, route, (), "", problem)
    if not zone_ids:
        return
    detour = _verified_detour(route, zone_ids, problem)
    if detour is None:
        return
    detoured, extra_m = detour
    names = ", ".join(sorted(zone_ids))
    label = f"Detour {route.asset_id} around {names} (+{extra_m:.0f} m)"
    if problem.clears(detoured):
        yield Resolution(route.asset_id, ("detour",), label, detoured, added_distance_m=extra_m)
        return
    yield from (
        replace(option, added_distance_m=extra_m)
        for option in _delay_and_altitude(route, detoured, ("detour",), label, problem)
    )


def _delay_and_altitude(
    original: Route, base: Route, kinds: tuple[str, ...], prefix: str, problem: _Problem
) -> Iterator[Resolution]:
    """The smallest delay and the smallest altitude change (each on top of `base`) that clear."""
    asset = original.asset_id
    delay = _first_clear(_delays(base), problem.clears)
    if delay is not None:
        added = delay.launch_delay_sec - base.launch_delay_sec
        text = _join(prefix, f"Delay {asset} launch {format_duration(added)}", "delay launch")
        yield Resolution(asset, (*kinds, "delay"), text, delay, added_delay_sec=added)
    shifted = _first_clear(_altitudes(base), problem.clears)
    if shifted is not None:
        offset = shifted.waypoints[0].alt_m - base.waypoints[0].alt_m
        change = f"{abs(offset):.0f} m {'higher' if offset > 0 else 'lower'}"
        text = _join(prefix, f"Fly {asset} {change}", f"fly {change}")
        yield Resolution(asset, (*kinds, "altitude"), text, shifted, altitude_offset_m=offset)


def _join(prefix: str, alone: str, after: str) -> str:
    return f"{prefix} and {after}" if prefix else alone


def _first_clear(candidates: Iterator[Route], clears: Callable[[Route], bool]) -> Route | None:
    return next((c for c in candidates if clears(c)), None)


def _delays(route: Route) -> Iterator[Route]:
    steps = int(MAX_ADDED_DELAY_SEC // DELAY_STEP_SEC)
    for k in range(1, steps + 1):
        delay = route.launch_delay_sec + k * DELAY_STEP_SEC
        if delay <= MAX_LAUNCH_DELAY_SEC:  # stay a valid mission when sent back to us
            yield replace(route, launch_delay_sec=delay)


def _altitudes(route: Route) -> Iterator[Route]:
    """Shifted copies, smallest change first (lower before higher), all inside the legal band."""
    span = MAX_ALT_M - MIN_ALT_M
    steps = int(span // ALTITUDE_STEP_M)
    for k in range(1, steps + 1):
        for sign in (-1, 1):
            offset = sign * k * ALTITUDE_STEP_M
            alts = [w.alt_m + offset for w in route.waypoints]
            if MIN_ALT_M <= min(alts) and max(alts) <= MAX_ALT_M:
                yield replace(
                    route,
                    waypoints=tuple(replace(w, alt_m=w.alt_m + offset) for w in route.waypoints),
                )


def _verified_detour(
    route: Route, zone_ids: set[str], problem: _Problem
) -> tuple[Route, float] | None:
    """The tightest detour that clears the zones (other conflicts may remain), and its extra m."""
    zones = tuple(z for z in problem.mission.keep_out_zones if z.zone_id in zone_ids)
    speed = VehicleParams().cruise_speed_mps
    for margin in DETOUR_MARGINS_M:
        candidate = detour_route(route, zones, margin, speed)
        if candidate is not None and not _zone_conflicts_left(candidate, problem):
            return candidate, route_length_m(candidate) - route_length_m(route)
    return None


def _zone_conflicts_left(route: Route, problem: _Problem) -> bool:
    remaining = problem.remaining(route, with_traffic=False)
    return any(c.kind is ConflictKind.ZONE for c in remaining)


def format_duration(seconds: float) -> str:
    """90 -> "90 s", 150 -> "2 min 30 s", 600 -> "10 min"."""
    whole = round(seconds)
    if whole < 2 * SECONDS_PER_MINUTE:
        return f"{whole} s"
    minutes, rest = divmod(whole, SECONDS_PER_MINUTE)
    return f"{minutes} min {rest} s" if rest else f"{minutes} min"
