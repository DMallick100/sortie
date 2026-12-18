"""4D conflict detection: drones vs manned aircraft, drones vs drones, drones vs keep-out zones.

"4D" = latitude, longitude, altitude, AND time. Two things only conflict if they are too close
at the SAME moment. Each drone's planned path comes from a nominal (calm, no failures)
`simulate()`, so it includes turns, climbs, and launch delays. Mission time t maps to wall-clock
time `launch_sec + t`. Aircraft are moved forward from their last report by constant-velocity
dead reckoning (`traffic.predict`).

Separation is a cylinder around each drone: a conflict is horizontal distance < H AND vertical
distance < V at the same time. Both must be breached; 2 km apart at the same altitude is fine,
and so is directly overhead 300 m higher.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from sortie.domain import Mission
from sortie.engine import SimResult, simulate
from sortie.geo import EARTH_RADIUS_M, haversine_m
from sortie.traffic import Aircraft, predict
from sortie.vehicle import AIRBORNE_STATUSES, VehicleState
from sortie.zones import in_zone

# Manned aircraft vs small UAS: 1000 m sideways, 150 m (~500 ft) vertically.
AIRCRAFT_HORIZONTAL_M = 1000.0
AIRCRAFT_VERTICAL_M = 150.0
# Drone vs drone, both under our control and flying precise GPS paths.
DRONE_HORIZONTAL_M = 100.0
DRONE_VERTICAL_M = 30.0
# Aircraft checks run every 2 s of mission time; drone and zone checks use every sim frame.
AIRCRAFT_SAMPLE_SEC = 2.0
METERS_PER_DEG_LAT = math.pi * EARTH_RADIUS_M / 180
# Two hits at most this many sample steps apart belong to the same conflict (allows for rounding).
CONTINUOUS_STEPS = 1.5
# Prefilter padding: a great circle drawn on a lat/lon box bulges by up to ~2% of its length.
GREAT_CIRCLE_BULGE = 0.02


@dataclass(frozen=True)
class Separation:
    horizontal_m: float
    vertical_m: float

    def breached(self, horizontal_m: float, vertical_m: float) -> bool:
        return horizontal_m < self.horizontal_m and vertical_m < self.vertical_m

    def severity(self, horizontal_m: float, vertical_m: float) -> float:
        """How deep inside the cylinder: below 1 means breached, 0 means the exact same point."""
        return max(horizontal_m / self.horizontal_m, vertical_m / self.vertical_m)


@dataclass(frozen=True)
class DeconflictConfig:
    aircraft: Separation = field(
        default_factory=lambda: Separation(AIRCRAFT_HORIZONTAL_M, AIRCRAFT_VERTICAL_M)
    )
    drone: Separation = field(
        default_factory=lambda: Separation(DRONE_HORIZONTAL_M, DRONE_VERTICAL_M)
    )
    aircraft_sample_sec: float = AIRCRAFT_SAMPLE_SEC
    # Mission altitudes are heights above the launch area; aircraft report altitude above sea
    # level. Drone altitude + ground_elevation_m puts both on the same scale.
    ground_elevation_m: float = 0.0


class ConflictKind(StrEnum):
    AIRCRAFT = "aircraft"
    DRONE = "drone"
    ZONE = "zone"


@dataclass(frozen=True)
class ClosestApproach:
    """The worst moment of a conflict, and where the drone was (altitude as in the mission)."""

    t_sec: float
    horizontal_m: float
    vertical_m: float
    lat_deg: float
    lon_deg: float
    alt_m: float


@dataclass(frozen=True)
class Conflict:
    """One continuous stretch of time during which `asset_id` is too close to `other`.

    `other` is a callsign (or ICAO24 address if there is none), a drone's asset id, or a zone id.
    Times are mission seconds (T+). For zones the closest approach is the entry point.
    `prediction_age_sec` (aircraft only) is how far ahead of the aircraft's last report the
    conflict starts; the larger it is, the less the prediction can be trusted.
    """

    kind: ConflictKind
    asset_id: str
    other: str
    start_t_sec: float
    end_t_sec: float
    closest: ClosestApproach
    prediction_age_sec: float | None = None

    def involves(self, asset_id: str) -> bool:
        return self.asset_id == asset_id or (
            self.kind is ConflictKind.DRONE and self.other == asset_id
        )


@dataclass(frozen=True)
class _Hit:
    """One sampled moment where separation was breached."""

    t_sec: float
    severity: float
    approach: ClosestApproach


Track = tuple[tuple[float, VehicleState], ...]  # (mission time, drone state)


def find_conflicts(
    mission: Mission,
    aircraft: Sequence[Aircraft],
    launch_sec: float,
    config: DeconflictConfig | None = None,
    only_asset: str | None = None,
) -> tuple[Conflict, ...]:
    """Every conflict in the mission (or only those involving `only_asset`)."""
    config = config or DeconflictConfig()
    result = simulate(mission)
    tracks = drone_tracks(result)
    mine = [a for a in tracks if only_asset in (None, a)]
    zones = (c for a in mine for c in _zone_conflicts(a, tracks[a], mission, result.dt_sec))
    drones = (
        c
        for c in _drone_conflicts(tracks, config, result.dt_sec)
        if only_asset is None or c.involves(only_asset)
    )
    stride = max(1, round(config.aircraft_sample_sec / result.dt_sec))
    traffic = (
        c
        for a in mine
        for plane in aircraft
        for c in _aircraft_conflicts(a, tracks[a][::stride], plane, launch_sec, config)
    )
    return (*zones, *drones, *traffic)


def drone_tracks(result: SimResult) -> dict[str, Track]:
    """Every frame's state for each drone, keyed by asset id, in mission route order."""
    ids = [v.asset_id for v in result.frames[0].vehicles]
    return {
        asset_id: tuple((f.t_sec, f.vehicles[i]) for f in result.frames)
        for i, asset_id in enumerate(ids)
    }


def _zone_conflicts(
    asset_id: str, track: Track, mission: Mission, step_sec: float
) -> Iterable[Conflict]:
    """Every frame, any status, exactly like the Monte Carlo zone check, so they agree."""
    for zone in mission.keep_out_zones:
        hits = [
            _Hit(t, 0.0, ClosestApproach(t, 0.0, 0.0, s.lat_deg, s.lon_deg, s.alt_m))
            for t, s in track
            if in_zone(s.lat_deg, s.lon_deg, s.alt_m, zone)
        ]
        yield from _to_conflicts(
            hits, step_sec, ConflictKind.ZONE, asset_id, zone.zone_id, first=True
        )


def _drone_conflicts(
    tracks: dict[str, Track], config: DeconflictConfig, step_sec: float
) -> Iterable[Conflict]:
    ids = list(tracks)
    for i, first in enumerate(ids):
        for second in ids[i + 1 :]:
            hits = [
                hit
                for (t, a), (_, b) in zip(tracks[first], tracks[second], strict=True)
                if a.status in AIRBORNE_STATUSES and b.status in AIRBORNE_STATUSES
                if (hit := _pair_hit(t, a, b, config.drone)) is not None
            ]
            yield from _to_conflicts(hits, step_sec, ConflictKind.DRONE, first, second)


def _pair_hit(t: float, a: VehicleState, b: VehicleState, sep: Separation) -> _Hit | None:
    horizontal = haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
    vertical = abs(a.alt_m - b.alt_m)
    if not sep.breached(horizontal, vertical):
        return None
    approach = ClosestApproach(t, horizontal, vertical, a.lat_deg, a.lon_deg, a.alt_m)
    return _Hit(t, sep.severity(horizontal, vertical), approach)


def _aircraft_conflicts(
    asset_id: str,
    track: Track,
    plane: Aircraft,
    launch_sec: float,
    config: DeconflictConfig,
) -> Iterable[Conflict]:
    """`track` is already thinned to the aircraft sample grid."""
    samples = [(t, s) for t, s in track if s.status in AIRBORNE_STATUSES]
    if plane.on_ground or plane.alt_m is None or not samples:
        return ()
    if not _could_meet(samples, plane, launch_sec, config):
        return ()
    hits = [
        hit
        for t, state in samples
        if (hit := _aircraft_hit(t, state, plane, launch_sec, config)) is not None
    ]
    label = plane.callsign or plane.icao24
    step = track[1][0] - track[0][0] if len(track) > 1 else config.aircraft_sample_sec
    conflicts = _to_conflicts(hits, step, ConflictKind.AIRCRAFT, asset_id, label)
    return tuple(_with_age(c, plane, launch_sec) for c in conflicts)


def _aircraft_hit(
    t: float, state: VehicleState, plane: Aircraft, launch_sec: float, config: DeconflictConfig
) -> _Hit | None:
    lat, lon, alt = predict(plane, launch_sec + t)
    if alt is None:
        return None
    horizontal = haversine_m(state.lat_deg, state.lon_deg, lat, lon)
    vertical = abs(state.alt_m + config.ground_elevation_m - alt)
    sep = config.aircraft
    if not sep.breached(horizontal, vertical):
        return None
    approach = ClosestApproach(t, horizontal, vertical, state.lat_deg, state.lon_deg, state.alt_m)
    return _Hit(t, sep.severity(horizontal, vertical), approach)


def _could_meet(
    samples: list[tuple[float, VehicleState]],
    plane: Aircraft,
    launch_sec: float,
    config: DeconflictConfig,
) -> bool:
    """Cheap test that skips most aircraft: can their paths even get near, in height and area?

    Constant velocity means the aircraft's altitude and position over the drone's flight span
    lie between its predicted endpoints (plus a pad for great-circle bulge).
    """
    start, end = launch_sec + samples[0][0], launch_sec + samples[-1][0]
    (lat0, lon0, alt0), (lat1, lon1, alt1) = predict(plane, start), predict(plane, end)
    drone_alts = [s.alt_m + config.ground_elevation_m for _, s in samples]
    sep = config.aircraft
    if _gap(min(drone_alts), max(drone_alts), min(alt0, alt1), max(alt0, alt1)) >= sep.vertical_m:
        return False
    pad_m = sep.horizontal_m + GREAT_CIRCLE_BULGE * haversine_m(lat0, lon0, lat1, lon1)
    lats = [s.lat_deg for _, s in samples]
    lons = [s.lon_deg for _, s in samples]
    lat_gap = _gap(min(lats), max(lats), min(lat0, lat1), max(lat0, lat1)) * METERS_PER_DEG_LAT
    lon_scale = METERS_PER_DEG_LAT * math.cos(math.radians(max(map(abs, lats))))
    lon_gap = _gap(min(lons), max(lons), min(lon0, lon1), max(lon0, lon1)) * lon_scale
    return math.hypot(lat_gap, lon_gap) < pad_m


def _gap(low_a: float, high_a: float, low_b: float, high_b: float) -> float:
    """Distance between two intervals on a line; 0 if they overlap."""
    return max(0.0, low_b - high_a, low_a - high_b)


def _to_conflicts(
    hits: list[_Hit],
    step_sec: float,
    kind: ConflictKind,
    asset_id: str,
    other: str,
    first: bool = False,
) -> list[Conflict]:
    """Group hits into continuous episodes (a missing sample ends one) and summarize each.

    `step_sec` is the time between samples. The closest approach is the most severe hit, or
    the first one when `first` (zone entry).
    """
    episodes: list[list[_Hit]] = []
    for hit in hits:
        if episodes and hit.t_sec - episodes[-1][-1].t_sec <= CONTINUOUS_STEPS * step_sec:
            episodes[-1] = [*episodes[-1], hit]
        else:
            episodes = [*episodes, [hit]]
    return [
        Conflict(
            kind=kind,
            asset_id=asset_id,
            other=other,
            start_t_sec=episode[0].t_sec,
            end_t_sec=episode[-1].t_sec,
            closest=(episode[0] if first else min(episode, key=lambda h: h.severity)).approach,
        )
        for episode in episodes
    ]


def _with_age(conflict: Conflict, plane: Aircraft, launch_sec: float) -> Conflict:
    age = launch_sec + conflict.start_t_sec - plane.position_time_sec
    return replace(conflict, prediction_age_sec=age)
