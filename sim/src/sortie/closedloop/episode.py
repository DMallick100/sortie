"""Draw one response episode: a route, keep-out zones beside it, sensors, and an attacker.

Sensor, air-mass and attacker parameters come from the Round-2 `ScenarioConfig` ranges. What
this adds for the response problem:
- keep-out zones placed beside the track the drone would fly with no attack, with a
  clearance, so an undisturbed flight never enters one;
- scenario types: normal / jammer near the route / spoofer / both;
- a spoofer that, more often than not, drags the drone TOWARD a zone. In closed loop the
  autopilot cancels the reported drift, so the true drone moves the opposite way; the
  reported drift therefore points away from the zone;
- a battery sized to the flight (endurance = planned time x a factor), so loitering forever
  is not free.
Jammer standoff is narrowed from Round 2's 0-2500 m to "near the route" (most Round-2
jammers were too far away to matter to a response policy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from sortie.closedloop.frame import LocalFrame
from sortie.closedloop.world import Episode
from sortie.disturbance import Disturbance, Wind
from sortie.domain import KeepOutZone, Mission, Route
from sortie.engine import simulate
from sortie.sensors.attacks import Jammer, Spoofer
from sortie.sensors.sampling import JAMMER_ALT_M, sample_spoofer, sample_suite
from sortie.sensors.scenario import (
    IN_DISTRIBUTION,
    OUT_OF_DISTRIBUTION,
    Range,
    ScenarioConfig,
    sample_route,
    sample_wind,
    uniform,
)
from sortie.sensors.truth import SENSOR_DT_SEC
from sortie.vehicle import Status, VehicleParams

SCENARIOS: tuple[str, ...] = ("normal", "jam", "spoof", "both")
NOMINAL_DT_SEC = 1.0
POWER_W = 150.0
SECONDS_PER_HOUR = 3600.0
ZONE_FLOOR_M = 0.0
ZONE_CEILING_M = 1000.0  # far above any flight here: a climb can't hop over a zone
MIN_ZONE_CLEARANCE_M = 50.0  # from the no-attack track to the zone's corner circle
ZONE_TRIES = 8
ZONE_CORNERS = 4
SPOOF_AIM_SPREAD_DEG = 20.0
ZONE_AFTER_ONSET_SEC: Range = (20.0, 80.0)
ZONE_ANYWHERE_FRAC: Range = (0.2, 0.9)
JAMMER_AFTER_ONSET_FRAC: Range = (0.2, 0.9)
EXTRA_TICKS = 20


@dataclass(frozen=True)
class ResponseConfig:
    """How response episodes are drawn. `base` holds the Round-2 sensor/attack ranges."""

    base: ScenarioConfig = IN_DISTRIBUTION
    scenario_weights: tuple[float, float, float, float] = (0.25, 0.25, 0.35, 0.15)
    jam_standoff_m: Range = (0.0, 800.0)
    spoof_drift_ranges: tuple[Range, ...] = ()  # empty: base.spoof_drift_mps
    zone_count: tuple[int, int] = (1, 2)
    zone_half_size_m: Range = (60.0, 150.0)
    zone_clearance_m: Range = (60.0, 200.0)
    spoof_toward_zone_prob: float = 0.6
    endurance_factor: Range = (1.6, 2.4)

    def __post_init__(self) -> None:
        weights = np.asarray(self.scenario_weights, dtype=float)
        if len(weights) != len(SCENARIOS) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("scenario_weights needs one non-negative weight per scenario")
        if not 0.0 <= self.spoof_toward_zone_prob <= 1.0:
            raise ValueError("spoof_toward_zone_prob must be a probability")
        if self.endurance_factor[0] <= 1.0:
            raise ValueError("endurance_factor must leave more battery than the planned flight")


TRAIN = ResponseConfig()
NO_ATTACK = replace(TRAIN, scenario_weights=(1.0, 0.0, 0.0, 0.0))
# Shifted world: Round 2's out-of-distribution sensors and air (faster aircraft, cheaper IMU,
# rougher air, weaker sky), stronger narrowband jammers from farther away, and spoofers that
# are either slower (0.3-0.8 m/s, careful C/N0) or faster (5-8 m/s) than anything in training.
SHIFTED = replace(
    TRAIN,
    base=OUT_OF_DISTRIBUTION,
    jam_standoff_m=(300.0, 1500.0),
    spoof_drift_ranges=((0.3, 0.8), (5.0, 8.0)),
    zone_clearance_m=(40.0, 260.0),
    scenario_weights=(0.1, 0.25, 0.45, 0.2),
)
PRESETS: dict[str, ResponseConfig] = {"train": TRAIN, "no_attack": NO_ATTACK, "shifted": SHIFTED}


@dataclass(frozen=True, eq=False)
class NominalTrack:
    """The flight with no attack and a perfect position, sampled once a second."""

    north_m: np.ndarray
    east_m: np.ndarray
    heading_deg: np.ndarray

    @property
    def duration_sec(self) -> float:
        return (len(self.north_m) - 1) * NOMINAL_DT_SEC

    def index_at(self, t_sec: float) -> int:
        return int(min(max(t_sec / NOMINAL_DT_SEC, 0), len(self.north_m) - 1))


def nominal_track(route: Route, params: VehicleParams, wind: Wind) -> NominalTrack:
    """Fly the route open loop (the ordinary Sortie engine) to learn where it goes."""
    result = simulate(
        Mission(name=route.asset_id, routes=(route,)),
        params=params,
        dt_sec=NOMINAL_DT_SEC,
        disturbance=Disturbance(wind=wind),
    )
    states = [f.vehicles[0] for f in result.frames]
    if states[-1].status is not Status.COMPLETE:
        raise ValueError(f"{route.asset_id}: the undisturbed flight does not complete")
    frame = LocalFrame(route.waypoints[0].lat_deg, route.waypoints[0].lon_deg)
    local = np.array([frame.to_local(s.lat_deg, s.lon_deg) for s in states])
    return NominalTrack(local[:, 0], local[:, 1], np.array([s.heading_deg for s in states]))


def sample_episode(seed: int, config: ResponseConfig = TRAIN) -> Episode:
    """Deterministic in (seed, config)."""
    setup_seed, sensor_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(setup_seed)
    base = config.base
    route = sample_route(rng, base, "uas-1")
    speed, wind = uniform(rng, base.speed_mps), sample_wind(rng, base)
    track = nominal_track(route, VehicleParams(cruise_speed_mps=speed), wind)
    weights = np.asarray(config.scenario_weights, dtype=float)
    scenario = SCENARIOS[int(rng.choice(len(SCENARIOS), p=weights / weights.sum()))]
    onset = uniform(rng, base.onset_frac) * track.duration_sec
    endurance = track.duration_sec * uniform(rng, config.endurance_factor)
    suite = sample_suite(rng, base)
    frame = LocalFrame(route.waypoints[0].lat_deg, route.waypoints[0].lon_deg)
    zones, aim_deg = _zones(rng, config, track, frame, onset, scenario in ("spoof", "both"))
    spoofer = _spoofer(rng, config, onset, aim_deg) if scenario in ("spoof", "both") else None
    jammer = _jammer(rng, config, track, onset) if scenario in ("jam", "both") else None
    return Episode(
        route=route,
        zones=zones,
        params=VehicleParams(
            cruise_speed_mps=speed,
            power_w=POWER_W,
            battery_wh=POWER_W * endurance / SECONDS_PER_HOUR,
        ),
        wind=wind,
        suite=suite,
        jammer=jammer,
        spoofer=spoofer,
        sensor_seed=int(sensor_seed.generate_state(1)[0]),
        max_ticks=int(endurance / SENSOR_DT_SEC) + EXTRA_TICKS,
        scenario=scenario,
        nominal_duration_sec=track.duration_sec,
    )


def _zones(
    rng: np.random.Generator,
    config: ResponseConfig,
    track: NominalTrack,
    frame: LocalFrame,
    onset_sec: float,
    after_onset: bool,
) -> tuple[tuple[KeepOutZone, ...], float | None]:
    """Zones beside the track, and the bearing from the track to the first one (for aiming)."""
    count = int(rng.integers(config.zone_count[0], config.zone_count[1] + 1))
    zones: list[KeepOutZone] = []
    aim_deg: float | None = None
    for i in range(count):
        if after_onset and i == 0:
            anchor_sec = onset_sec + uniform(rng, ZONE_AFTER_ONSET_SEC)
        else:
            anchor_sec = uniform(rng, ZONE_ANYWHERE_FRAC) * track.duration_sec
        placed = _place_zone(rng, config, track, frame, track.index_at(anchor_sec), f"zone-{i}")
        if placed is None:
            continue
        zones.append(placed[0])
        aim_deg = placed[1] if aim_deg is None else aim_deg
    return tuple(zones), aim_deg


def _place_zone(
    rng: np.random.Generator,
    config: ResponseConfig,
    track: NominalTrack,
    frame: LocalFrame,
    anchor: int,
    zone_id: str,
) -> tuple[KeepOutZone, float] | None:
    """A square abeam track sample `anchor`, or None if none fits clear of the whole track."""
    for _ in range(ZONE_TRIES):
        half = uniform(rng, config.zone_half_size_m)
        radius = half * math.sqrt(2.0)  # centre to corner
        bearing = float(track.heading_deg[anchor]) + (90.0 if rng.random() < 0.5 else -90.0)
        reach = radius + uniform(rng, config.zone_clearance_m)
        north = float(track.north_m[anchor]) + reach * math.cos(math.radians(bearing))
        east = float(track.east_m[anchor]) + reach * math.sin(math.radians(bearing))
        spin = float(rng.uniform(0.0, 90.0))
        nearest = float(np.hypot(track.north_m - north, track.east_m - east).min())
        if nearest < radius + MIN_ZONE_CLEARANCE_M:
            continue
        corners = tuple(
            frame.to_geo(
                north + radius * math.cos(math.radians(spin + 360.0 * c / ZONE_CORNERS)),
                east + radius * math.sin(math.radians(spin + 360.0 * c / ZONE_CORNERS)),
            )
            for c in range(ZONE_CORNERS)
        )
        return KeepOutZone(zone_id, corners, ZONE_FLOOR_M, ZONE_CEILING_M), bearing % 360.0
    return None


def _spoofer(
    rng: np.random.Generator, config: ResponseConfig, onset_sec: float, aim_deg: float | None
) -> Spoofer:
    spoofer = sample_spoofer(rng, config.base, onset_sec)
    if config.spoof_drift_ranges:
        chosen = config.spoof_drift_ranges[int(rng.integers(len(config.spoof_drift_ranges)))]
        spoofer = replace(spoofer, drift_mps=uniform(rng, chosen))
    if aim_deg is None or rng.random() >= config.spoof_toward_zone_prob:
        return spoofer
    spread = float(rng.uniform(-SPOOF_AIM_SPREAD_DEG, SPOOF_AIM_SPREAD_DEG))
    return replace(spoofer, drift_dir_deg=(aim_deg + 180.0 + spread) % 360.0)


def _jammer(
    rng: np.random.Generator, config: ResponseConfig, track: NominalTrack, onset_sec: float
) -> Jammer:
    """Beside the track, abeam a point the drone reaches after switch-on (as Round 2)."""
    first = track.index_at(onset_sec)
    rest = len(track.north_m) - 1 - first
    k = first + int(rest * uniform(rng, JAMMER_AFTER_ONSET_FRAC))
    side = math.radians(float(track.heading_deg[k]) + (90.0 if rng.random() < 0.5 else -90.0))
    standoff = uniform(rng, config.jam_standoff_m)
    return Jammer(
        north_m=float(track.north_m[k]) + standoff * math.cos(side),
        east_m=float(track.east_m[k]) + standoff * math.sin(side),
        alt_m=JAMMER_ALT_M,
        eirp_dbw=uniform(rng, config.base.jam_eirp_dbw),
        on_sec=onset_sec,
        q_factor=uniform(rng, config.base.jam_q),
    )
