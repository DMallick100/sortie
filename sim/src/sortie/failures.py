"""Failure models and named presets. Turns a FailureConfig plus a seeded RNG into a Disturbance.

Every model is deliberately simple (see docs/day-05.md for the assumptions):

- Wind: one constant wind per run, speed uniform in [0, max_wind_mps], direction uniform.
- GPS loss: each drone, with probability gps_loss_prob, loses GPS once, starting at a uniform
  random time inside its event window, for a uniform random duration. Meanwhile it dead-reckons.
- Comms loss: each drone, with probability comms_loss_prob, loses its link once at a uniform
  random time and flies back to its launch point (status `returned`; its mission is incomplete).
- Attrition: each drone, with probability attrition_prob, is lost at a uniform random time.

The event window is EVENT_WINDOW_FRACTION of the drone's planned flight time (route length /
cruise speed), starting at its launch (mission start + the route's launch delay), so a failure
drawn for a flight lands while that drone is still airborne.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from sortie.disturbance import CALM_AIR, Disturbance, DroneFailures, Wind, Window
from sortie.domain import Mission, Route
from sortie.geo import haversine_m
from sortie.vehicle import VehicleParams

EVENT_WINDOW_FRACTION = 0.9
FULL_CIRCLE_DEG = 360.0
NOISE_SEED_BITS = 64


@dataclass(frozen=True)
class FailureConfig:
    """How hostile the world is. Probabilities are per drone, per run, in [0, 1]."""

    max_wind_mps: float = 0.0
    gps_loss_prob: float = 0.0
    gps_outage_min_sec: float = 0.0
    gps_outage_max_sec: float = 0.0
    heading_walk_deg: float = 0.0  # dead-reckoning heading drift, degrees per sqrt(second)
    comms_loss_prob: float = 0.0
    attrition_prob: float = 0.0

    def __post_init__(self) -> None:
        for name in ("gps_loss_prob", "comms_loss_prob", "attrition_prob"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not 0.0 <= self.gps_outage_min_sec <= self.gps_outage_max_sec:
            raise ValueError("GPS outage durations must satisfy 0 <= min <= max")
        if self.max_wind_mps < 0 or self.heading_walk_deg < 0:
            raise ValueError("max_wind_mps and heading_walk_deg can't be negative")


NOMINAL = FailureConfig()
CONTESTED = FailureConfig(
    gps_loss_prob=0.3,
    gps_outage_min_sec=30.0,
    gps_outage_max_sec=120.0,
    heading_walk_deg=1.0,
    comms_loss_prob=0.1,
)
HARSH = FailureConfig(
    max_wind_mps=8.0,
    gps_loss_prob=CONTESTED.gps_loss_prob,
    gps_outage_min_sec=CONTESTED.gps_outage_min_sec,
    gps_outage_max_sec=CONTESTED.gps_outage_max_sec,
    heading_walk_deg=CONTESTED.heading_walk_deg,
    comms_loss_prob=CONTESTED.comms_loss_prob,
    attrition_prob=0.05,
)
PRESETS: dict[str, FailureConfig] = {"nominal": NOMINAL, "contested": CONTESTED, "harsh": HARSH}


def planned_duration_sec(route: Route, params: VehicleParams) -> float:
    """Straight-line flight time along the route at cruise speed (ignores turns and wind)."""
    legs = zip(route.waypoints, route.waypoints[1:], strict=False)
    length_m = sum(haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg) for a, b in legs)
    return length_m / params.cruise_speed_mps


def sample_disturbance(
    mission: Mission, config: FailureConfig, params: VehicleParams, rng: random.Random
) -> Disturbance:
    """Draw one run's wind and failures. Same RNG state in, same Disturbance out."""
    wind = _sample_wind(config, rng)
    drones = tuple(
        (route.asset_id, _sample_drone(route, config, params, rng)) for route in mission.routes
    )
    return Disturbance(
        wind=wind,
        drones=drones,
        heading_walk_deg=config.heading_walk_deg,
        noise_seed=rng.getrandbits(NOISE_SEED_BITS),
    )


def _sample_wind(config: FailureConfig, rng: random.Random) -> Wind:
    if config.max_wind_mps == 0:
        return CALM_AIR
    return Wind.from_speed(rng.uniform(0, config.max_wind_mps), rng.uniform(0, FULL_CIRCLE_DEG))


def _sample_drone(
    route: Route, config: FailureConfig, params: VehicleParams, rng: random.Random
) -> DroneFailures:
    window_sec = planned_duration_sec(route, params) * EVENT_WINDOW_FRACTION
    launch = route.launch_delay_sec  # same draws as without a delay, just shifted in time
    gps_outage = None
    if _happens(config.gps_loss_prob, rng):
        start = launch + rng.uniform(0, window_sec)
        duration = rng.uniform(config.gps_outage_min_sec, config.gps_outage_max_sec)
        gps_outage = Window(start, start + duration)
    comms_loss = _event_time(config.comms_loss_prob, launch, window_sec, rng)
    loss = _event_time(config.attrition_prob, launch, window_sec, rng)
    return DroneFailures(gps_outage=gps_outage, comms_loss_sec=comms_loss, loss_sec=loss)


def _event_time(
    probability: float, launch_sec: float, window_sec: float, rng: random.Random
) -> float | None:
    """When a one-off failure strikes, or None. Draws in the same order as before delays."""
    if not _happens(probability, rng):
        return None
    return launch_sec + rng.uniform(0, window_sec)


def _happens(probability: float, rng: random.Random) -> bool:
    """A biased coin flip. Always draws, so the RNG stream doesn't depend on the probability."""
    return rng.random() < probability
