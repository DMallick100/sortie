"""How random the generated world is: mission geometry, sensors, and attacks.

`IN_DISTRIBUTION` is what the detector trains on. `OUT_OF_DISTRIBUTION` shifts every knob the
detector could lean on (a cheaper IMU, gustier air, a weaker sky, narrowband jammers from
farther away, and a careful spoofer that drifts slowly and imitates natural C/N0 spread), so
the OOD score says how much of the in-distribution score was memorised parameter ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sortie.disturbance import Wind
from sortie.domain import Route, Waypoint
from sortie.geo import destination

NORMAL, JAMMED, SPOOFED = 0, 1, 2
CLASS_NAMES: tuple[str, ...] = ("normal", "jammed", "spoofed")
Range = tuple[float, float]


@dataclass(frozen=True)
class ScenarioConfig:
    class_weights: tuple[float, float, float] = (0.4, 0.3, 0.3)
    legs: tuple[int, int] = (3, 6)
    leg_m: Range = (400.0, 1500.0)
    max_turn_deg: float = 120.0
    alt_m: Range = (60.0, 150.0)
    speed_mps: Range = (12.0, 22.0)
    wind_max_mps: float = 10.0
    imu_grade: Range = (0.8, 1.25)  # multiplies every IMU error term
    gust_sigma_mps: Range = (0.2, 0.8)
    sky_cn0_dbhz: Range = (41.0, 47.0)  # mean C/N0 of the real sky for this flight
    onset_frac: Range = (0.15, 0.6)  # attack starts this far into the flight
    jam_eirp_dbw: Range = (-60.0, -20.0)
    jam_standoff_m: Range = (0.0, 1500.0)
    jam_q: Range = (2.0, 2.0)
    spoof_drift_mps: Range = (1.0, 5.0)
    spoof_ramp_sec: Range = (5.0, 30.0)
    spoof_cn0_dbhz: Range = (45.0, 52.0)
    spoof_spread_db: Range = (0.3, 1.5)
    spoof_sats: tuple[int, int] = (8, 12)
    spoof_hdop: Range = (0.7, 1.0)
    spoof_noise_scale: Range = (0.2, 0.5)

    def __post_init__(self) -> None:
        weights = np.asarray(self.class_weights)
        if np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("class_weights must be non-negative and not all zero")
        for name, value in vars(self).items():
            if isinstance(value, tuple) and name != "class_weights" and value[0] > value[1]:
                raise ValueError(f"{name}: range low must be <= high, got {value}")


IN_DISTRIBUTION = ScenarioConfig()
OUT_OF_DISTRIBUTION = replace(
    IN_DISTRIBUTION,
    speed_mps=(18.0, 26.0),
    imu_grade=(2.0, 3.0),
    gust_sigma_mps=(0.8, 1.5),
    sky_cn0_dbhz=(38.0, 44.0),
    jam_eirp_dbw=(-40.0, 0.0),
    jam_standoff_m=(1500.0, 4000.0),
    jam_q=(1.0, 1.0),
    spoof_drift_mps=(0.3, 1.2),
    spoof_ramp_sec=(30.0, 90.0),
    spoof_cn0_dbhz=(40.0, 46.0),
    spoof_spread_db=(2.0, 3.5),
    spoof_hdop=(0.8, 1.3),
    spoof_noise_scale=(0.8, 1.2),
)
PRESETS: dict[str, ScenarioConfig] = {"in": IN_DISTRIBUTION, "ood": OUT_OF_DISTRIBUTION}


def uniform(rng: np.random.Generator, bounds: Range) -> float:
    return float(rng.uniform(bounds[0], bounds[1])) if bounds[1] > bounds[0] else bounds[0]


def sample_route(rng: np.random.Generator, config: ScenarioConfig, asset_id: str) -> Route:
    """A random polyline: 3-6 legs, each turning up to max_turn_deg from the last."""
    lat, lon = float(rng.uniform(25.0, 50.0)), float(rng.uniform(-120.0, -75.0))
    heading = float(rng.uniform(0.0, 360.0))
    legs = int(rng.integers(config.legs[0], config.legs[1] + 1))
    points = [Waypoint(lat, lon, uniform(rng, config.alt_m), 0.0)]
    for i in range(legs):
        heading = (heading + rng.uniform(-config.max_turn_deg, config.max_turn_deg)) % 360
        lat, lon = destination(lat, lon, heading, uniform(rng, config.leg_m))
        points.append(Waypoint(lat, lon, uniform(rng, config.alt_m), float(i + 1)))
    return Route(asset_id=asset_id, waypoints=tuple(points))


def sample_class(rng: np.random.Generator, config: ScenarioConfig) -> int:
    weights = np.asarray(config.class_weights, dtype=float)
    return int(rng.choice(len(CLASS_NAMES), p=weights / weights.sum()))


def sample_wind(rng: np.random.Generator, config: ScenarioConfig) -> Wind:
    return Wind.from_speed(uniform(rng, (0.0, config.wind_max_mps)), uniform(rng, (0.0, 360.0)))
