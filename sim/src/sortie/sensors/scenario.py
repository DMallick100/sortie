"""How random the generated world is: mission geometry, sensors, air, and attacks.

`IN_DISTRIBUTION` is what the detector trains on. Round 2 widens it on purpose (domain
randomization): receiver class and quality, IMU grade, air-data calibration, turbulence and
wind changes, and attackers from crude to careful, so that no single absolute value (satellite
count, C/N0 level, HDOP) identifies an attack. The air-data and GNSS noise ranges were
calibrated against five real PX4 logs (docs/nav-detector.md, "Round 2").

`OUT_OF_DISTRIBUTION` then shifts every knob beyond that range (faster aircraft, a cheaper
IMU, rougher air, a weaker sky, narrowband jammers from farther away, and a slower spoofer
that always imitates natural C/N0), so the OOD score says how much of the in-distribution
score was memorised parameter ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sortie.disturbance import Wind
from sortie.domain import Route, Waypoint
from sortie.geo import destination
from sortie.sensors.constellations import RECEIVER_CLASS_NAMES

NORMAL, JAMMED, SPOOFED = 0, 1, 2
CLASS_NAMES: tuple[str, ...] = ("normal", "jammed", "spoofed")
# A sample label outside the three classes: a spoofer holds satellites but has not yet pulled
# the reported position past the alert limit (attacks.SPOOF_ALERT_LIMIT_M). Such samples are
# neither "normal" nor yet an attack worth an alarm, so training and window scoring skip them.
UNDETERMINED = -1
Range = tuple[float, float]
WEIGHT_FIELDS: tuple[str, ...] = ("class_weights", "receiver_weights")
PROBABILITY_FIELDS: tuple[str, ...] = (
    "hdop_step_prob",
    "gnss_5hz_prob",
    "glitch_prob",
    "spoof_gps_only_prob",
    "spoof_loud_prob",
)


@dataclass(frozen=True)
class ScenarioConfig:
    class_weights: tuple[float, float, float] = (0.4, 0.3, 0.3)
    # mission
    legs: tuple[int, int] = (3, 6)
    leg_m: Range = (200.0, 1200.0)
    max_turn_deg: float = 120.0
    alt_m: Range = (60.0, 150.0)
    speed_mps: Range = (12.0, 24.0)
    wind_max_mps: float = 10.0
    # GNSS receiver (weights follow constellations.RECEIVER_CLASS_NAMES)
    receiver_weights: tuple[float, float, float] = (0.25, 0.2, 0.55)
    sky_cn0_dbhz: Range = (40.0, 47.0)  # mean C/N0 of the real sky for this flight
    hdop_geometry: Range = (0.85, 1.2)
    hdop_step_prob: float = 0.4  # receivers that report HDOP in 0.1 steps
    gnss_5hz_prob: float = 0.5
    flicker_frac: Range = (0.0, 0.25)
    flicker_dwell_sec: Range = (2.0, 30.0)
    masking_per_min: Range = (0.2, 1.5)
    pos_corr_sigma_m: Range = (0.3, 2.0)
    pos_white_sigma_m: Range = (0.005, 0.04)
    gnss_vel_sigma_mps: Range = (0.02, 0.1)
    gnss_pos_latency_sec: Range = (0.0, 0.2)
    gnss_vel_extra_latency_sec: Range = (0.0, 0.25)  # velocity is older than position by this
    late_sat_frac: Range = (0.0, 0.2)  # share of the sky acquired only after the flight starts
    glitch_prob: float = 0.4  # share of flights whose receiver hiccups at all
    glitch_per_min: Range = (0.1, 0.6)
    # IMU
    imu_grade: Range = (0.5, 2.0)  # multiplies every IMU error term
    # air data
    airspeed_scale_error_max: Range = (0.04, 0.18)
    airspeed_offset_max_mps: Range = (0.2, 1.0)
    airspeed_noise_mps: Range = (0.15, 0.6)
    heading_bias_max_deg: Range = (2.0, 12.0)
    heading_wander_deg: Range = (1.0, 9.0)
    trim_sideslip_max_deg: Range = (1.0, 4.0)
    baro_noise_m: Range = (0.08, 0.35)
    # air mass
    wind_slow_sigma_mps: Range = (0.3, 2.2)
    turbulence_sigma_mps: Range = (0.4, 2.2)
    turbulence_length_m: Range = (150.0, 500.0)
    fronts_per_min: Range = (0.0, 0.6)
    front_step_mps: Range = (1.0, 5.0)
    # attacks
    onset_frac: Range = (0.15, 0.6)  # attack starts this far into the flight
    jam_eirp_dbw: Range = (-60.0, -15.0)
    jam_standoff_m: Range = (0.0, 2500.0)
    jam_q: Range = (1.5, 2.5)
    spoof_drift_mps: Range = (0.8, 5.0)
    spoof_ramp_sec: Range = (5.0, 40.0)
    spoof_gps_only_prob: float = 0.5  # the rest counterfeit every constellation
    spoof_loud_prob: float = 0.35  # crude spoofers: strong, uniform C/N0
    spoof_loud_offset_db: Range = (3.0, 8.0)
    spoof_loud_spread_db: Range = (0.3, 1.5)
    spoof_matched_offset_db: Range = (-2.0, 2.0)  # careful spoofers: C/N0 looks normal
    spoof_matched_spread_db: Range = (2.0, 4.0)
    spoof_sats_dropped: tuple[int, int] = (0, 3)
    spoof_noise_scale: Range = (0.2, 1.2)

    def __post_init__(self) -> None:
        for name in WEIGHT_FIELDS:
            weights = np.asarray(getattr(self, name))
            if np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError(f"{name} must be non-negative and not all zero")
        if len(self.receiver_weights) != len(RECEIVER_CLASS_NAMES):
            raise ValueError("receiver_weights needs one weight per receiver class")
        for name in PROBABILITY_FIELDS:
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        for name, value in vars(self).items():
            if isinstance(value, tuple) and name not in WEIGHT_FIELDS and value[0] > value[1]:
                raise ValueError(f"{name}: range low must be <= high, got {value}")


IN_DISTRIBUTION = ScenarioConfig()
OUT_OF_DISTRIBUTION = replace(
    IN_DISTRIBUTION,
    speed_mps=(22.0, 28.0),
    imu_grade=(2.0, 3.0),
    sky_cn0_dbhz=(37.0, 41.0),
    airspeed_scale_error_max=(0.18, 0.24),
    heading_wander_deg=(9.0, 12.0),
    wind_slow_sigma_mps=(2.2, 3.0),
    turbulence_sigma_mps=(2.2, 3.0),
    jam_eirp_dbw=(-35.0, 0.0),
    jam_standoff_m=(2500.0, 5000.0),
    jam_q=(1.0, 1.2),
    spoof_drift_mps=(0.3, 0.8),
    spoof_ramp_sec=(40.0, 90.0),
    spoof_loud_prob=0.0,
    spoof_matched_offset_db=(-1.0, 1.0),
    spoof_matched_spread_db=(2.5, 3.5),
    spoof_sats_dropped=(0, 1),
    spoof_noise_scale=(0.9, 1.2),
)
# Ablations: the in-distribution world with ONE round-2 ingredient taken back out, to see
# which ingredient the real-log false-alarm rate depends on (docs/nav-detector.md, Round 2).
ABLATIONS: dict[str, ScenarioConfig] = {
    # every receiver is a GPS-only unit, as in milestone 1
    "abl_gps_only": replace(IN_DISTRIBUTION, receiver_weights=(1.0, 0.0, 0.0)),
    # milestone-1-like air data: well-calibrated pitot, steady wind, mild gusts, no heading wander
    "abl_clean_air": replace(
        IN_DISTRIBUTION,
        airspeed_scale_error_max=(0.0, 0.03),
        airspeed_offset_max_mps=(0.0, 0.0),
        airspeed_noise_mps=(0.3, 0.3),
        heading_bias_max_deg=(5.0, 5.0),
        heading_wander_deg=(0.0, 0.0),
        trim_sideslip_max_deg=(0.0, 0.0),
        wind_slow_sigma_mps=(0.0, 0.0),
        turbulence_sigma_mps=(0.2, 0.8),
        fronts_per_min=(0.0, 0.0),
    ),
    # the receiver never hiccups
    "abl_no_glitch": replace(IN_DISTRIBUTION, glitch_prob=0.0),
}
PRESETS: dict[str, ScenarioConfig] = {
    "in": IN_DISTRIBUTION,
    "ood": OUT_OF_DISTRIBUTION,
    **ABLATIONS,
}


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
