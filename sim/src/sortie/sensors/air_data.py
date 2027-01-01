"""Magnetometer heading, barometric altitude and airspeed: the GNSS-independent sensors.

These are what make spoofing detectable at all: a spoofer can move the GNSS answer, but it
can't move the air the drone flies through or the Earth's magnetic field. They are also far
from perfect, and round 2 models why (the numbers are ranges in scenario.py, calibrated
against real PX4 logs; see docs/nav-detector.md):

Air-relative velocity = true ground velocity - (constant wind + wind_field). From it:
- The NOSE follows the slowly changing part of the air vector (an aircraft weathervanes),
  offset by a trim sideslip and by a skid proportional to yaw rate in turns.
- SIDESLIP is the angle between the instantaneous air vector (with turbulence) and the nose.
- ANGLE OF ATTACK is a trim value that grows with the load factor in a turn, 1 / cos(bank),
  tan(bank) = V * yaw_rate / g (coordinated turn).
- The pitot tube points along the nose, so it reads V * cos(sideslip) * cos(angle of attack),
  where V includes the vertical speed, then a calibration scale error, an offset, and noise.
- The heading sensor reads the nose direction plus a constant (hard-iron / mounting) error, a
  slowly wandering error (an EKF yaw estimate drifts by degrees) and noise.
- Barometer: noise + a slow linear drift (weather: ~1 hPa per few hours is ~8 m per 3 h).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sortie.sensors.noise import gauss_markov, white
from sortie.sensors.truth import GRAVITY_MPS2, SENSOR_DT_SEC, TruthTrack
from sortie.sensors.wind_field import WindField

MAX_BANK_RAD = np.radians(60.0)


@dataclass(frozen=True)
class AirDataSpec:
    mag_noise_deg: float = 1.5
    mag_hard_iron_max_deg: float = 5.0
    heading_wander_deg: float = 2.0
    heading_wander_tau_sec: float = 30.0
    baro_noise_m: float = 0.3
    baro_drift_max_mps: float = 0.005
    airspeed_noise_mps: float = 0.3
    airspeed_scale_error_max: float = 0.05
    airspeed_offset_max_mps: float = 0.5
    trim_sideslip_max_deg: float = 2.0
    turn_skid_max_sec: float = 0.15  # degrees of sideslip per deg/s of yaw rate
    trim_aoa_deg: tuple[float, float] = (2.0, 6.0)

    def __post_init__(self) -> None:
        scalars = [v for v in vars(self).values() if not isinstance(v, tuple)]
        if any(v < 0 for v in scalars) or self.heading_wander_tau_sec == 0:
            raise ValueError("air-data error terms must be non-negative (tau positive)")
        if not 0 <= self.trim_aoa_deg[0] <= self.trim_aoa_deg[1]:
            raise ValueError("trim_aoa_deg must be an ordered non-negative range")


@dataclass(frozen=True, eq=False)
class AirDataReadings:
    mag_heading_deg: np.ndarray
    baro_alt_m: np.ndarray
    airspeed_mps: np.ndarray
    sideslip_deg: np.ndarray  # truth, for tests and analysis; not a sensor output


def simulate_air_data(
    truth: TruthTrack, spec: AirDataSpec, field: WindField, rng: np.random.Generator
) -> AirDataReadings:
    n = truth.n
    nose_deg, sideslip_deg, air_speed = _air_vector(truth, spec, field, rng)
    hard_iron = rng.uniform(-spec.mag_hard_iron_max_deg, spec.mag_hard_iron_max_deg)
    wander = gauss_markov(
        rng, spec.heading_wander_deg, spec.heading_wander_tau_sec, SENSOR_DT_SEC, n
    )
    heading = np.mod(nose_deg + hard_iron + wander + white(rng, spec.mag_noise_deg, n), 360.0)
    drift = rng.uniform(-spec.baro_drift_max_mps, spec.baro_drift_max_mps)
    baro = truth.alt_m + drift * truth.t_sec + white(rng, spec.baro_noise_m, n)
    scale = 1.0 + rng.uniform(-spec.airspeed_scale_error_max, spec.airspeed_scale_error_max)
    offset = rng.uniform(-spec.airspeed_offset_max_mps, spec.airspeed_offset_max_mps)
    along_nose = air_speed * np.cos(np.radians(sideslip_deg)) * _aoa_factor(truth, spec, rng)
    airspeed = along_nose * scale + offset + white(rng, spec.airspeed_noise_mps, n)
    return AirDataReadings(
        mag_heading_deg=heading,
        baro_alt_m=baro,
        airspeed_mps=np.maximum(airspeed, 0.0),
        sideslip_deg=sideslip_deg,
    )


def _air_vector(
    truth: TruthTrack, spec: AirDataSpec, field: WindField, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(nose direction deg, sideslip deg, total air-relative speed) per sample."""
    slow_n = truth.vel_n - truth.wind.north_mps - field.slow_n
    slow_e = truth.vel_e - truth.wind.east_mps - field.slow_e
    air_n, air_e = slow_n - field.gust_n, slow_e - field.gust_e
    trim = rng.uniform(-spec.trim_sideslip_max_deg, spec.trim_sideslip_max_deg)
    skid = rng.uniform(-spec.turn_skid_max_sec, spec.turn_skid_max_sec) * truth.yaw_rate_dps
    nose_deg = np.degrees(np.arctan2(slow_e, slow_n)) + trim + skid
    air_dir_deg = np.degrees(np.arctan2(air_e, air_n))
    sideslip = np.mod(air_dir_deg - nose_deg + 180.0, 360.0) - 180.0
    speed = np.sqrt(air_n**2 + air_e**2 + truth.vel_d**2)
    return nose_deg, sideslip, speed


def _aoa_factor(truth: TruthTrack, spec: AirDataSpec, rng: np.random.Generator) -> np.ndarray:
    """cos(angle of attack): trim angle of attack times the load factor of the turn."""
    trim = np.radians(rng.uniform(*spec.trim_aoa_deg))
    turn_accel = truth.airspeed_mps * np.radians(np.abs(truth.yaw_rate_dps))
    bank = np.minimum(np.arctan(turn_accel / GRAVITY_MPS2), MAX_BANK_RAD)
    return np.cos(trim / np.cos(bank))
