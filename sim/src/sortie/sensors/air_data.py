"""Magnetometer heading, barometric altitude and airspeed: the GNSS-independent sensors.

These are what make spoofing detectable at all: a spoofer can move the GNSS answer, but it
can't move the air the drone flies through or the Earth's magnetic field.

Assumptions (typical small-UAS values, chosen as round numbers, not from one datasheet):
- Magnetometer heading: 1.5 deg noise plus a constant hard-iron residual of up to +/-5 deg
  left after calibration (motor currents and steel near the sensor).
- Barometer: 0.3 m noise (MS5611-class at 10 Hz) and a slow linear drift of up to 5 mm/s
  (weather: about 1 hPa per few hours is ~8 m per 3 h).
- Airspeed (pitot): 0.3 m/s noise, a calibration scale error up to +/-3 %, and gusts.
  Sortie's wind is constant, so gusts are first-order Gauss-Markov noise on the measured
  airspeed (sigma ~0.5 m/s, 3 s correlation): in a gust the airspeed changes before the
  ground track does. Real gusts also push the ground track and come from the side, which this
  does not capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sortie.sensors.noise import gauss_markov, white
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack


@dataclass(frozen=True)
class AirDataSpec:
    mag_noise_deg: float = 1.5
    mag_hard_iron_max_deg: float = 5.0
    baro_noise_m: float = 0.3
    baro_drift_max_mps: float = 0.005
    airspeed_noise_mps: float = 0.3
    airspeed_scale_error_max: float = 0.03
    turbulence_sigma_mps: float = 0.5
    turbulence_tau_sec: float = 3.0

    def __post_init__(self) -> None:
        if any(v < 0 for v in vars(self).values()) or self.turbulence_tau_sec == 0:
            raise ValueError("air-data error terms must be non-negative (tau positive)")


@dataclass(frozen=True, eq=False)
class AirDataReadings:
    mag_heading_deg: np.ndarray
    baro_alt_m: np.ndarray
    airspeed_mps: np.ndarray


def simulate_air_data(
    truth: TruthTrack, spec: AirDataSpec, rng: np.random.Generator
) -> AirDataReadings:
    n = truth.n
    hard_iron = rng.uniform(-spec.mag_hard_iron_max_deg, spec.mag_hard_iron_max_deg)
    heading = np.mod(truth.heading_deg + hard_iron + white(rng, spec.mag_noise_deg, n), 360.0)
    drift = rng.uniform(-spec.baro_drift_max_mps, spec.baro_drift_max_mps)
    baro = truth.alt_m + drift * truth.t_sec + white(rng, spec.baro_noise_m, n)
    scale = 1.0 + rng.uniform(-spec.airspeed_scale_error_max, spec.airspeed_scale_error_max)
    gusts = gauss_markov(rng, spec.turbulence_sigma_mps, spec.turbulence_tau_sec, SENSOR_DT_SEC, n)
    airspeed = truth.airspeed_mps * scale + gusts + white(rng, spec.airspeed_noise_mps, n)
    return AirDataReadings(
        mag_heading_deg=heading,
        baro_alt_m=baro,
        airspeed_mps=np.maximum(airspeed, 0.0),
    )
