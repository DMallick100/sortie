"""Consumer MEMS IMU (accelerometer + gyro), reported at the 10 Hz feature rate.

Error model per axis: white noise + a turn-on bias + a bias random walk + airframe vibration.
The real sensor samples at ~1 kHz and the autopilot averages it; averaging white noise with
density N (unit/sqrt(Hz)) down to 10 Hz leaves sigma = N * sqrt(10 Hz) per sample, which is
what we draw directly.

Numbers (typical datasheet values for InvenSense ICM-20602 / MPU-6000-class parts flown on
PX4 autopilots; vibration is an assumption for a small electric airframe after filtering):
  accel noise density ~200 ug/sqrt(Hz) = 0.002 m/s^2/sqrt(Hz)
  gyro noise density  ~0.005 deg/s/sqrt(Hz)
  residual turn-on bias after calibration: 0.05 m/s^2, 0.1 deg/s
Accelerations are given in the level north/east/down frame (as an attitude estimator would
rotate them); bias and vibration live in the body frame and turn with the heading.
The attitude estimate itself is off by a fraction of a degree, which leaks gravity into the
horizontal axes: g * sin(tilt error), 0.17 m/s^2 per degree. The tilt error is a slow
Gauss-Markov process (TILT_TAU_SEC); 0.3 deg RMS is an assumption for a small EKF in cruise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from sortie.sensors.noise import gauss_markov, random_walk, white
from sortie.sensors.truth import GRAVITY_MPS2, SENSOR_DT_SEC, SENSOR_RATE_HZ, TruthTrack

TILT_TAU_SEC = 8.0


@dataclass(frozen=True)
class ImuSpec:
    accel_noise_density: float = 0.002  # m/s^2 / sqrt(Hz)
    accel_bias_sigma: float = 0.05  # m/s^2
    accel_bias_walk: float = 0.0005  # m/s^2 / sqrt(s)
    accel_vibration_sigma: float = 0.3  # m/s^2 per 10 Hz sample
    gyro_noise_density_dps: float = 0.005  # deg/s / sqrt(Hz)
    gyro_bias_sigma_dps: float = 0.1
    gyro_bias_walk_dps: float = 0.002  # deg/s / sqrt(s)
    gyro_vibration_dps: float = 0.2
    tilt_error_deg: float = 0.3  # attitude-estimate error, leaks gravity into acc_n / acc_e

    def __post_init__(self) -> None:
        if any(v < 0 for v in vars(self).values()):
            raise ValueError("IMU error terms can't be negative")

    def scaled(self, factor: float) -> ImuSpec:
        """A noisier (factor > 1) or cleaner IMU grade: every error term times `factor`."""
        if factor <= 0:
            raise ValueError("factor must be positive")
        return replace(self, **{k: v * factor for k, v in vars(self).items()})


@dataclass(frozen=True, eq=False)
class ImuReadings:
    acc_n: np.ndarray  # specific force, level frame, m/s^2
    acc_e: np.ndarray
    acc_d: np.ndarray  # about -9.81 in level flight (specific force, not acceleration)
    yaw_rate_dps: np.ndarray


def simulate_imu(truth: TruthTrack, spec: ImuSpec, rng: np.random.Generator) -> ImuReadings:
    n = truth.n
    root_rate = math.sqrt(SENSOR_RATE_HZ)
    fwd, right, down = (_accel_error(spec, rng, n, root_rate) for _ in range(3))
    heading = np.radians(truth.heading_deg)
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    gyro_error = (
        random_walk(
            rng, rng.normal(0, spec.gyro_bias_sigma_dps), spec.gyro_bias_walk_dps, SENSOR_DT_SEC, n
        )
        + white(rng, spec.gyro_noise_density_dps * root_rate, n)
        + white(rng, spec.gyro_vibration_dps, n)
    )
    leak_n, leak_e = (
        GRAVITY_MPS2
        * np.sin(np.radians(gauss_markov(rng, spec.tilt_error_deg, TILT_TAU_SEC, SENSOR_DT_SEC, n)))
        for _ in range(2)
    )
    return ImuReadings(
        acc_n=truth.acc_n + fwd * cos_h - right * sin_h + leak_n,
        acc_e=truth.acc_e + fwd * sin_h + right * cos_h + leak_e,
        acc_d=truth.acc_d - GRAVITY_MPS2 + down,
        yaw_rate_dps=truth.yaw_rate_dps + gyro_error,
    )


def _accel_error(spec: ImuSpec, rng: np.random.Generator, n: int, root_rate: float) -> np.ndarray:
    bias = random_walk(
        rng, rng.normal(0, spec.accel_bias_sigma), spec.accel_bias_walk, SENSOR_DT_SEC, n
    )
    return (
        bias
        + white(rng, spec.accel_noise_density * root_rate, n)
        + white(rng, spec.accel_vibration_sigma, n)
    )
