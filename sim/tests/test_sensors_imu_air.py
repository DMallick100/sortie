"""IMU model: error statistics match the documented spec."""

import math

import numpy as np
import pytest
from sensor_fixtures import rng, straight_truth

from sortie.sensors.imu import ImuSpec, simulate_imu
from sortie.sensors.truth import GRAVITY_MPS2, SENSOR_RATE_HZ

QUIET_BIAS = ImuSpec(
    accel_bias_sigma=0.0,
    accel_bias_walk=0.0,
    gyro_bias_sigma_dps=0.0,
    gyro_bias_walk_dps=0.0,
    tilt_error_deg=0.0,
)


def test_accel_white_noise_matches_density_plus_vibration():
    truth = straight_truth(600.0)
    imu = simulate_imu(truth, QUIET_BIAS, rng(1))
    expected = math.hypot(
        QUIET_BIAS.accel_noise_density * math.sqrt(SENSOR_RATE_HZ), QUIET_BIAS.accel_vibration_sigma
    )
    assert (imu.acc_n - truth.acc_n).std() == pytest.approx(expected, rel=0.05)
    assert imu.acc_d.mean() == pytest.approx(-GRAVITY_MPS2, abs=0.02)


def test_gyro_bias_is_constant_offset_when_walk_is_off():
    spec = ImuSpec(
        gyro_bias_sigma_dps=0.5,
        gyro_bias_walk_dps=0.0,
        gyro_noise_density_dps=0.0,
        gyro_vibration_dps=0.0,
    )
    imu = simulate_imu(straight_truth(), spec, rng(2))
    assert np.ptp(imu.yaw_rate_dps) == pytest.approx(0.0, abs=1e-9)
    assert imu.yaw_rate_dps[0] != 0.0


def test_scaled_imu_multiplies_every_term_and_validates():
    assert ImuSpec().scaled(2.0).accel_vibration_sigma == pytest.approx(0.6)
    with pytest.raises(ValueError):
        ImuSpec().scaled(0.0)
    with pytest.raises(ValueError):
        ImuSpec(accel_noise_density=-1.0)


def test_attitude_error_leaks_gravity_into_the_horizontal_axes():
    truth = straight_truth(900.0)
    quiet = ImuSpec(**{k: 0.0 for k in vars(ImuSpec())} | {"tilt_error_deg": 1.0})
    imu = simulate_imu(truth, quiet, rng(5))
    expected = GRAVITY_MPS2 * math.sin(math.radians(1.0))  # 0.17 m/s^2 per degree
    assert (imu.acc_n - truth.acc_n).std() == pytest.approx(expected, rel=0.25)
    assert (imu.acc_d + GRAVITY_MPS2).std() == pytest.approx(0.0, abs=1e-9)
