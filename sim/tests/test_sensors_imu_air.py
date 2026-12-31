"""IMU and air-data models: error statistics match the documented spec."""

import math

import numpy as np
import pytest
from sensor_fixtures import SPEED_MPS, rng, straight_truth

from sortie.sensors.air_data import AirDataSpec, simulate_air_data
from sortie.sensors.imu import ImuSpec, simulate_imu
from sortie.sensors.truth import GRAVITY_MPS2, SENSOR_RATE_HZ

QUIET_BIAS = ImuSpec(
    accel_bias_sigma=0.0, accel_bias_walk=0.0, gyro_bias_sigma_dps=0.0, gyro_bias_walk_dps=0.0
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


def test_air_data_noise_offsets_and_drift_stay_in_spec():
    truth = straight_truth(600.0)
    air = simulate_air_data(truth, AirDataSpec(), rng(3))
    heading_error = air.mag_heading_deg - 90.0
    assert abs(heading_error.mean()) <= AirDataSpec().mag_hard_iron_max_deg + 0.2
    assert heading_error.std() == pytest.approx(AirDataSpec().mag_noise_deg, rel=0.05)
    assert abs(air.airspeed_mps.mean() - SPEED_MPS) < SPEED_MPS * 0.03 + 0.2
    baro_drift = air.baro_alt_m[-100:].mean() - air.baro_alt_m[:100].mean()
    assert abs(baro_drift) <= AirDataSpec().baro_drift_max_mps * 600 + 0.2


def test_air_data_spec_rejects_negative_terms():
    with pytest.raises(ValueError):
        AirDataSpec(baro_noise_m=-0.1)
