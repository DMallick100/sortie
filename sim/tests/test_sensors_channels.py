"""Channel builder (shared with real logs) and the wind-estimate innovation."""

import numpy as np
import pytest

from sortie.sensors.channels import (
    CHANNEL_INDEX,
    CHANNELS,
    WIND_TAU_SEC,
    RawSensors,
    build_channels,
    wind_estimate,
)

N = 1200
DT = 0.1


def _raw(**overrides) -> RawSensors:
    """Flying east at 15 m/s air speed through a 3 m/s north wind, perfect sensors."""
    t = np.arange(N) * DT
    base = {
        "dt_sec": DT,
        "fix": np.ones(N, dtype=bool),
        "num_sats": np.full(N, 10.0),
        "cn0_mean": np.full(N, 44.0),
        "cn0_std": np.full(N, 3.0),
        "hdop": np.full(N, 1.0),
        "pos_n": 3.0 * t,
        "pos_e": 15.0 * t,
        "alt_gnss": np.full(N, 100.0),
        "vel_n": np.full(N, 3.0),
        "vel_e": np.full(N, 15.0),
        "acc_n": np.zeros(N),
        "acc_e": np.zeros(N),
        "acc_d": np.full(N, -9.8),
        "yaw_rate_dps": np.zeros(N),
        "mag_heading_deg": np.full(N, 90.0),
        "baro_alt": np.full(N, 100.0),
        "airspeed": np.full(N, 15.0),
    }
    return RawSensors(**{**base, **overrides})


def test_channel_matrix_shape_and_dtype():
    channels = build_channels(_raw())
    assert channels.shape == (N, len(CHANNELS)) and channels.dtype == np.float32


def test_position_deltas_and_wind_estimate_for_consistent_sensors():
    channels = build_channels(_raw())
    assert channels[5, CHANNEL_INDEX["gnss_dpos_e"]] == pytest.approx(1.5)
    assert channels[-1, CHANNEL_INDEX["wind_est_n"]] == pytest.approx(3.0, abs=1e-4)
    assert np.abs(channels[:, CHANNEL_INDEX["vel_resid_n"]]).max() < 1e-4


def test_velocity_jump_shows_in_the_residual_then_fades_into_the_wind_estimate():
    vel_n = np.where(np.arange(N) >= 600, 5.0, 3.0)  # +2 m/s north that air data doesn't see
    channels = build_channels(_raw(vel_n=vel_n))
    resid = channels[:, CHANNEL_INDEX["vel_resid_n"]]
    assert resid[600] == pytest.approx(2.0, abs=1e-3)
    one_tau_later = 600 + int(WIND_TAU_SEC / DT) - 1
    assert resid[one_tau_later] == pytest.approx(2.0 * np.exp(-1), abs=0.05)


def test_no_fix_zeroes_gnss_motion_and_freezes_the_wind_estimate():
    fix = np.ones(N, dtype=bool)
    fix[500:700] = False
    channels = build_channels(_raw(fix=fix, vel_n=np.where(fix, 3.0, 99.0)))
    gap = slice(500, 700)
    assert not channels[gap, CHANNEL_INDEX["gnss_vel_n"]].any()
    assert not channels[gap, CHANNEL_INDEX["gnss_dpos_e"]].any()
    assert channels[700, CHANNEL_INDEX["gnss_dpos_e"]] == 0.0  # first sample back has no delta
    assert channels[gap, CHANNEL_INDEX["wind_est_n"]] == pytest.approx(3.0, abs=1e-4)


def test_wind_estimate_stays_zero_until_the_first_fix():
    fix = np.array([False, False, True, True])
    wind_n, _, resid_n, _ = wind_estimate(fix, np.full(4, 2.0), np.zeros(4), DT)
    assert list(wind_n[:2]) == [0.0, 0.0] and wind_n[2] == 2.0 and resid_n[2] == 0.0


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        _raw(airspeed=np.ones(3))
    with pytest.raises(ValueError, match="dt_sec"):
        _raw(dt_sec=0.0)
    with pytest.raises(ValueError, match="NaN"):
        build_channels(_raw(baro_alt=np.full(N, np.nan)))
