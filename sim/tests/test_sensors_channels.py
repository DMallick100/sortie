"""Channel builder (shared with real logs) and the wind-estimate innovation."""

import numpy as np
import pytest

from sortie.sensors.channels import (
    CHANNEL_INDEX,
    CHANNELS,
    HDOP_RATIO_CLIP,
    VALID_GUARD_SAMPLES,
    WIND_TAU_SEC,
    RawSensors,
    build_channels,
    gnss_validity,
    slow_baseline,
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
        "cn0_gap": np.zeros(N),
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
    back = 700 + VALID_GUARD_SAMPLES
    assert channels[back, CHANNEL_INDEX["gnss_dpos_e"]] == 0.0  # first sample back has no delta
    assert channels[back + 1, CHANNEL_INDEX["gnss_dpos_e"]] == pytest.approx(1.5)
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


def _col(channels: np.ndarray, name: str) -> np.ndarray:
    return channels[:, CHANNEL_INDEX[name]]


def test_hdop_spike_with_the_fix_flag_still_3d_is_masked_with_a_guard_band():
    hdop = np.full(N, 0.5)
    hdop[300:310] = 99.99  # the receiver's "no geometry" sentinel; fix flag untouched
    raw = _raw(hdop=hdop)
    valid = gnss_validity(raw)
    bad = slice(300 - VALID_GUARD_SAMPLES, 310 + VALID_GUARD_SAMPLES)
    assert not valid[bad].any() and valid[: bad.start].all() and valid[bad.stop :].all()
    channels = build_channels(raw)
    assert not _col(channels, "gnss_valid")[bad].any()
    assert not _col(channels, "gnss_hdop")[bad].any()  # the sentinel never reaches a model
    assert _col(channels, "gnss_hdop_ratio").max() == pytest.approx(1.0)
    assert _col(channels, "wind_est_n")[305] == pytest.approx(3.0, abs=1e-4)  # frozen


def test_impossible_position_jump_and_zero_satellites_are_invalid():
    pos_n = 3.0 * np.arange(N) * DT
    pos_n[400:405] -= 5.0e6  # latitude 0 for half a second
    sats = np.full(N, 30.0)
    sats[800] = 0.0
    valid = gnss_validity(_raw(pos_n=pos_n, num_sats=sats))
    assert not valid[398:407].any() and not valid[800]
    channels = build_channels(_raw(pos_n=pos_n, num_sats=sats))
    assert np.abs(_col(channels, "gnss_dpos_n")).max() < 1.0


def test_nan_in_gnss_output_is_masked_not_propagated():
    vel_n = np.full(N, 3.0)
    vel_n[100] = np.nan
    channels = build_channels(_raw(vel_n=vel_n))
    assert np.isfinite(channels).all() and _col(channels, "gnss_valid")[100] == 0.0


def test_ratio_channels_do_not_depend_on_the_absolute_satellite_count():
    def with_sky(sats: float, hdop: float) -> np.ndarray:
        count = np.full(N, sats)
        count[600:] = sats * 0.5  # half the sky lost
        dop = np.full(N, hdop)
        dop[600:] = hdop * 2.0
        return build_channels(_raw(num_sats=count, hdop=dop))

    gps_only, multi = with_sky(10.0, 1.0), with_sky(40.0, 0.45)
    for name in ("gnss_sats_ratio", "gnss_hdop_ratio"):
        assert _col(gps_only, name) == pytest.approx(_col(multi, name), abs=1e-5)
    assert _col(multi, "gnss_sats_ratio")[0] == pytest.approx(1.0)
    assert _col(multi, "gnss_sats_ratio")[601] == pytest.approx(0.5, abs=0.01)
    assert _col(multi, "gnss_hdop_ratio")[601] == pytest.approx(2.0, abs=0.01)
    assert _col(multi, "gnss_num_sats")[0] == 40.0  # the diagnostic channel keeps the count


def test_hdop_ratio_is_clipped_and_cn0_delta_is_relative_to_the_baseline():
    hdop = np.full(N, 0.5)
    hdop[600:] = 9.0
    cn0 = np.full(N, 44.0)
    cn0[600:] = 38.0
    channels = build_channels(_raw(hdop=hdop, cn0_mean=cn0))
    assert _col(channels, "gnss_hdop_ratio").max() == HDOP_RATIO_CLIP
    assert _col(channels, "gnss_cn0_delta")[600] == pytest.approx(-6.0, abs=0.01)
    assert _col(channels, "gnss_cn0_delta")[0] == 0.0


def test_slow_baseline_ignores_invalid_samples():
    values = np.array([10.0, 99.0, 10.0, 10.0])
    valid = np.array([True, False, True, True])
    assert slow_baseline(values, valid, DT) == pytest.approx(np.full(4, 10.0))
    assert not slow_baseline(values, np.zeros(4, dtype=bool), DT).any()


def test_hdop_zero_means_not_reported_and_keeps_gnss_valid():
    """Found on a fresh real log: a receiver driver that leaves HDOP at 0 for the whole flight."""
    channels = build_channels(_raw(hdop=np.zeros(N)))
    assert _col(channels, "gnss_valid").all()
    assert _col(channels, "gnss_hdop_ratio") == pytest.approx(1.0)
    assert _col(channels, "gnss_dpos_e")[5] == pytest.approx(1.5)
    hdop = np.full(N, 0.5)
    hdop[300:400] = 0.0  # the field drops out for 10 s: the baseline must not be dragged to 0
    partial = build_channels(_raw(hdop=hdop))
    assert _col(partial, "gnss_valid").all()
    assert _col(partial, "gnss_hdop_ratio") == pytest.approx(1.0)
    assert not gnss_validity(_raw(hdop=np.full(N, -1.0))).any()
