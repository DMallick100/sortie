"""PX4 log selection and ULog -> channel mapping, using synthetic topic data (no network)."""

import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
from sortie.sensors.channels import CHANNELS, build_channels

from sortie_ml.px4 import fetch, ulog_map

ENTRY = {
    "log_id": "a",
    "mav_type": "Fixed Wing",
    "sys_hw": "PX4_FMU_V5",
    "duration_s": 600,
    "num_logged_errors": 0,
    "error_labels": [],
    "flight_modes": [3, 2],
    "ver_sw_release": "v1.14.0",
    "log_date": "2025-01-01",
    "download_url": "https://x/a.ulg",
}


def test_candidates_keep_only_real_fixed_wing_missions():
    others = [
        {**ENTRY, "log_id": "sitl", "sys_hw": "PX4_SITL"},
        {**ENTRY, "log_id": "quad", "mav_type": "Quadrotor"},
        {**ENTRY, "log_id": "short", "duration_s": 30},
        {**ENTRY, "log_id": "old", "ver_sw_release": "v1.8.0"},
        {**ENTRY, "log_id": "manual", "flight_modes": [0]},
    ]
    assert [e["log_id"] for e in fetch.candidates([ENTRY, *others])] == ["a"]


def test_index_reads_plain_and_gzipped_json(tmp_path):
    plain, packed = tmp_path / "i.json", tmp_path / "i.gz"
    plain.write_text(json.dumps([ENTRY]))
    packed.write_bytes(gzip.compress(json.dumps([ENTRY]).encode()))
    assert fetch.read_index(plain) == fetch.read_index(packed) == [ENTRY]
    plain.write_text("{}")
    with pytest.raises(ValueError):
        fetch.read_index(plain)


def test_only_https_is_requested_and_cli_limits_count(tmp_path):
    with pytest.raises(ValueError):
        fetch._request("http://example.com/x.ulg")
    with pytest.raises(SystemExit):
        fetch.main(["--index", str(tmp_path / "i"), "--out", str(tmp_path), "--max", "50"])


def test_fresh_set_shares_no_log_and_no_vehicle_with_the_excluded_logs():
    def entry(log_id: str, vehicle: str, duration: int = 600) -> dict:
        return {**ENTRY, "log_id": log_id, "vehicle_uuid": vehicle, "duration_s": duration}

    index = [
        entry("dev", "plane-a"),
        entry("same-plane", "plane-a", 700),
        entry("b1", "plane-b", 400),
        entry("b1-reupload", "plane-b", 400),
        entry("b2", "plane-b", 500),
        entry("b3", "plane-b", 550),
        entry("c1", "plane-c"),
    ]
    kept = fetch.fresh(index, index, {"dev"}, max_per_vehicle=2)
    assert [e["log_id"] for e in kept] == ["b1", "b2", "c1"]
    with pytest.raises(ValueError, match="missing"):
        fetch.fresh(index, index, {"not-in-index"}, max_per_vehicle=2)
    with pytest.raises(ValueError):
        fetch.fresh(index, index, set(), max_per_vehicle=0)


def _topics(seconds: float = 90.0) -> dict:
    """A level eastbound cruise at 18 m/s: attitude yaw 90 deg, 200 Hz IMU, 5 Hz GPS."""
    imu_t = np.arange(0, seconds, 0.005) * 1e6
    slow_t = np.arange(0, seconds, 0.2) * 1e6
    yaw = np.radians(90.0)
    q = {
        "q[0]": np.full(len(imu_t), np.cos(yaw / 2)),
        "q[1]": np.zeros(len(imu_t)),
        "q[2]": np.zeros(len(imu_t)),
        "q[3]": np.full(len(imu_t), np.sin(yaw / 2)),
    }
    imu = {
        "timestamp": imu_t,
        "accelerometer_m_s2[0]": np.full(len(imu_t), 0.5),
        "accelerometer_m_s2[1]": np.zeros(len(imu_t)),
        "accelerometer_m_s2[2]": np.full(len(imu_t), -9.81),
        "gyro_rad[0]": np.zeros(len(imu_t)),
        "gyro_rad[1]": np.zeros(len(imu_t)),
        "gyro_rad[2]": np.full(len(imu_t), 0.1),
    }
    east_deg = 18.0 * slow_t / 1e6 / (111_195.0 * np.cos(np.radians(40.0)))
    gps = {
        "timestamp": slow_t,
        "lat": np.full(len(slow_t), 40.0e7),
        "lon": (-87.0 + east_deg) * 1e7,
        "alt": np.full(len(slow_t), 300e3),
        "vel_n_m_s": np.zeros(len(slow_t)),
        "vel_e_m_s": np.full(len(slow_t), 18.0),
        "fix_type": np.full(len(slow_t), 3),
        "satellites_used": np.full(len(slow_t), 18),
        "hdop": np.full(len(slow_t), 0.7),
    }
    air = {"timestamp": slow_t, "true_airspeed_m_s": np.where(slow_t > 5e6, 18.0, 0.0)}
    baro = {"timestamp": slow_t, "baro_alt_meter": np.full(len(slow_t), 280.0)}
    return {
        "sensor_combined": imu,
        "vehicle_attitude": {"timestamp": imu_t, **q},
        "vehicle_gps_position": gps,
        "airspeed": air,
        "vehicle_air_data": baro,
    }


def test_mapping_rotates_imu_to_ned_and_keeps_only_cruise(monkeypatch):
    topics = _topics()
    fake = SimpleNamespace(
        data_list=[SimpleNamespace(name=k, data=v, multi_id=0) for k, v in topics.items()]
    )
    monkeypatch.setattr(ulog_map, "ULog", lambda *_a, **_k: fake)
    (raw,) = ulog_map.load_segments("fake.ulg")
    assert len(raw.fix) == pytest.approx((90.0 - 5.0) * 10, abs=3)  # first 5 s on the ground
    assert raw.acc_e.mean() == pytest.approx(0.5, abs=1e-6)  # forward accel points east
    assert raw.acc_d.mean() == pytest.approx(-9.81, abs=1e-6)
    assert raw.yaw_rate_dps.mean() == pytest.approx(np.degrees(0.1), rel=1e-6)
    assert raw.mag_heading_deg.mean() == pytest.approx(90.0, abs=1e-6)
    assert raw.fix.all() and raw.num_sats[0] == 18
    channels = build_channels(raw)
    resid = channels[:, CHANNELS.index("vel_resid_e")]
    assert np.abs(resid).max() < 1e-3  # GNSS agrees with airspeed along the heading
    assert np.abs(channels[5:-5, CHANNELS.index("gnss_dpos_e")] - 1.8).max() < 0.01
    assert channels[:, CHANNELS.index("gnss_valid")].all()
    assert channels[:, CHANNELS.index("gnss_sats_ratio")] == pytest.approx(1.0)


def test_receiver_garbage_in_a_log_is_masked_by_the_channel_builder(monkeypatch):
    topics = _topics()
    gps = topics["vehicle_gps_position"]
    bad = slice(200, 210)  # 2 s of garbage at 5 Hz, fix flag still 3D
    gps["hdop"][bad] = 99.99
    gps["lat"][bad] = 0.0
    gps["lon"][bad] = 0.0
    gps["satellites_used"][bad] = 0
    fake = SimpleNamespace(
        data_list=[SimpleNamespace(name=k, data=v, multi_id=0) for k, v in topics.items()]
    )
    monkeypatch.setattr(ulog_map, "ULog", lambda *_a, **_k: fake)
    (raw,) = ulog_map.load_segments("fake.ulg")
    assert raw.fix.all() and raw.hdop.max() > 99.0  # the mapping passes garbage through
    channels = build_channels(raw)
    valid = channels[:, CHANNELS.index("gnss_valid")]
    assert 0.9 < valid.mean() < 1.0
    assert np.abs(channels[:, CHANNELS.index("gnss_dpos_n")]).max() < 1.0
    assert channels[:, CHANNELS.index("gnss_hdop")].max() < 1.0
    assert np.abs(channels[:, CHANNELS.index("vel_resid_e")]).max() < 1e-3


def test_mapping_reports_missing_topics(monkeypatch):
    topics = _topics()
    del topics["airspeed"]
    fake = SimpleNamespace(
        data_list=[SimpleNamespace(name=k, data=v, multi_id=0) for k, v in topics.items()]
    )
    monkeypatch.setattr(ulog_map, "ULog", lambda *_a, **_k: fake)
    with pytest.raises(ulog_map.MappingError, match="airspeed"):
        ulog_map.load_segments("fake.ulg")
