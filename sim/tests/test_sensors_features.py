"""Baseline hand features: finite, named, and they move the way the physics says."""

import numpy as np
import pytest

from sortie.sensors.channels import CHANNEL_INDEX, HDOP_RATIO_CLIP
from sortie.sensors.dataset import generate, window_index
from sortie.sensors.features import CN0_FEATURES, FEATURE_NAMES, hand_features
from sortie.sensors.scenario import JAMMED, NORMAL, SPOOFED

FLIGHTS = generate(9, seed=4)


def _windows_by_label() -> dict[int, np.ndarray]:
    groups: dict[int, list[np.ndarray]] = {NORMAL: [], JAMMED: [], SPOOFED: []}
    for flight in FLIGHTS:
        ends, labels, _ = window_index(flight.labels)
        for end, label in zip(ends, labels, strict=True):
            if label < NORMAL:
                continue  # undetermined: a spoofer below the alert limit
            groups[int(label)].append(flight.series[end - 99 : end + 1])
    return {k: np.stack(v) for k, v in groups.items() if v}


def test_feature_matrix_is_finite_and_named():
    windows = _windows_by_label()[NORMAL]
    features = hand_features(windows)
    assert features.shape == (len(windows), len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert set(CN0_FEATURES) <= set(FEATURE_NAMES)


def test_spoofing_raises_the_velocity_residual():
    groups = _windows_by_label()
    if SPOOFED not in groups:
        pytest.skip("no spoofed windows in this small sample")
    col = FEATURE_NAMES.index("vel_resid_avg")
    spoofed = hand_features(groups[SPOOFED])[:, col].mean()
    assert spoofed > hand_features(groups[NORMAL])[:, col].mean()


def test_window_without_any_fix_gets_finite_defaults():
    window = FLIGHTS[0].series[:100].copy()[None]
    window[:, :, CHANNEL_INDEX["gnss_valid"]] = 0.0
    features = hand_features(window)
    assert np.isfinite(features).all()
    assert features[0, FEATURE_NAMES.index("valid_frac")] == 0.0
    assert features[0, FEATURE_NAMES.index("hdop_ratio_avg")] == HDOP_RATIO_CLIP
    assert features[0, FEATURE_NAMES.index("imu_vel_resid_window")] == 0.0


def test_no_feature_reads_the_absolute_satellite_count_or_hdop():
    window = FLIGHTS[0].series[:100].copy()[None]
    shifted = window.copy()
    shifted[:, :, CHANNEL_INDEX["gnss_num_sats"]] += 30.0
    shifted[:, :, CHANNEL_INDEX["gnss_hdop"]] *= 0.4
    assert np.array_equal(hand_features(window), hand_features(shifted))


def test_window_imu_check_sees_a_velocity_change_with_no_matching_acceleration():
    window = np.zeros((1, 100, len(CHANNEL_INDEX)), dtype=np.float32)
    window[:, :, CHANNEL_INDEX["gnss_valid"]] = 1.0
    window[:, :, CHANNEL_INDEX["gnss_vel_n"]] = np.linspace(0.0, 3.0, 100)  # +3 m/s, IMU silent
    col = FEATURE_NAMES.index("imu_vel_resid_window")
    assert hand_features(window)[0, col] == pytest.approx(3.0 * 80 / 99, rel=0.02)
    window[:, :, CHANNEL_INDEX["imu_acc_n"]] = 3.0 / 9.9  # the IMU felt it: consistent
    assert hand_features(window)[0, col] < 0.05


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        hand_features(np.zeros((2, 10, 3)))
