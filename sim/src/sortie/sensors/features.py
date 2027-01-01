"""Hand-made window features for the classic baseline (gradient boosting / logistic regression).

Each feature is a check a navigation engineer would write by hand:
- C/N0 level, trend, satellite-to-satellite spread and GPS-vs-other-constellation gap (jamming
  lowers C/N0; a crude spoofer's signals are strong and uniform),
- satellite count and HDOP RELATIVE to the flight's own baseline, and GNSS validity, so the
  same feature means the same thing on a GPS-only and a four-constellation receiver,
- GNSS velocity vs air data + wind estimate (the residual channels),
- GNSS velocity change vs integrated IMU acceleration, over 1 s blocks and over the whole
  window (a drag-off changes the GNSS velocity with no matching acceleration),
- GNSS position change vs GNSS velocity (position innovation),
- GNSS altitude change vs barometric altitude change.
Input: windows [W, T, C] in CHANNELS order. Output: [W, len(FEATURE_NAMES)] float32.
"""

from __future__ import annotations

import numpy as np

from sortie.sensors.channels import CHANNEL_INDEX, HDOP_RATIO_CLIP
from sortie.sensors.truth import SENSOR_DT_SEC

EDGE_SAMPLES = 20  # "start" and "end" of a window = its first / last 2 s
BLOCK_SAMPLES = 10  # 1 s blocks for the IMU and position-innovation checks

FEATURE_NAMES: tuple[str, ...] = (
    "cn0_avg",
    "cn0_min",
    "cn0_drop",
    "cn0_spread_avg",
    "cn0_time_std",
    "cn0_delta_min",
    "cn0_gap_avg",
    "cn0_gap_std",
    "sats_ratio_avg",
    "sats_ratio_min",
    "sats_ratio_drop",
    "valid_frac",
    "hdop_ratio_avg",
    "hdop_ratio_max",
    "hdop_ratio_std",
    "vel_resid_avg",
    "vel_resid_max",
    "vel_resid_end",
    "wind_est_change",
    "imu_accel_resid",
    "imu_vel_resid_window",
    "pos_vel_resid",
    "pos_step_max",
    "alt_vs_baro",
)
CN0_FEATURES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n.startswith("cn0_"))


def hand_features(windows: np.ndarray) -> np.ndarray:
    if windows.ndim != 3 or windows.shape[1] < 2 * EDGE_SAMPLES:
        raise ValueError(f"expected [W, T>={2 * EDGE_SAMPLES}, C] windows, got {windows.shape}")
    x = windows.astype(np.float64)
    fix = _ch(x, "gnss_valid") > 0.5
    columns = {**_signal_features(x, fix), **_consistency_features(x, fix)}
    columns["valid_frac"] = fix.mean(axis=1)
    hdop = np.where(fix, _ch(x, "gnss_hdop_ratio"), np.nan)
    columns["hdop_ratio_avg"] = _nan_stat(np.nanmean, hdop)
    columns["hdop_ratio_max"] = _nan_stat(np.nanmax, hdop)
    columns["hdop_ratio_std"] = _nan_stat(np.nanstd, hdop, empty=0.0)
    return np.stack([columns[name] for name in FEATURE_NAMES], axis=1).astype(np.float32)


def _signal_features(x: np.ndarray, fix: np.ndarray) -> dict[str, np.ndarray]:
    cn0, sats = _ch(x, "gnss_cn0_mean"), _ch(x, "gnss_sats_ratio")
    gap = np.where(fix, _ch(x, "gnss_cn0_gap"), np.nan)
    return {
        "cn0_avg": cn0.mean(axis=1),
        "cn0_min": cn0.min(axis=1),
        "cn0_drop": _head(cn0) - _tail(cn0),
        "cn0_spread_avg": _ch(x, "gnss_cn0_std").mean(axis=1),
        "cn0_time_std": cn0.std(axis=1),
        "cn0_delta_min": _ch(x, "gnss_cn0_delta").min(axis=1),
        "cn0_gap_avg": _nan_stat(np.nanmean, gap, empty=0.0),
        "cn0_gap_std": _nan_stat(np.nanstd, gap, empty=0.0),
        "sats_ratio_avg": sats.mean(axis=1),
        "sats_ratio_min": sats.min(axis=1),
        "sats_ratio_drop": sats.max(axis=1) - _tail(sats),
    }


def _consistency_features(x: np.ndarray, fix: np.ndarray) -> dict[str, np.ndarray]:
    resid = np.hypot(_ch(x, "vel_resid_n"), _ch(x, "vel_resid_e"))
    wind_n, wind_e = _ch(x, "wind_est_n"), _ch(x, "wind_est_e")
    step = np.hypot(_ch(x, "gnss_dpos_n"), _ch(x, "gnss_dpos_e"))
    speed = np.hypot(_ch(x, "gnss_vel_n"), _ch(x, "gnss_vel_e"))
    alt_gap = (_ch(x, "gnss_dalt") - _ch(x, "baro_dalt")) * fix
    return {
        "vel_resid_avg": _masked_mean(resid, fix),
        "vel_resid_max": np.where(fix, resid, 0.0).max(axis=1),
        "vel_resid_end": _tail(resid),
        "wind_est_change": np.hypot(wind_n[:, -1] - wind_n[:, 0], wind_e[:, -1] - wind_e[:, 0]),
        "imu_accel_resid": _imu_resid(x, fix),
        "imu_vel_resid_window": _imu_window_resid(x, fix),
        "pos_vel_resid": _pos_vel_resid(x, fix),
        "pos_step_max": np.where(fix, np.abs(step - speed * SENSOR_DT_SEC), 0.0).max(axis=1),
        "alt_vs_baro": np.abs(alt_gap.sum(axis=1)),
    }


def _imu_resid(x: np.ndarray, fix: np.ndarray) -> np.ndarray:
    """|GNSS velocity change - integrated IMU acceleration| per 1 s block, averaged."""
    out = []
    for vel, acc in (("gnss_vel_n", "imu_acc_n"), ("gnss_vel_e", "imu_acc_e")):
        v, a = _blocks(_ch(x, vel)), _blocks(_ch(x, acc))
        out.append(v[..., -1] - v[..., 0] - a[..., 1:].sum(axis=-1) * SENSOR_DT_SEC)
    return _block_mean(np.hypot(*out), fix)


def _imu_window_resid(x: np.ndarray, fix: np.ndarray) -> np.ndarray:
    """|GNSS velocity change - integrated IMU acceleration| over the whole window.

    0 unless GNSS is valid at both ends of the window (its first and last EDGE_SAMPLES).
    """
    out = []
    for vel, acc in (("gnss_vel_n", "imu_acc_n"), ("gnss_vel_e", "imu_acc_e")):
        v, a = _ch(x, vel), _ch(x, acc)
        span = slice(EDGE_SAMPLES // 2, -EDGE_SAMPLES // 2)
        out.append(_tail(v) - _head(v) - a[:, span].sum(axis=1) * SENSOR_DT_SEC)
    ends_valid = fix[:, :EDGE_SAMPLES].all(axis=1) & fix[:, -EDGE_SAMPLES:].all(axis=1)
    return np.hypot(*out) * ends_valid


def _pos_vel_resid(x: np.ndarray, fix: np.ndarray) -> np.ndarray:
    """|GNSS position change - GNSS velocity * time| per 1 s block, averaged."""
    out = []
    for pos, vel in (("gnss_dpos_n", "gnss_vel_n"), ("gnss_dpos_e", "gnss_vel_e")):
        p, v = _blocks(_ch(x, pos)), _blocks(_ch(x, vel))
        out.append(p[..., 1:].sum(axis=-1) - v[..., 1:].sum(axis=-1) * SENSOR_DT_SEC)
    return _block_mean(np.hypot(*out), fix)


def _blocks(values: np.ndarray) -> np.ndarray:
    """[W, T] -> [W, T // BLOCK, BLOCK], dropping the leftover samples."""
    usable = values.shape[1] // BLOCK_SAMPLES * BLOCK_SAMPLES
    return values[:, :usable].reshape(values.shape[0], -1, BLOCK_SAMPLES)


def _block_mean(values: np.ndarray, fix: np.ndarray) -> np.ndarray:
    valid = _blocks(fix.astype(float)).min(axis=-1)  # a block counts only with a fix throughout
    return _masked_mean(values, valid > 0.5)


def _ch(x: np.ndarray, name: str) -> np.ndarray:
    return x[:, :, CHANNEL_INDEX[name]]


def _head(values: np.ndarray) -> np.ndarray:
    return values[:, :EDGE_SAMPLES].mean(axis=1)


def _tail(values: np.ndarray) -> np.ndarray:
    return values[:, -EDGE_SAMPLES:].mean(axis=1)


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (values * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)


def _nan_stat(stat, values: np.ndarray, empty: float = HDOP_RATIO_CLIP) -> np.ndarray:
    """Row statistic ignoring NaN; rows with no valid sample get `empty`."""
    has_any = ~np.all(np.isnan(values), axis=1)
    filled = np.where(has_any[:, None], values, empty)
    return np.where(has_any, stat(filled, axis=1), empty)
