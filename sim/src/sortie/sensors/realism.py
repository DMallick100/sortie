"""Per-flight statistics of a channel matrix, for comparing simulated flights with real logs.

These are the numbers round 2 calibrates: each one is computed the same way on a simulated
normal flight and on a real PX4 cruise segment, over valid GNSS samples only. They describe
noise and disagreement levels, not the flight plan, though the IMU and yaw-rate spreads also
depend on how hard the aircraft manoeuvres.
"""

from __future__ import annotations

import numpy as np

from sortie.sensors.truth import SENSOR_DT_SEC, SENSOR_RATE_HZ

WIND_CHANGE_LAG = 100  # samples: wind-estimate change over 10 s
SMOOTH_SAMPLES = 50  # 5 s moving average for the high-frequency airspeed spread
BLOCK = 10  # 1 s blocks for the IMU-vs-GNSS check
MIN_SAMPLES = 2 * WIND_CHANGE_LAG
SECONDS_PER_MINUTE = 60.0
STAT_NAMES: tuple[str, ...] = (
    "sats_median",
    "hdop_median",
    "sat_changes_per_min",
    "invalid_pct",
    "resid_p50_mps",
    "resid_p90_mps",
    "wind_change_10s_p50_mps",
    "wind_change_10s_p90_mps",
    "airspeed_hf_std_mps",
    "gnss_vel_step_std_mps",
    "pos_vs_vel_step_p50_m",
    "imu_vs_gnss_1s_p50_mps",
    "acc_horizontal_std_mps2",
    "yaw_rate_std_dps",
    "gnss_dalt_std_m",
    "baro_dalt_std_m",
)


def flight_stats(series: np.ndarray, channels: tuple[str, ...]) -> dict[str, float]:
    """Statistics of one flight's [N, C] matrix whose columns are named by `channels`."""
    if series.ndim != 2 or series.shape[1] != len(channels):
        raise ValueError("series must be [N, len(channels)]")
    if len(series) < MIN_SAMPLES:
        raise ValueError(f"need at least {MIN_SAMPLES} samples")
    col = {name: series[:, i].astype(np.float64) for i, name in enumerate(channels)}
    valid = col["gnss_valid" if "gnss_valid" in col else "gnss_fix"] > 0.5
    if valid.sum() < MIN_SAMPLES:
        raise ValueError("too few valid GNSS samples")
    both = valid[1:] & valid[:-1]
    resid = np.hypot(col["vel_resid_n"], col["vel_resid_e"])[valid]
    stats = {
        "sats_median": float(np.median(col["gnss_num_sats"][valid])),
        "hdop_median": float(np.median(col["gnss_hdop"][valid])),
        "sat_changes_per_min": _sat_changes(col["gnss_num_sats"], both),
        "invalid_pct": float(100.0 * (1.0 - valid.mean())),
        "resid_p50_mps": float(np.percentile(resid, 50)),
        "resid_p90_mps": float(np.percentile(resid, 90)),
        "airspeed_hf_std_mps": _high_frequency_std(col["airspeed"]),
        "gnss_vel_step_std_mps": float(np.diff(col["gnss_vel_n"])[both].std()),
        "pos_vs_vel_step_p50_m": _pos_vs_vel(col, valid),
        "imu_vs_gnss_1s_p50_mps": _imu_vs_gnss(col, valid),
        "acc_horizontal_std_mps2": float(np.hypot(col["imu_acc_n"].std(), col["imu_acc_e"].std())),
        "yaw_rate_std_dps": float(col["imu_yaw_rate"].std()),
        "gnss_dalt_std_m": float(col["gnss_dalt"][valid].std()),
        "baro_dalt_std_m": float(col["baro_dalt"].std()),
    }
    return {**stats, **_wind_change(col, valid)}


def summarize(per_flight: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Median and 10th-90th percentile of every statistic across flights."""
    if not per_flight:
        raise ValueError("no flights to summarize")
    out = {}
    for name in STAT_NAMES:
        values = np.array([f[name] for f in per_flight])
        low, mid, high = np.percentile(values, [10, 50, 90])
        out[name] = {"p10": float(low), "median": float(mid), "p90": float(high)}
    return out


def _sat_changes(sats: np.ndarray, both: np.ndarray) -> float:
    minutes = both.sum() / SENSOR_RATE_HZ / SECONDS_PER_MINUTE
    return float((np.diff(sats) != 0)[both].sum() / max(minutes, 1e-9))


def _high_frequency_std(values: np.ndarray) -> float:
    kernel = np.ones(SMOOTH_SAMPLES) / SMOOTH_SAMPLES
    return float(
        (values - np.convolve(values, kernel, mode="same"))[SMOOTH_SAMPLES:-SMOOTH_SAMPLES].std()
    )


def _wind_change(col: dict[str, np.ndarray], valid: np.ndarray) -> dict[str, float]:
    lag = WIND_CHANGE_LAG
    change = np.hypot(
        col["wind_est_n"][lag:] - col["wind_est_n"][:-lag],
        col["wind_est_e"][lag:] - col["wind_est_e"][:-lag],
    )[valid[lag:] & valid[:-lag]]
    low, high = np.percentile(change, [50, 90]) if len(change) else (0.0, 0.0)
    return {"wind_change_10s_p50_mps": float(low), "wind_change_10s_p90_mps": float(high)}


def _pos_vs_vel(col: dict[str, np.ndarray], valid: np.ndarray) -> float:
    """Median |position step - velocity * dt|: how noisy the position is between samples."""
    gap = np.hypot(
        col["gnss_dpos_n"] - col["gnss_vel_n"] * SENSOR_DT_SEC,
        col["gnss_dpos_e"] - col["gnss_vel_e"] * SENSOR_DT_SEC,
    )
    return float(np.median(gap[1:][valid[1:] & valid[:-1]]))


def _imu_vs_gnss(col: dict[str, np.ndarray], valid: np.ndarray) -> float:
    """Median |GNSS velocity change - integrated IMU acceleration| over 1 s blocks."""
    usable = len(valid) // BLOCK * BLOCK
    ok = valid[:usable].reshape(-1, BLOCK).all(axis=1)
    parts = []
    for vel, acc in (("gnss_vel_n", "imu_acc_n"), ("gnss_vel_e", "imu_acc_e")):
        v = col[vel][:usable].reshape(-1, BLOCK)
        a = col[acc][:usable].reshape(-1, BLOCK)
        parts.append(v[:, -1] - v[:, 0] - a[:, 1:].sum(axis=1) * SENSOR_DT_SEC)
    gap = np.hypot(*parts)[ok]
    return float(np.median(gap)) if len(gap) else 0.0
