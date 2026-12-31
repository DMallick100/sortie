"""The detector's input format: one row per 10 Hz sample, one column per channel.

The same `build_channels` turns simulated sensors AND real PX4 logs (ml/) into channels, so
both models see identical definitions. Channels are "raw-ish": sensor outputs, per-sample
differences of positions (absolute coordinates mean nothing to a detector), and one small
navigation-filter output, a slow wind estimate, because that is how a flight controller
notices that GNSS and air data stopped agreeing.

Wind estimate: a first-order low-pass (time constant WIND_TAU_SEC) of
  GNSS velocity - air velocity (airspeed along the magnetic heading),
frozen while there is no fix. The residual channels are the innovation
  GNSS velocity - (air velocity + previous wind estimate).
A spoofer's drift shows up there at once and only fades as the filter is slowly dragged along.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS: tuple[str, ...] = (
    "gnss_fix",
    "gnss_num_sats",
    "gnss_cn0_mean",
    "gnss_cn0_std",
    "gnss_hdop",
    "gnss_vel_n",
    "gnss_vel_e",
    "gnss_dpos_n",
    "gnss_dpos_e",
    "gnss_dalt",
    "imu_acc_n",
    "imu_acc_e",
    "imu_acc_d",
    "imu_yaw_rate",
    "mag_heading_sin",
    "mag_heading_cos",
    "baro_dalt",
    "airspeed",
    "wind_est_n",
    "wind_est_e",
    "vel_resid_n",
    "vel_resid_e",
)
CHANNEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(CHANNELS)}
# Channels a stock PX4 log can't fill (it logs no per-satellite C/N0 by default).
CN0_CHANNELS: tuple[str, ...] = ("gnss_cn0_mean", "gnss_cn0_std")
WIND_TAU_SEC = 60.0


@dataclass(frozen=True, eq=False)
class RawSensors:
    """Sensor readings at a fixed rate, already in local metres / level frame. Length N each."""

    dt_sec: float
    fix: np.ndarray  # bool
    num_sats: np.ndarray
    cn0_mean: np.ndarray
    cn0_std: np.ndarray
    hdop: np.ndarray
    pos_n: np.ndarray
    pos_e: np.ndarray
    alt_gnss: np.ndarray
    vel_n: np.ndarray
    vel_e: np.ndarray
    acc_n: np.ndarray
    acc_e: np.ndarray
    acc_d: np.ndarray
    yaw_rate_dps: np.ndarray
    mag_heading_deg: np.ndarray
    baro_alt: np.ndarray
    airspeed: np.ndarray

    def __post_init__(self) -> None:
        if self.dt_sec <= 0:
            raise ValueError("dt_sec must be positive")
        lengths = {len(v) for k, v in vars(self).items() if k != "dt_sec"}
        if len(lengths) != 1:
            raise ValueError(f"all sensor arrays must have the same length, got {lengths}")


def build_channels(raw: RawSensors) -> np.ndarray:
    """[N, len(CHANNELS)] float32 matrix. Position channels are 0 where the fix is missing."""
    fix = raw.fix.astype(bool)
    both = fix & np.concatenate(([False], fix[:-1]))  # fix now AND at the previous sample
    heading = np.radians(raw.mag_heading_deg)
    air_n, air_e = raw.airspeed * np.cos(heading), raw.airspeed * np.sin(heading)
    wind_n, wind_e, resid_n, resid_e = wind_estimate(
        fix, raw.vel_n - air_n, raw.vel_e - air_e, raw.dt_sec
    )
    columns = {
        "gnss_fix": fix.astype(float),
        "gnss_num_sats": raw.num_sats,
        "gnss_cn0_mean": raw.cn0_mean,
        "gnss_cn0_std": raw.cn0_std,
        "gnss_hdop": raw.hdop,
        "gnss_vel_n": np.where(fix, raw.vel_n, 0.0),
        "gnss_vel_e": np.where(fix, raw.vel_e, 0.0),
        "gnss_dpos_n": np.where(both, _diff(raw.pos_n), 0.0),
        "gnss_dpos_e": np.where(both, _diff(raw.pos_e), 0.0),
        "gnss_dalt": np.where(both, _diff(raw.alt_gnss), 0.0),
        "imu_acc_n": raw.acc_n,
        "imu_acc_e": raw.acc_e,
        "imu_acc_d": raw.acc_d,
        "imu_yaw_rate": raw.yaw_rate_dps,
        "mag_heading_sin": np.sin(heading),
        "mag_heading_cos": np.cos(heading),
        "baro_dalt": _diff(raw.baro_alt),
        "airspeed": raw.airspeed,
        "wind_est_n": wind_n,
        "wind_est_e": wind_e,
        "vel_resid_n": resid_n,
        "vel_resid_e": resid_e,
    }
    matrix = np.stack([np.asarray(columns[name], dtype=float) for name in CHANNELS], axis=1)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("sensor channels contain NaN or infinity")
    return matrix.astype(np.float32)


def wind_estimate(
    fix: np.ndarray, obs_n: np.ndarray, obs_e: np.ndarray, dt_sec: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Low-pass wind estimate and innovation. obs = GNSS velocity - air velocity."""
    alpha = min(1.0, dt_sec / WIND_TAU_SEC)
    n = len(fix)
    wind = np.zeros((n, 2))
    resid = np.zeros((n, 2))
    started = False
    w_n = w_e = 0.0
    for k in range(n):
        if fix[k]:
            o_n, o_e = float(obs_n[k]), float(obs_e[k])
            if not started:
                w_n, w_e, started = o_n, o_e, True
            resid[k] = (o_n - w_n, o_e - w_e)
            w_n += alpha * (o_n - w_n)
            w_e += alpha * (o_e - w_e)
        wind[k] = (w_n, w_e)
    return wind[:, 0], wind[:, 1], resid[:, 0], resid[:, 1]


def _diff(values: np.ndarray) -> np.ndarray:
    """Change since the previous sample (0 for the first)."""
    return np.concatenate(([0.0], np.diff(np.asarray(values, dtype=float))))
