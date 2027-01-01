"""The detector's input format: one row per 10 Hz sample, one column per channel.

The same `build_channels` turns simulated sensors AND real PX4 logs (ml/) into channels, so
both models see identical definitions. Channels are "raw-ish": sensor outputs, per-sample
differences of positions (absolute coordinates mean nothing to a detector), and a few small
navigation-filter outputs.

Validity (round 2). Real receivers emit garbage now and then (HDOP 99.99 or 9999, zero
satellites, latitude/longitude 0) while the fix flag may still read 3D. A GNSS sample is VALID
only if it has a fix, at least 4 satellites, an HDOP no larger than HDOP_MAX_VALID, and no
impossible position step, and VALID_GUARD_SAMPLES around any invalid sample are dropped as
well (interpolation smears garbage into its neighbours). `gnss_valid` is the flag; every other
GNSS channel is 0 where it is not set, so a detector never sees the garbage itself.
An HDOP of exactly 0 means "not reported" (some receiver drivers never fill the field): the
sample stays valid and its `gnss_hdop_ratio` is the neutral 1.

Receiver-independent scaling (round 2). A four-constellation receiver uses 18-45 satellites
at HDOP ~0.5 and a GPS-only one 7-12 at HDOP ~1, so absolute counts say more about the
receiver than about an attack. The detector gets RATIOS to the flight's own slow baseline
(BASELINE_TAU_SEC, updated on valid samples only): `gnss_sats_ratio`, `gnss_hdop_ratio`, and
`gnss_cn0_delta` (dB). The absolute count and HDOP stay in the matrix as DIAGNOSTIC_CHANNELS
for statistics but are not model inputs.

Wind estimate: a first-order low-pass (time constant WIND_TAU_SEC) of
  GNSS velocity - air velocity (airspeed along the heading),
frozen while GNSS is invalid. The residual channels are the innovation
  GNSS velocity - (air velocity + previous wind estimate).
A spoofer's drift shows up there at once and only fades as the filter is slowly dragged along.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS: tuple[str, ...] = (
    "gnss_valid",
    "gnss_sats_ratio",
    "gnss_hdop_ratio",
    "gnss_cn0_mean",
    "gnss_cn0_std",
    "gnss_cn0_delta",
    "gnss_cn0_gap",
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
    "gnss_num_sats",
    "gnss_hdop",
)
CHANNEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(CHANNELS)}
# Channels a stock PX4 log can't fill (it logs no per-satellite C/N0 by default).
CN0_CHANNELS: tuple[str, ...] = (
    "gnss_cn0_mean",
    "gnss_cn0_std",
    "gnss_cn0_delta",
    "gnss_cn0_gap",
)
# Kept for statistics and plots; never a model input (they identify the receiver class).
DIAGNOSTIC_CHANNELS: tuple[str, ...] = ("gnss_num_sats", "gnss_hdop")
WIND_TAU_SEC = 60.0
BASELINE_TAU_SEC = 300.0
HDOP_MAX_VALID = 10.0  # receivers report 99.99 / 9999 when they have no geometry
HDOP_NOT_REPORTED = 0.0  # a driver that never fills the field leaves it at 0
NEUTRAL_RATIO = 1.0
HDOP_RATIO_CLIP = 8.0
MIN_VALID_SATS = 4
MAX_GNSS_SPEED_MPS = 150.0  # a larger position step is a glitch, not a small drone
VALID_GUARD_SAMPLES = 2


@dataclass(frozen=True, eq=False)
class RawSensors:
    """Sensor readings at a fixed rate, already in local metres / level frame. Length N each."""

    dt_sec: float
    fix: np.ndarray  # bool
    num_sats: np.ndarray
    cn0_mean: np.ndarray
    cn0_std: np.ndarray
    cn0_gap: np.ndarray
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


def gnss_validity(raw: RawSensors) -> np.ndarray:
    """[N] bool: GNSS samples a detector may trust as measurements (see module docstring)."""
    with np.errstate(invalid="ignore"):
        sane = (
            raw.fix.astype(bool)
            & (raw.num_sats >= MIN_VALID_SATS)
            & (raw.hdop >= HDOP_NOT_REPORTED)
            & (raw.hdop <= HDOP_MAX_VALID)
        )
        max_step = MAX_GNSS_SPEED_MPS * raw.dt_sec
        for values in (raw.pos_n, raw.pos_e, raw.alt_gnss):
            jump = ~(np.abs(_diff(values)) <= max_step)  # NaN counts as a jump
            sane &= ~jump & ~np.concatenate((jump[1:], [False]))
        sane &= np.isfinite(raw.vel_n) & np.isfinite(raw.vel_e)
    bad = ~sane
    spread = bad.copy()
    for shift in range(1, VALID_GUARD_SAMPLES + 1):
        spread[shift:] |= bad[:-shift]
        spread[:-shift] |= bad[shift:]
    return ~spread


def build_channels(raw: RawSensors) -> np.ndarray:
    """[N, len(CHANNELS)] float32 matrix. GNSS channels are 0 where GNSS is not valid."""
    valid = gnss_validity(raw)
    both = valid & np.concatenate(([False], valid[:-1]))  # valid now AND at the previous sample
    heading = np.radians(raw.mag_heading_deg)
    air_n, air_e = raw.airspeed * np.cos(heading), raw.airspeed * np.sin(heading)
    wind_n, wind_e, resid_n, resid_e = wind_estimate(
        valid, _where(valid, raw.vel_n - air_n), _where(valid, raw.vel_e - air_e), raw.dt_sec
    )
    sats, hdop = _where(valid, raw.num_sats), _where(valid, raw.hdop)
    cn0 = _where(valid, raw.cn0_mean)
    reported = valid & (hdop > HDOP_NOT_REPORTED)
    hdop_ratio = hdop / np.maximum(slow_baseline(hdop, reported, raw.dt_sec), 1e-6)
    hdop_ratio = np.where(reported, hdop_ratio, NEUTRAL_RATIO) * valid
    columns = {
        "gnss_valid": valid.astype(float),
        "gnss_sats_ratio": sats / np.maximum(slow_baseline(sats, valid, raw.dt_sec), 1.0),
        "gnss_hdop_ratio": np.minimum(hdop_ratio, HDOP_RATIO_CLIP),
        "gnss_cn0_mean": cn0,
        "gnss_cn0_std": _where(valid, raw.cn0_std),
        "gnss_cn0_delta": _where(valid, cn0 - slow_baseline(cn0, valid, raw.dt_sec)),
        "gnss_cn0_gap": _where(valid, raw.cn0_gap),
        "gnss_vel_n": _where(valid, raw.vel_n),
        "gnss_vel_e": _where(valid, raw.vel_e),
        "gnss_dpos_n": _where(both, _diff(raw.pos_n)),
        "gnss_dpos_e": _where(both, _diff(raw.pos_e)),
        "gnss_dalt": _where(both, _diff(raw.alt_gnss)),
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
        "gnss_num_sats": sats,
        "gnss_hdop": hdop,
    }
    matrix = np.stack([np.asarray(columns[name], dtype=float) for name in CHANNELS], axis=1)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("sensor channels contain NaN or infinity")
    return matrix.astype(np.float32)


def slow_baseline(values: np.ndarray, valid: np.ndarray, dt_sec: float) -> np.ndarray:
    """Causal slow average of `values` over valid samples (starts at the first valid one)."""
    alpha = min(1.0, dt_sec / BASELINE_TAU_SEC)
    out = np.zeros(len(values))
    level, started = 0.0, False
    for k in range(len(values)):
        if valid[k]:
            value = float(values[k])
            level, started = (level + alpha * (value - level), True) if started else (value, True)
        out[k] = level
    return out


def wind_estimate(
    valid: np.ndarray, obs_n: np.ndarray, obs_e: np.ndarray, dt_sec: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Low-pass wind estimate and innovation. obs = GNSS velocity - air velocity."""
    alpha = min(1.0, dt_sec / WIND_TAU_SEC)
    n = len(valid)
    wind = np.zeros((n, 2))
    resid = np.zeros((n, 2))
    started = False
    w_n = w_e = 0.0
    for k in range(n):
        if valid[k]:
            o_n, o_e = float(obs_n[k]), float(obs_e[k])
            if not started:
                w_n, w_e, started = o_n, o_e, True
            resid[k] = (o_n - w_n, o_e - w_e)
            w_n += alpha * (o_n - w_n)
            w_e += alpha * (o_e - w_e)
        wind[k] = (w_n, w_e)
    return wind[:, 0], wind[:, 1], resid[:, 0], resid[:, 1]


def _where(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
    """`values` where `mask`, else 0 (also replaces NaN/inf hiding behind the mask)."""
    return np.where(mask, np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def _diff(values: np.ndarray) -> np.ndarray:
    """Change since the previous sample (0 for the first)."""
    return np.concatenate(([0.0], np.diff(np.asarray(values, dtype=float))))
