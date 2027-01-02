"""Deterministic BENIGN sensor faults on raw readings, applied before `build_channels`.

Three families, each from its own random stream so one can be switched on alone:
- missing: short GNSS dropouts (no fix) and short stale-value gaps in the other sensors,
- noise: extra zero-mean measurement noise, its size drawn once per flight,
- shift: constant per-flight calibration offsets (airspeed, heading, gyro, accelerometer,
  reported HDOP and satellite count) and a slow barometer drift.

Every draw is random and independent of the label and of any model: nothing here is searched or
tuned to change a detector's answer. Labels come from the simulator's truth and are not touched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from sortie.sensors.channels import RawSensors

# gaps hold the last good value in these; each sensor drops out independently
HELD_SENSORS: tuple[tuple[str, ...], ...] = (
    ("airspeed",),
    ("baro_alt",),
    ("mag_heading_deg",),
    ("acc_n", "acc_e", "acc_d", "yaw_rate_dps"),
)
STREAMS = {"missing": 0xF1, "noise": 0xF2, "shift": 0xF3}


@dataclass(frozen=True)
class FaultProfile:
    """Which families are on, and a common multiplier on their rates and sizes."""

    missing: float = 0.0
    noise: float = 0.0
    shift: float = 0.0

    def __post_init__(self) -> None:
        if min(self.missing, self.noise, self.shift) < 0:
            raise ValueError("fault scales must be >= 0")


PROFILES: dict[str, FaultProfile] = {
    "clean": FaultProfile(),
    "missing": FaultProfile(missing=1.0),
    "noise": FaultProfile(noise=1.0),
    "shift": FaultProfile(shift=1.0),
    "combined": FaultProfile(missing=1.0, noise=1.0, shift=1.0),
    # twice what the retrained model sees in training: a held-out stress level
    "severe": FaultProfile(missing=2.0, noise=2.0, shift=2.0),
}

# at scale 1.0
GNSS_GAPS_PER_MIN, GNSS_GAP_SEC = 0.8, (0.2, 3.0)
SENSOR_GAPS_PER_MIN, SENSOR_GAP_SEC = 0.5, (0.2, 2.0)
NOISE_MAX = {
    "vel_mps": 0.15,
    "pos_m": 0.05,
    "airspeed_mps": 0.4,
    "heading_deg": 2.0,
    "baro_m": 0.15,
    "acc_mps2": 0.15,
    "gyro_dps": 0.5,
    "hdop_frac": 0.05,
}
SHIFT_MAX = {
    "airspeed_mps": 1.0,
    "airspeed_frac": 0.05,
    "heading_deg": 5.0,
    "baro_drift_mps": 0.02,
    "acc_mps2": 0.1,
    "gyro_dps": 0.3,
    "hdop_frac": 0.25,
}
SHIFT_MAX_SATS_LOST = 3

Transform = Callable[[RawSensors], RawSensors]


def _gap_mask(n: int, dt: float, per_min: float, sec: tuple[float, float], rng) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for _ in range(int(rng.poisson(per_min * n * dt / 60.0))):
        start = int(rng.integers(0, n))
        mask[start : start + max(1, int(rng.uniform(*sec) / dt))] = True
    return mask


def _hold(values: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """Repeat the last value seen before each gap (the first sample is always kept)."""
    last = np.maximum.accumulate(np.where(gap, 0, np.arange(len(values))))
    return values[last]


def _missing(raw: RawSensors, scale: float, rng) -> RawSensors:
    n, dt = len(raw.fix), raw.dt_sec
    lost = _gap_mask(n, dt, GNSS_GAPS_PER_MIN * scale, GNSS_GAP_SEC, rng)
    changes: dict = {"fix": raw.fix.astype(bool) & ~lost}
    for fields in HELD_SENSORS:
        gap = _gap_mask(n, dt, SENSOR_GAPS_PER_MIN * scale, SENSOR_GAP_SEC, rng)
        changes.update({f: _hold(getattr(raw, f), gap) for f in fields})
    return replace(raw, **changes)


def _noise(raw: RawSensors, scale: float, rng) -> RawSensors:
    n = len(raw.fix)
    size = {k: float(rng.uniform(0.0, v)) * scale for k, v in NOISE_MAX.items()}

    def add(values: np.ndarray, key: str) -> np.ndarray:
        return values + rng.normal(0.0, 1.0, n) * size[key]

    return replace(
        raw,
        vel_n=add(raw.vel_n, "vel_mps"),
        vel_e=add(raw.vel_e, "vel_mps"),
        pos_n=add(raw.pos_n, "pos_m"),
        pos_e=add(raw.pos_e, "pos_m"),
        airspeed=np.maximum(add(raw.airspeed, "airspeed_mps"), 0.0),
        mag_heading_deg=add(raw.mag_heading_deg, "heading_deg") % 360.0,
        baro_alt=add(raw.baro_alt, "baro_m"),
        acc_n=add(raw.acc_n, "acc_mps2"),
        acc_e=add(raw.acc_e, "acc_mps2"),
        acc_d=add(raw.acc_d, "acc_mps2"),
        yaw_rate_dps=add(raw.yaw_rate_dps, "gyro_dps"),
        # multiplicative, so "not reported" (0) stays 0
        hdop=raw.hdop * np.maximum(1.0 + rng.normal(0.0, 1.0, n) * size["hdop_frac"], 0.0),
    )


def _shift(raw: RawSensors, scale: float, rng) -> RawSensors:
    def offset(key: str) -> float:
        return float(rng.uniform(-SHIFT_MAX[key], SHIFT_MAX[key])) * scale

    t = np.arange(len(raw.fix)) * raw.dt_sec
    airspeed = raw.airspeed * (1.0 + offset("airspeed_frac")) + offset("airspeed_mps")
    sats_lost = int(rng.integers(0, int(SHIFT_MAX_SATS_LOST * scale) + 1))
    return replace(
        raw,
        airspeed=np.maximum(airspeed, 0.0),
        mag_heading_deg=(raw.mag_heading_deg + offset("heading_deg")) % 360.0,
        baro_alt=raw.baro_alt + offset("baro_drift_mps") * t,
        acc_n=raw.acc_n + offset("acc_mps2"),
        acc_e=raw.acc_e + offset("acc_mps2"),
        acc_d=raw.acc_d + offset("acc_mps2"),
        yaw_rate_dps=raw.yaw_rate_dps + offset("gyro_dps"),
        hdop=raw.hdop * float(np.exp(offset("hdop_frac"))),
        num_sats=np.maximum(raw.num_sats - sats_lost, 0),
    )


FAMILIES = (("missing", _missing), ("noise", _noise), ("shift", _shift))


def apply_faults(
    raw: RawSensors, profile: FaultProfile, seed: int, mission_id: int, flight_id: int
) -> RawSensors:
    """A new RawSensors with the profile's faults. Deterministic in every argument."""
    for name, fault in FAMILIES:
        scale = getattr(profile, name)
        if scale > 0:
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, mission_id, flight_id, STREAMS[name]])
            )
            raw = fault(raw, scale, rng)
    return raw


def fault_transform(profile: FaultProfile, seed: int, mission_id: int, flight_id: int) -> Transform:
    return lambda raw: apply_faults(raw, profile, seed, mission_id, flight_id)
