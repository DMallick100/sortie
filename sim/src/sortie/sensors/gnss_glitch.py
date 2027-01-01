"""Receiver hiccups on a NORMAL flight: short dropouts that are not an attack.

Real logs have them (4 of the 5 development PX4 logs): for a fraction of a second to a few
seconds the receiver reports HDOP 99.99 or 9999, zero or a handful of satellites, and a
position at latitude/longitude 0, sometimes while the fix flag still reads 3D for a moment.
A detector trained on a receiver that never blinks calls every one of these an attack, so the
simulated receiver blinks too, and channels.py masks the invalid samples.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sortie.sensors.truth import SENSOR_DT_SEC

GLITCH_JUMP_M = 5.0e6  # lat/lon 0 seen from mid-latitudes: thousands of km away
GLITCH_MAX_SATS = 5


@dataclass(frozen=True)
class GlitchSpec:
    rate_per_sec: float = 0.0
    duration_sec: tuple[float, float] = (0.3, 4.0)
    flag_lag_sec: tuple[float, float] = (0.0, 1.0)  # fix flag still 3D this long into a glitch
    hdop_sentinel: float = 99.99

    def __post_init__(self) -> None:
        if self.rate_per_sec < 0 or self.hdop_sentinel <= 0:
            raise ValueError("glitch rate must be >= 0 and the HDOP sentinel positive")
        for low, high in (self.duration_sec, self.flag_lag_sec):
            if not 0 <= low <= high:
                raise ValueError("glitch time ranges must be ordered and non-negative")


def glitch_masks(n: int, spec: GlitchSpec, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """(invalid, no_fix): garbage-output samples, and the later part that also drops the flag."""
    invalid, no_fix = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for _ in range(int(rng.poisson(spec.rate_per_sec * n * SENSOR_DT_SEC))):
        start = int(rng.integers(0, n))
        length = max(1, int(rng.uniform(*spec.duration_sec) / SENSOR_DT_SEC))
        lag = int(rng.uniform(*spec.flag_lag_sec) / SENSOR_DT_SEC)
        invalid[start : start + length] = True
        no_fix[start + lag : start + length] = True
    return invalid, no_fix


def apply_glitches(readings, spec: GlitchSpec, rng: np.random.Generator):
    """A copy of `readings` (a GnssReadings) with glitch samples overwritten by garbage."""
    n = len(readings.fix)
    invalid, no_fix = glitch_masks(n, spec, rng)
    if not invalid.any():
        return readings
    sats = rng.integers(0, GLITCH_MAX_SATS + 1, n).astype(float)

    def garbage(values: np.ndarray, junk: np.ndarray | float) -> np.ndarray:
        return np.where(invalid, junk, values)

    return replace(
        readings,
        fix=readings.fix & ~no_fix,
        num_sats=garbage(readings.num_sats, sats),
        cn0_mean=garbage(readings.cn0_mean, 0.0),
        cn0_std=garbage(readings.cn0_std, 0.0),
        cn0_gap=garbage(readings.cn0_gap, 0.0),
        hdop=garbage(readings.hdop, spec.hdop_sentinel),
        pos_n=garbage(readings.pos_n, readings.pos_n - GLITCH_JUMP_M),
        pos_e=garbage(readings.pos_e, readings.pos_e + GLITCH_JUMP_M),
        alt_m=garbage(readings.alt_m, 0.0),
        vel_n=garbage(readings.vel_n, 0.0),
        vel_e=garbage(readings.vel_e, 0.0),
        glitch=invalid,
    )
