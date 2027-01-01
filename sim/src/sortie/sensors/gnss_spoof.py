"""What a spoofer does to the receiver's satellites and to its position/velocity solution.

`plan_capture` decides which satellites turn counterfeit at `on_sec` and what their C/N0 looks
like. `apply_spoof` then moves the fix. The fix is modelled as a blend weighted by the share
of tracked satellites that are counterfeit:

  reported = (1 - w) * authentic solution + w * counterfeit solution

- scope "all": w = 1, the receiver lives entirely in the spoofer's world.
- scope "gps" on a multi-constellation receiver: w ~ (GPS satellites) / (all satellites), so
  the fix is dragged at only a fraction of the spoofer's drift, and because w changes every
  time a satellite is gained or lost, the reported POSITION jumps by (change of w) * offset
  while the Doppler velocity does not: the cross-constellation inconsistency.

Assumptions: an equal-weight least-squares fix (real receivers weight by C/N0 and elevation)
and no RAIM / fault exclusion (a real receiver may reject the inconsistent minority once the
offset is large, which would end the attack or expose it). A spoofer that imitates the natural
C/N0 spread is assumed to imitate natural fading as well.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sortie.sensors.attacks import SPOOF_ALERT_LIMIT_M, Spoofer, spoof_offset
from sortie.sensors.constellations import GPS, Sky
from sortie.sensors.noise import (
    POS_ERROR_SMOOTH_SAMPLES,
    delayed,
    gauss_markov,
    gauss_markov_multi,
    moving_average,
    white,
)
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack

NATURAL_CN0_SPREAD_DB = 3.0


@dataclass(frozen=True, eq=False)
class Capture:
    active: np.ndarray  # [n] bool: the spoofer holds its satellites
    spoofed: np.ndarray  # [sats] bool: counterfeit once active
    dropped: np.ndarray  # [sats] bool: counterfeit satellites the spoofer does not reproduce
    cn0: np.ndarray  # [n, sats] counterfeit C/N0 (used where active & spoofed)


def plan_capture(
    sky: Sky, spoofer: Spoofer, t_sec: np.ndarray, spec, rng: np.random.Generator
) -> Capture:
    """`spec` is the GnssSpec (for the C/N0 fading parameters)."""
    n = len(t_sec)
    spoofed = sky.is_member(GPS.name) if spoofer.scope == "gps" else np.ones(sky.count, bool)
    targets = np.flatnonzero(spoofed)
    dropped = np.zeros(sky.count, dtype=bool)
    missing = min(spoofer.sats_dropped, max(len(targets) - 1, 0))
    dropped[rng.choice(targets, missing, replace=False)] = True
    level = float(sky.base_cn0_dbhz[spoofed].mean()) + spoofer.cn0_offset_db
    fading = spec.cn0_wander_db * min(1.0, spoofer.cn0_spread_db / NATURAL_CN0_SPREAD_DB)
    cn0 = (
        level
        + rng.normal(0.0, spoofer.cn0_spread_db, sky.count)[None, :]
        + gauss_markov_multi(rng, fading, spec.cn0_wander_tau_sec, SENSOR_DT_SEC, n, sky.count)
        + rng.normal(0.0, spec.cn0_epoch_noise_db, (n, sky.count))
    )
    return Capture(
        active=np.asarray(t_sec) >= spoofer.on_sec, spoofed=spoofed, dropped=dropped, cn0=cn0
    )


def spoof_weight(capture: Capture, tracked: np.ndarray) -> np.ndarray:
    """[n] share of tracked satellites that are counterfeit (0 before capture or with none)."""
    counterfeit = (tracked & capture.spoofed[None, :]).sum(axis=1)
    share = counterfeit / np.maximum(tracked.sum(axis=1), 1)
    return np.where(capture.active, share, 0.0)


def apply_spoof(
    readings,
    truth: TruthTrack,
    spec,
    spoofer: Spoofer,
    weight: np.ndarray,
    rng: np.random.Generator,
):
    """Blend the authentic solution with the counterfeit one (see module docstring).

    `spoofed` (the label) turns on once the pull on the position, weight * offset, passes
    SPOOF_ALERT_LIMIT_M; `spoof_weight` > 0 marks every captured sample.
    """
    n = truth.n
    off_n, off_e, drift_n, drift_e = spoof_offset(spoofer, truth.t_sec)
    scale = spoofer.noise_scale

    def position_noise() -> np.ndarray:
        sigma = spec.pos_corr_sigma_m * scale
        corr = gauss_markov(rng, sigma, spec.pos_corr_tau_sec, SENSOR_DT_SEC, n)
        return moving_average(corr, POS_ERROR_SMOOTH_SAMPLES) + white(
            rng, spec.pos_white_sigma_m * scale, n
        )

    def velocity_noise() -> np.ndarray:
        return white(rng, spec.vel_sigma_mps * scale, n)

    def late_pos(values: np.ndarray) -> np.ndarray:
        return delayed(values, truth.t_sec, spec.pos_latency_sec)

    def late_vel(values: np.ndarray) -> np.ndarray:
        return delayed(values, truth.t_sec, spec.vel_latency_sec)

    fake = {
        "pos_n": late_pos(truth.north_m) + off_n + position_noise(),
        "pos_e": late_pos(truth.east_m) + off_e + position_noise(),
        "alt_m": late_pos(truth.alt_m) + position_noise() * spec.vertical_factor,
        "vel_n": late_vel(truth.vel_n) + drift_n + velocity_noise(),
        "vel_e": late_vel(truth.vel_e) + drift_e + velocity_noise(),
    }
    blended = {k: (1.0 - weight) * getattr(readings, k) + weight * v for k, v in fake.items()}
    pull = weight * np.hypot(off_n, off_e)
    return replace(
        readings,
        **blended,
        spoofed=pull >= SPOOF_ALERT_LIMIT_M,
        spoof_weight=weight,
        spoof_pull_m=pull,
    )
