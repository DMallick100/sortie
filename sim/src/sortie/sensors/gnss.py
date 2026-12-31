"""A GNSS receiver's per-epoch output: fix, satellites, C/N0, HDOP, position and velocity.

Nominal model (assumptions, typical single-frequency L1 receiver on a small drone):
- 8-14 satellites in view, each with its own C/N0 drawn around 44 dB-Hz (open sky is 40-50)
  with a 3 dB satellite-to-satellite spread (elevation), a slow 1 dB wander (30 s) and 0.5 dB
  epoch noise. A satellite is tracked while its C/N0 is above 27 dB-Hz; a fix needs 4.
- Airframe masking: about once every 2 minutes, 1-3 satellites drop for 2-8 s (banking), so
  a satellite-count dip alone is NOT proof of jamming.
- Position error: exponentially correlated (1.2 m, 60 s; atmosphere and multipath) plus
  0.15 m white noise, times (HDOP / nominal HDOP); vertical 1.6x; velocity noise 0.05 m/s.
- Thermal noise grows as C/N0 falls: errors are scaled by sqrt(10^((C/N0_ref - C/N0)/10)),
  the 1/sqrt(C/N0) dependence of code/carrier tracking jitter.
- HDOP grows as satellites are lost: HDOP_0 * sqrt((n_view - 3) / (n_tracked - 3)).
Jamming and spoofing come from sortie.sensors.attacks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sortie.sensors.attacks import (
    Jammer,
    Spoofer,
    effective_cn0_dbhz,
    jam_to_signal_db,
    spoof_offset,
)
from sortie.sensors.noise import gauss_markov, white
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack

NO_FIX_HDOP = 25.0  # reported when there is no fix, so the channel stays finite
MAX_NOISE_SCALE = 30.0
SPOOF_CN0_EPOCH_NOISE_DB = 0.3
SPOOF_HDOP_NOISE = 0.02
MIN_SATS_FOR_DOP = 3


@dataclass(frozen=True)
class GnssSpec:
    cn0_mean_dbhz: float = 44.0
    cn0_sat_spread_db: float = 3.0
    cn0_min_dbhz: float = 32.0
    cn0_max_dbhz: float = 52.0
    cn0_wander_db: float = 1.0
    cn0_wander_tau_sec: float = 30.0
    cn0_epoch_noise_db: float = 0.5
    track_threshold_dbhz: float = 27.0
    min_sats_for_fix: int = 4
    sats_in_view: tuple[int, int] = (8, 14)
    hdop_range: tuple[float, float] = (0.7, 1.3)
    pos_corr_sigma_m: float = 1.2
    pos_corr_tau_sec: float = 60.0
    pos_white_sigma_m: float = 0.15
    vertical_factor: float = 1.6
    vel_sigma_mps: float = 0.05
    masking_rate_per_sec: float = 1.0 / 120.0
    masking_duration_sec: tuple[float, float] = (2.0, 8.0)
    masking_max_sats: int = 3

    def __post_init__(self) -> None:
        if self.sats_in_view[0] < self.min_sats_for_fix + self.masking_max_sats:
            raise ValueError("too few satellites in view for the masking model")
        if self.cn0_min_dbhz <= self.track_threshold_dbhz:
            raise ValueError("nominal C/N0 must sit above the tracking threshold")


@dataclass(frozen=True, eq=False)
class GnssReadings:
    fix: np.ndarray  # bool
    num_sats: np.ndarray
    cn0_mean: np.ndarray  # dB-Hz over tracked satellites (0 when none)
    cn0_std: np.ndarray
    hdop: np.ndarray
    pos_n: np.ndarray
    pos_e: np.ndarray
    alt_m: np.ndarray
    vel_n: np.ndarray
    vel_e: np.ndarray
    jam_degradation_db: np.ndarray  # truth for labelling, not a receiver output
    spoofed: np.ndarray  # bool, truth for labelling


def simulate_gnss(
    truth: TruthTrack,
    spec: GnssSpec,
    rng: np.random.Generator,
    jammer: Jammer | None = None,
    spoofer: Spoofer | None = None,
) -> GnssReadings:
    nominal = _nominal_cn0(truth.n, spec, rng)
    masked = _masking(truth.n, nominal.shape[1], spec, rng)
    js = (
        jam_to_signal_db(jammer, truth.t_sec, truth.north_m, truth.east_m, truth.alt_m)
        if jammer
        else np.full(truth.n, -np.inf)
    )
    effective = effective_cn0_dbhz(nominal, js[:, None], jammer.q_factor if jammer else 1.0)
    tracked = (effective >= spec.track_threshold_dbhz) & ~masked
    num, cn0_mean, cn0_std = _tracked_stats(effective, tracked)
    hdop_0 = rng.uniform(*spec.hdop_range)
    fix = num >= spec.min_sats_for_fix
    spare = np.maximum(num - MIN_SATS_FOR_DOP, 1)
    hdop = np.where(
        fix, hdop_0 * np.sqrt((nominal.shape[1] - MIN_SATS_FOR_DOP) / spare), NO_FIX_HDOP
    )
    reference = float(nominal.mean())
    scale = np.clip(np.sqrt(10.0 ** ((reference - cn0_mean) / 10.0)), 0.5, MAX_NOISE_SCALE)
    error_scale = np.where(fix, scale * hdop / hdop_0, 1.0)
    readings = _measured(truth, spec, rng, error_scale, fix, num, cn0_mean, cn0_std, hdop)
    degradation = (nominal - effective).mean(axis=1)
    if spoofer is None:
        return _with_truth(readings, degradation, np.zeros(truth.n, dtype=bool))
    return _spoofed(readings, truth, spec, spoofer, rng, degradation)


def _nominal_cn0(n: int, spec: GnssSpec, rng: np.random.Generator) -> np.ndarray:
    """[n, sats] C/N0 of every satellite in view with no interference."""
    sats = int(rng.integers(spec.sats_in_view[0], spec.sats_in_view[1] + 1))
    base = np.clip(
        rng.normal(spec.cn0_mean_dbhz, spec.cn0_sat_spread_db, sats),
        spec.cn0_min_dbhz,
        spec.cn0_max_dbhz,
    )
    wander = np.stack(
        [
            gauss_markov(rng, spec.cn0_wander_db, spec.cn0_wander_tau_sec, SENSOR_DT_SEC, n)
            for _ in range(sats)
        ],
        axis=1,
    )
    return base[None, :] + wander + rng.normal(0.0, spec.cn0_epoch_noise_db, (n, sats))


def _masking(n: int, sats: int, spec: GnssSpec, rng: np.random.Generator) -> np.ndarray:
    """[n, sats] True where the airframe blocks a satellite (short random events)."""
    masked = np.zeros((n, sats), dtype=bool)
    events = rng.poisson(spec.masking_rate_per_sec * n * SENSOR_DT_SEC)
    for _ in range(events):
        start = int(rng.integers(0, n))
        length = int(rng.uniform(*spec.masking_duration_sec) / SENSOR_DT_SEC)
        count = int(rng.integers(1, spec.masking_max_sats + 1))
        masked[start : start + length, rng.choice(sats, count, replace=False)] = True
    return masked


def _tracked_stats(
    cn0: np.ndarray, tracked: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number of tracked satellites and the mean / spread of their C/N0 (0 when none)."""
    num = tracked.sum(axis=1)
    safe = np.maximum(num, 1)
    mean = np.where(num > 0, (cn0 * tracked).sum(axis=1) / safe, 0.0)
    var = ((cn0 - mean[:, None]) ** 2 * tracked).sum(axis=1) / safe
    return num, mean, np.where(num > 1, np.sqrt(var), 0.0)


def _measured(
    truth: TruthTrack,
    spec: GnssSpec,
    rng: np.random.Generator,
    error_scale: np.ndarray,
    fix: np.ndarray,
    num: np.ndarray,
    cn0_mean: np.ndarray,
    cn0_std: np.ndarray,
    hdop: np.ndarray,
) -> GnssReadings:
    n = truth.n

    def pos_error() -> np.ndarray:
        corr = gauss_markov(rng, spec.pos_corr_sigma_m, spec.pos_corr_tau_sec, SENSOR_DT_SEC, n)
        return (corr + white(rng, spec.pos_white_sigma_m, n)) * error_scale

    return GnssReadings(
        fix=fix,
        num_sats=num.astype(float),
        cn0_mean=cn0_mean,
        cn0_std=cn0_std,
        hdop=hdop,
        pos_n=truth.north_m + pos_error(),
        pos_e=truth.east_m + pos_error(),
        alt_m=truth.alt_m + pos_error() * spec.vertical_factor,
        vel_n=truth.vel_n + white(rng, spec.vel_sigma_mps, n) * error_scale,
        vel_e=truth.vel_e + white(rng, spec.vel_sigma_mps, n) * error_scale,
        jam_degradation_db=np.zeros(n),
        spoofed=np.zeros(n, dtype=bool),
    )


def _with_truth(
    readings: GnssReadings, degradation: np.ndarray, spoofed: np.ndarray
) -> GnssReadings:
    return GnssReadings(**{**vars(readings), "jam_degradation_db": degradation, "spoofed": spoofed})


def _spoofed(
    readings: GnssReadings,
    truth: TruthTrack,
    spec: GnssSpec,
    spoofer: Spoofer,
    rng: np.random.Generator,
    degradation: np.ndarray,
) -> GnssReadings:
    """From on_sec the receiver reports the spoofer's world instead of the sky's."""
    n, active = truth.n, truth.t_sec >= spoofer.on_sec
    off_n, off_e, drift_n, drift_e = spoof_offset(spoofer, truth.t_sec)
    offsets = rng.normal(0.0, spoofer.cn0_spread_db, spoofer.num_sats)
    sats_cn0 = (
        spoofer.cn0_level_dbhz
        + offsets[None, :]
        + rng.normal(0.0, SPOOF_CN0_EPOCH_NOISE_DB, (n, spoofer.num_sats))
    )
    _, s_mean, s_std = _tracked_stats(sats_cn0, np.ones_like(sats_cn0, dtype=bool))
    noise = spoofer.noise_scale
    fake = {
        "fix": np.ones(n, dtype=bool),
        "num_sats": np.full(n, float(spoofer.num_sats)),
        "cn0_mean": s_mean,
        "cn0_std": s_std,
        "hdop": spoofer.hdop + white(rng, SPOOF_HDOP_NOISE, n),
        "pos_n": truth.north_m + off_n + _spoof_noise(rng, spec, noise, n),
        "pos_e": truth.east_m + off_e + _spoof_noise(rng, spec, noise, n),
        "alt_m": truth.alt_m + _spoof_noise(rng, spec, noise, n) * spec.vertical_factor,
        "vel_n": truth.vel_n + drift_n + white(rng, spec.vel_sigma_mps * noise, n),
        "vel_e": truth.vel_e + drift_e + white(rng, spec.vel_sigma_mps * noise, n),
    }
    merged = {k: np.where(active, v, getattr(readings, k)) for k, v in fake.items()}
    return GnssReadings(
        **merged, jam_degradation_db=np.where(active, 0.0, degradation), spoofed=active
    )


def _spoof_noise(rng: np.random.Generator, spec: GnssSpec, scale: float, n: int) -> np.ndarray:
    sigma = spec.pos_corr_sigma_m * scale
    if sigma == 0:
        return np.zeros(n)
    return gauss_markov(rng, sigma, spec.pos_corr_tau_sec, SENSOR_DT_SEC, n) + white(
        rng, spec.pos_white_sigma_m * scale, n
    )
