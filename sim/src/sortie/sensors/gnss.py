"""A GNSS receiver's per-epoch output: fix, satellites, C/N0, HDOP, position and velocity.

Nominal model (assumptions, typical single-band L1 receiver on a small drone):
- The receiver class (constellations.py) sets which constellations are tracked and so how
  many satellites are in view: 7-12 for GPS only, 18-45 for four constellations.
- Each satellite has its own C/N0 around the sky mean (open sky is 40-50 dB-Hz) plus its
  constellation's offset and spread, a slow 1 dB wander (30 s) and 0.5 dB epoch noise. It is
  tracked while its C/N0 is above 27 dB-Hz; a fix needs 4.
- Airframe masking: about once every 2 minutes a share of the sky drops for 2-8 s (banking),
  and a few low satellites flicker in and out all flight, so a satellite-count dip alone is
  NOT proof of jamming. (The development logs change count 3-50 times per minute.)
- HDOP follows the satellite count (constellations.hdop_for_count); some receivers report it
  in steps of 0.1.
- Position error: exponentially correlated (metre level, ~60 s; atmosphere and multipath)
  plus a little white noise, times (HDOP / nominal HDOP); vertical 1.6x; velocity noise
  centimetres per second.
- Thermal noise grows as C/N0 falls: errors are scaled by sqrt(10^((C/N0_ref - C/N0)/10)),
  the 1/sqrt(C/N0) dependence of code/carrier tracking jitter.
- A 5 Hz receiver is sampled every other 10 Hz step and interpolated, as the PX4 log mapping
  does with real 5 Hz receivers.
- Latency: a fix describes where the antenna WAS. Position arrives `pos_latency_sec` late and
  the Doppler velocity, averaged over the previous epoch, `vel_latency_sec` late. In a turn
  that makes GNSS disagree with the IMU and air data, and position with velocity (the
  development logs show 0.2-0.9 m per second of position-vs-velocity disagreement).
- Acquisition: a share of the sky (`late_frac`) is not tracked yet when the flight starts and
  comes in during the first minutes, so the satellite count also RISES on a normal flight.
Jamming (attacks.py) lowers every L1-band satellite's C/N0; spoofing is in gnss_spoof.py and
normal-flight receiver hiccups in gnss_glitch.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from sortie.sensors.attacks import (
    GPS_L1_MIN_RECEIVED_DBW,
    Jammer,
    Spoofer,
    effective_cn0_dbhz,
    jam_to_signal_db,
)
from sortie.sensors.constellations import (
    GPS,
    MIN_SATS_FOR_FIX,
    Sky,
    hdop_for_count,
    sample_sky,
    satellite_count_range,
)
from sortie.sensors.gnss_glitch import GlitchSpec, apply_glitches
from sortie.sensors.gnss_spoof import apply_spoof, plan_capture, spoof_weight
from sortie.sensors.noise import (
    POS_ERROR_SMOOTH_SAMPLES,
    delayed,
    gauss_markov,
    gauss_markov_multi,
    moving_average,
    white,
)
from sortie.sensors.truth import SENSOR_DT_SEC, SENSOR_RATE_HZ, TruthTrack

NO_FIX_HDOP = 25.0  # reported when there is no fix, so the channel stays finite
MAX_NOISE_SCALE = 30.0
GNSS_RATES_HZ: tuple[float, ...] = (5.0, SENSOR_RATE_HZ)
FLICKER_TOGGLES_PER_DWELL = 3
MAX_LATE_FRAC = 0.4
MIN_SATS_AT_START = 5


@dataclass(frozen=True)
class GnssSpec:
    receiver_class: str = "multi"
    cn0_mean_dbhz: float = 44.0
    cn0_limits_dbhz: tuple[float, float] = (30.0, 53.0)
    cn0_wander_db: float = 1.0
    cn0_wander_tau_sec: float = 30.0
    cn0_epoch_noise_db: float = 0.5
    track_threshold_dbhz: float = 27.0
    hdop_geometry: float = 1.0
    hdop_step: float = 0.0  # 0 = reported unrounded
    pos_corr_sigma_m: float = 1.2
    pos_corr_tau_sec: float = 60.0
    pos_white_sigma_m: float = 0.05
    vertical_factor: float = 1.6
    vel_sigma_mps: float = 0.05
    masking_rate_per_sec: float = 1.0 / 120.0
    masking_duration_sec: tuple[float, float] = (2.0, 8.0)
    masking_max_frac: float = 0.25  # largest share of the sky one masking event hides
    flicker_frac: float = 0.1  # share of satellites that keep dropping in and out
    flicker_dwell_sec: float = 8.0
    rate_hz: float = SENSOR_RATE_HZ
    pos_latency_sec: float = 0.0
    vel_latency_sec: float = 0.0
    late_frac: float = 0.0  # share of satellites acquired only after the flight starts
    late_window_sec: float = 240.0
    glitch: GlitchSpec = field(default_factory=GlitchSpec)

    def __post_init__(self) -> None:
        satellite_count_range(self.receiver_class)  # raises on an unknown class
        if self.cn0_limits_dbhz[0] <= self.track_threshold_dbhz:
            raise ValueError("nominal C/N0 must sit above the tracking threshold")
        if not 0 <= self.masking_max_frac <= 0.3 or not 0 <= self.flicker_frac <= 0.3:
            raise ValueError("masking_max_frac and flicker_frac must be within 0-0.3")
        if self.rate_hz not in GNSS_RATES_HZ:
            raise ValueError(f"rate_hz must be one of {GNSS_RATES_HZ}")
        if self.hdop_geometry <= 0 or self.hdop_step < 0 or self.flicker_dwell_sec <= 0:
            raise ValueError("hdop_geometry and flicker_dwell_sec > 0, hdop_step >= 0")
        if min(self.pos_latency_sec, self.vel_latency_sec) < 0 or self.late_window_sec <= 0:
            raise ValueError("latencies must be >= 0 and late_window_sec > 0")
        if not 0 <= self.late_frac <= MAX_LATE_FRAC:
            raise ValueError(f"late_frac must be within 0-{MAX_LATE_FRAC}")


@dataclass(frozen=True, eq=False)
class GnssReadings:
    fix: np.ndarray  # bool
    num_sats: np.ndarray
    cn0_mean: np.ndarray  # dB-Hz over tracked satellites (0 when none)
    cn0_std: np.ndarray
    cn0_gap: np.ndarray  # GPS mean C/N0 minus the other constellations' mean (0 if either is empty)
    hdop: np.ndarray
    pos_n: np.ndarray
    pos_e: np.ndarray
    alt_m: np.ndarray
    vel_n: np.ndarray
    vel_e: np.ndarray
    jam_degradation_db: np.ndarray  # truth for labelling, not a receiver output
    spoofed: np.ndarray  # bool, truth for labelling: pulled past the alert limit
    spoof_weight: np.ndarray  # truth: share of tracked satellites that are counterfeit
    spoof_pull_m: np.ndarray  # truth: how far the spoofer has moved the reported position
    glitch: np.ndarray  # bool, truth: a normal-flight receiver hiccup
    sats_in_view: int


def simulate_gnss(
    truth: TruthTrack,
    spec: GnssSpec,
    rng: np.random.Generator,
    jammer: Jammer | None = None,
    spoofer: Spoofer | None = None,
) -> GnssReadings:
    sky = sample_sky(rng, spec.receiver_class, spec.cn0_mean_dbhz, spec.cn0_limits_dbhz)
    nominal = _nominal_cn0(truth.n, sky, spec, rng)
    blocked = (
        _masking(truth.n, sky.count, spec, rng)
        | _flicker(truth.n, sky.count, spec, rng)
        | _not_yet_acquired(truth.t_sec, sky.count, spec, rng)
    )
    cn0 = _jammed_cn0(nominal, sky, truth, jammer)
    degradation = (nominal - cn0).mean(axis=1)
    tracked = (cn0 >= spec.track_threshold_dbhz) & ~blocked
    capture = plan_capture(sky, spoofer, truth.t_sec, spec, rng) if spoofer else None
    if capture is not None:
        held = capture.active[:, None] & capture.spoofed[None, :]
        cn0 = np.where(held, capture.cn0, cn0)
        tracked = np.where(held, ~capture.dropped[None, :], tracked)
    readings = _measured(truth, spec, rng, sky, cn0, tracked, float(nominal.mean()))
    readings = replace(readings, jam_degradation_db=degradation)
    if capture is not None:
        weight = spoof_weight(capture, tracked)
        readings = apply_spoof(readings, truth, spec, spoofer, weight, rng)
    return _at_receiver_rate(apply_glitches(readings, spec.glitch, rng), spec.rate_hz)


def _nominal_cn0(n: int, sky: Sky, spec: GnssSpec, rng: np.random.Generator) -> np.ndarray:
    """[n, sats] C/N0 of every satellite in view with no interference."""
    wander = gauss_markov_multi(
        rng, spec.cn0_wander_db, spec.cn0_wander_tau_sec, SENSOR_DT_SEC, n, sky.count
    )
    epoch = rng.normal(0.0, spec.cn0_epoch_noise_db, (n, sky.count))
    return sky.base_cn0_dbhz[None, :] + wander + epoch


def _masking(n: int, sats: int, spec: GnssSpec, rng: np.random.Generator) -> np.ndarray:
    """[n, sats] True where the airframe blocks a satellite (short random events)."""
    masked = np.zeros((n, sats), dtype=bool)
    most = max(1, int(spec.masking_max_frac * sats))
    events = rng.poisson(spec.masking_rate_per_sec * n * SENSOR_DT_SEC)
    for _ in range(events):
        start = int(rng.integers(0, n))
        length = int(rng.uniform(*spec.masking_duration_sec) / SENSOR_DT_SEC)
        count = int(rng.integers(1, most + 1))
        masked[start : start + length, rng.choice(sats, count, replace=False)] = True
    return masked


def _flicker(n: int, sats: int, spec: GnssSpec, rng: np.random.Generator) -> np.ndarray:
    """[n, sats] True while a marginal satellite is out: a random on/off telegraph each."""
    out = np.zeros((n, sats), dtype=bool)
    marginal = rng.choice(sats, int(rng.binomial(sats, spec.flicker_frac)), replace=False)
    duration = n * SENSOR_DT_SEC
    toggles = int(FLICKER_TOGGLES_PER_DWELL * duration / spec.flicker_dwell_sec) + 4
    t = np.arange(n) * SENSOR_DT_SEC
    for sat in marginal:
        edges = np.cumsum(rng.exponential(spec.flicker_dwell_sec, toggles))
        out[:, sat] = np.searchsorted(edges, t) % 2 == 1
    return out


def _not_yet_acquired(
    t_sec: np.ndarray, sats: int, spec: GnssSpec, rng: np.random.Generator
) -> np.ndarray:
    """[n, sats] True until a late satellite is acquired (at least MIN_SATS_AT_START start on)."""
    late = min(int(rng.binomial(sats, spec.late_frac)), max(sats - MIN_SATS_AT_START, 0))
    waiting = np.zeros((len(t_sec), sats), dtype=bool)
    chosen = rng.choice(sats, late, replace=False)
    acquired_at = rng.uniform(0.0, spec.late_window_sec, late)
    waiting[:, chosen] = np.asarray(t_sec)[:, None] < acquired_at[None, :]
    return waiting


def _jammed_cn0(
    nominal: np.ndarray, sky: Sky, truth: TruthTrack, jammer: Jammer | None
) -> np.ndarray:
    """C/N0 after the jammer, with each constellation's own signal power and chip rate."""
    if jammer is None:
        return nominal
    js_gps = jam_to_signal_db(jammer, truth.t_sec, truth.north_m, truth.east_m, truth.alt_m)
    weaker_by = GPS_L1_MIN_RECEIVED_DBW - sky.per_satellite("min_received_dbw")
    js = js_gps[:, None] + weaker_by[None, :]
    return effective_cn0_dbhz(nominal, js, jammer.q_factor, sky.per_satellite("chip_rate_hz"))


def _tracked_stats(
    cn0: np.ndarray, tracked: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number of tracked satellites and the mean / spread of their C/N0 (0 when none)."""
    num = tracked.sum(axis=1)
    safe = np.maximum(num, 1)
    mean = np.where(num > 0, (cn0 * tracked).sum(axis=1) / safe, 0.0)
    var = ((cn0 - mean[:, None]) ** 2 * tracked).sum(axis=1) / safe
    return num, mean, np.where(num > 1, np.sqrt(var), 0.0)


def _constellation_gap(cn0: np.ndarray, tracked: np.ndarray, sky: Sky) -> np.ndarray:
    """Mean C/N0 of tracked GPS satellites minus that of the others; 0 if either is empty."""
    is_gps = sky.is_member(GPS.name)[None, :]
    n_gps, mean_gps, _ = _tracked_stats(cn0, tracked & is_gps)
    n_other, mean_other, _ = _tracked_stats(cn0, tracked & ~is_gps)
    return np.where((n_gps > 0) & (n_other > 0), mean_gps - mean_other, 0.0)


def _reported_hdop(num: np.ndarray, fix: np.ndarray, spec: GnssSpec) -> np.ndarray:
    hdop = hdop_for_count(num, spec.hdop_geometry)
    if spec.hdop_step > 0:
        hdop = np.maximum(np.round(hdop / spec.hdop_step), 1.0) * spec.hdop_step
    return np.where(fix, hdop, NO_FIX_HDOP)


def _measured(
    truth: TruthTrack,
    spec: GnssSpec,
    rng: np.random.Generator,
    sky: Sky,
    cn0: np.ndarray,
    tracked: np.ndarray,
    reference_cn0: float,
) -> GnssReadings:
    n = truth.n
    num, cn0_mean, cn0_std = _tracked_stats(cn0, tracked)
    fix = num >= MIN_SATS_FOR_FIX
    thermal = np.sqrt(10.0 ** ((reference_cn0 - cn0_mean) / 10.0))
    geometry = hdop_for_count(num, 1.0) / hdop_for_count(np.array(sky.count), 1.0)
    error_scale = np.where(fix, np.clip(thermal, 0.5, MAX_NOISE_SCALE) * geometry, 1.0)

    def pos_error() -> np.ndarray:
        corr = gauss_markov(rng, spec.pos_corr_sigma_m, spec.pos_corr_tau_sec, SENSOR_DT_SEC, n)
        return (
            moving_average(corr, POS_ERROR_SMOOTH_SAMPLES) + white(rng, spec.pos_white_sigma_m, n)
        ) * error_scale

    def late_pos(values: np.ndarray) -> np.ndarray:
        return delayed(values, truth.t_sec, spec.pos_latency_sec)

    def late_vel(values: np.ndarray) -> np.ndarray:
        return delayed(values, truth.t_sec, spec.vel_latency_sec)

    return GnssReadings(
        fix=fix,
        num_sats=num.astype(float),
        cn0_mean=cn0_mean,
        cn0_std=cn0_std,
        cn0_gap=_constellation_gap(cn0, tracked, sky),
        hdop=_reported_hdop(num, fix, spec),
        pos_n=late_pos(truth.north_m) + pos_error(),
        pos_e=late_pos(truth.east_m) + pos_error(),
        alt_m=late_pos(truth.alt_m) + pos_error() * spec.vertical_factor,
        vel_n=late_vel(truth.vel_n) + white(rng, spec.vel_sigma_mps, n) * error_scale,
        vel_e=late_vel(truth.vel_e) + white(rng, spec.vel_sigma_mps, n) * error_scale,
        jam_degradation_db=np.zeros(n),
        spoofed=np.zeros(n, dtype=bool),
        spoof_weight=np.zeros(n),
        spoof_pull_m=np.zeros(n),
        glitch=np.zeros(n, dtype=bool),
        sats_in_view=sky.count,
    )


def _at_receiver_rate(readings: GnssReadings, rate_hz: float) -> GnssReadings:
    """A 5 Hz receiver: hold flags and counts, interpolate position and velocity."""
    if rate_hz == SENSOR_RATE_HZ:
        return readings
    n = len(readings.fix)
    step = int(round(SENSOR_RATE_HZ / rate_hz))
    epochs = np.arange(0, n, step)
    held = np.minimum(np.arange(n) // step * step, n - 1)
    grid = np.arange(n)
    hold = {k: getattr(readings, k)[held] for k in ("fix", "num_sats", "cn0_mean", "cn0_std")}
    hold |= {k: getattr(readings, k)[held] for k in ("cn0_gap", "hdop")}
    smooth = {
        k: np.interp(grid, epochs, getattr(readings, k)[epochs])
        for k in ("pos_n", "pos_e", "alt_m", "vel_n", "vel_e")
    }
    return replace(readings, **hold, **smooth)
