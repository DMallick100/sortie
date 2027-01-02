"""One GNSS epoch from the true state: the per-tick twin of `sortie.sensors.gnss`.

Same model, one sample at a time: jamming lowers each satellite's C/N0 through the Round-2
link budget at the drone's TRUE position, satellites below the tracking threshold drop out,
the error grows as C/N0 and geometry get worse, and a spoofer blends a counterfeit solution
into the fix by its share of tracked satellites.

Simplifications against the open-loop renderer (docs/rl-response.md):
- latency is first order: position(t - L) ~ position - velocity * L (no interpolation buffer);
- a 5 Hz receiver holds its flags and counts on odd ticks but position and velocity are
  evaluated every tick (the renderer interpolates between 5 Hz epochs).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from sortie.closedloop.plan import SensorPlan
from sortie.sensors.attacks import (
    GPS_L1_MIN_RECEIVED_DBW,
    JAMMER_RX_ANTENNA_GAIN_DB,
    L1_WAVELENGTH_M,
    MIN_RANGE_M,
    SPOOF_ALERT_LIMIT_M,
    Jammer,
    Spoofer,
    effective_cn0_dbhz,
)
from sortie.sensors.constellations import HDOP_GAIN, MIN_SATS_FOR_DOP, MIN_SATS_FOR_FIX
from sortie.sensors.gnss import MAX_NOISE_SCALE, NO_FIX_HDOP, GnssSpec
from sortie.sensors.gnss_glitch import GLITCH_JUMP_M
from sortie.sensors.truth import SENSOR_DT_SEC

MIN_NOISE_SCALE = 0.5


class TrueKinematics(NamedTuple):
    """The true state the sensors observe this tick (local frame, metres and m/s)."""

    north_m: float
    east_m: float
    alt_m: float
    vel_n: float
    vel_e: float
    vel_d: float
    acc_n: float
    acc_e: float
    acc_d: float
    heading_deg: float  # where the nose points
    yaw_rate_dps: float
    airspeed_mps: float


class GnssFix(NamedTuple):
    """What the receiver reports for one epoch."""

    fix: bool
    num_sats: float
    cn0_mean: float
    cn0_std: float
    cn0_gap: float
    hdop: float
    pos_n: float
    pos_e: float
    alt_m: float
    vel_n: float
    vel_e: float


class GnssTruth(NamedTuple):
    """Ground truth about the attack this epoch. For rewards, labels and the oracle only."""

    jam_degradation_db: float
    spoof_weight: float
    spoof_pull_m: float
    glitch: bool

    @property
    def spoofed(self) -> bool:
        return self.spoof_pull_m >= SPOOF_ALERT_LIMIT_M


def jam_to_signal_db(jammer: Jammer, t_sec: float, true: TrueKinematics) -> float:
    """Scalar twin of attacks.jam_to_signal_db: J/S against GPS L1 at the drone, -inf if off."""
    if t_sec < jammer.on_sec:
        return -math.inf
    range_m = math.sqrt(
        (true.north_m - jammer.north_m) ** 2
        + (true.east_m - jammer.east_m) ** 2
        + (true.alt_m - jammer.alt_m) ** 2
    )
    loss_db = 20.0 * math.log10(4.0 * math.pi * max(range_m, MIN_RANGE_M) / L1_WAVELENGTH_M)
    return jammer.eirp_dbw - loss_db + JAMMER_RX_ANTENNA_GAIN_DB - GPS_L1_MIN_RECEIVED_DBW


def spoof_offset_at(spoofer: Spoofer, t_sec: float) -> tuple[float, float, float, float]:
    """Scalar twin of attacks.spoof_offset: (offset_n, offset_e, drift_vel_n, drift_vel_e)."""
    tau = max(t_sec - spoofer.on_sec, 0.0)
    ramp = spoofer.ramp_sec
    speed = spoofer.drift_mps * min(tau / ramp, 1.0)
    if tau < ramp:
        distance = spoofer.drift_mps * tau * tau / (2.0 * ramp)
    else:
        distance = spoofer.drift_mps * (tau - ramp / 2.0)
    direction = math.radians(spoofer.drift_dir_deg)
    cos_d, sin_d = math.cos(direction), math.sin(direction)
    return distance * cos_d, distance * sin_d, speed * cos_d, speed * sin_d


def gnss_epoch(
    k: int,
    true: TrueKinematics,
    plan: SensorPlan,
    spec: GnssSpec,
    jammer: Jammer | None,
    spoofer: Spoofer | None,
) -> tuple[GnssFix, GnssTruth]:
    """The receiver's output at tick k, and the truth about the attack behind it."""
    t_sec = k * SENSOR_DT_SEC
    nominal = plan.nominal_cn0[k]
    cn0 = nominal
    degradation = 0.0
    if jammer is not None and t_sec >= jammer.on_sec:
        js = jam_to_signal_db(jammer, t_sec, true) + plan.weaker_by_db
        cn0 = effective_cn0_dbhz(nominal, js, jammer.q_factor, plan.chip_rate_hz)
        degradation = float((nominal - cn0).mean())
    tracked = (cn0 >= spec.track_threshold_dbhz) & ~plan.blocked[k]
    capture = plan.capture
    captured = capture is not None and bool(capture.active[k])
    if captured:
        cn0 = np.where(capture.spoofed, capture.cn0[k], cn0)
        tracked = np.where(capture.spoofed, ~capture.dropped, tracked)
    fix = _authentic_fix(k, true, plan, spec, cn0, tracked)
    weight, pull = 0.0, 0.0
    if captured and spoofer is not None:
        weight = float((tracked & capture.spoofed).sum()) / max(fix.num_sats, 1.0)
        fix, pull = _blend_spoof(k, true, plan, spec, spoofer, fix, weight)
    glitch = bool(plan.glitch_invalid[k])
    if glitch:
        fix = _glitched(k, plan, spec, fix)
    return fix, GnssTruth(degradation, weight, pull, glitch)


def _late(true: TrueKinematics, spec: GnssSpec) -> tuple[float, float, float, float, float]:
    """(north, east, alt, vel_n, vel_e) as the receiver sees them: a little old."""
    p, v = spec.pos_latency_sec, spec.vel_latency_sec
    return (
        true.north_m - true.vel_n * p,
        true.east_m - true.vel_e * p,
        true.alt_m + true.vel_d * p,
        true.vel_n - true.acc_n * v,
        true.vel_e - true.acc_e * v,
    )


def _authentic_fix(
    k: int, true: TrueKinematics, plan: SensorPlan, spec: GnssSpec, cn0, tracked
) -> GnssFix:
    num = int(tracked.sum())
    has_fix = num >= MIN_SATS_FOR_FIX
    mean = float(cn0[tracked].mean()) if num > 0 else 0.0
    std = float(cn0[tracked].std()) if num > 1 else 0.0
    gps, other = tracked & plan.is_gps, tracked & ~plan.is_gps
    gap = float(cn0[gps].mean() - cn0[other].mean()) if gps.any() and other.any() else 0.0
    scale = 1.0
    hdop = NO_FIX_HDOP
    if has_fix:
        unit_hdop = HDOP_GAIN / math.sqrt(max(num - MIN_SATS_FOR_DOP, 1))
        thermal = math.sqrt(10.0 ** ((plan.reference_cn0 - mean) / 10.0))
        scale = min(max(thermal, MIN_NOISE_SCALE), MAX_NOISE_SCALE) * unit_hdop / plan.full_sky_hdop
        hdop = unit_hdop * spec.hdop_geometry
        if spec.hdop_step > 0:
            hdop = max(round(hdop / spec.hdop_step), 1.0) * spec.hdop_step
    north, east, alt, vel_n, vel_e = _late(true, spec)
    pos_err, vel_err = plan.pos_err[k], plan.vel_err[k]
    return GnssFix(
        fix=has_fix,
        num_sats=float(num),
        cn0_mean=mean,
        cn0_std=std,
        cn0_gap=gap,
        hdop=hdop,
        pos_n=north + float(pos_err[0]) * scale,
        pos_e=east + float(pos_err[1]) * scale,
        alt_m=alt + float(pos_err[2]) * scale,
        vel_n=vel_n + float(vel_err[0]) * scale,
        vel_e=vel_e + float(vel_err[1]) * scale,
    )


def _blend_spoof(
    k: int,
    true: TrueKinematics,
    plan: SensorPlan,
    spec: GnssSpec,
    spoofer: Spoofer,
    fix: GnssFix,
    weight: float,
) -> tuple[GnssFix, float]:
    """reported = (1 - w) * authentic + w * counterfeit (see sensors.gnss_spoof)."""
    off_n, off_e, drift_n, drift_e = spoof_offset_at(spoofer, k * SENSOR_DT_SEC)
    north, east, alt, vel_n, vel_e = _late(true, spec)
    pos_err, vel_err = plan.fake_pos_err[k], plan.fake_vel_err[k]
    keep = 1.0 - weight
    blended = fix._replace(
        pos_n=keep * fix.pos_n + weight * (north + off_n + float(pos_err[0])),
        pos_e=keep * fix.pos_e + weight * (east + off_e + float(pos_err[1])),
        alt_m=keep * fix.alt_m + weight * (alt + float(pos_err[2])),
        vel_n=keep * fix.vel_n + weight * (vel_n + drift_n + float(vel_err[0])),
        vel_e=keep * fix.vel_e + weight * (vel_e + drift_e + float(vel_err[1])),
    )
    return blended, weight * math.hypot(off_n, off_e)


def _glitched(k: int, plan: SensorPlan, spec: GnssSpec, fix: GnssFix) -> GnssFix:
    """A normal-flight receiver hiccup: garbage output (see sensors.gnss_glitch)."""
    return GnssFix(
        fix=fix.fix and not bool(plan.glitch_no_fix[k]),
        num_sats=float(plan.glitch_sats[k]),
        cn0_mean=0.0,
        cn0_std=0.0,
        cn0_gap=0.0,
        hdop=spec.glitch.hdop_sentinel,
        pos_n=fix.pos_n - GLITCH_JUMP_M,
        pos_e=fix.pos_e + GLITCH_JUMP_M,
        alt_m=0.0,
        vel_n=0.0,
        vel_e=0.0,
    )


def hold_counts(fresh: GnssFix, previous: GnssFix) -> GnssFix:
    """A 5 Hz receiver between epochs: flags and counts held, position and velocity fresh."""
    return fresh._replace(
        fix=previous.fix,
        num_sats=previous.num_sats,
        cn0_mean=previous.cn0_mean,
        cn0_std=previous.cn0_std,
        cn0_gap=previous.cn0_gap,
        hdop=previous.hdop,
    )
