"""The detector's channels, one row per tick: a causal twin of `sensors.channels.build_channels`.

The slow baselines and the wind estimate are already causal first-order filters, so they are
carried in a small state and advanced one sample at a time. One thing cannot be causal: the
batch builder also drops the two samples BEFORE an invalid one (its guard looks ahead). Here
a sample is valid if it and the two before it are sane, so the two ticks just ahead of a
dropout stay valid. On a series with no invalid samples the two builders agree exactly.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from sortie.closedloop.air_tick import AirSample, ImuSample
from sortie.closedloop.gnss_tick import GnssFix
from sortie.sensors.channels import (
    BASELINE_TAU_SEC,
    HDOP_MAX_VALID,
    HDOP_NOT_REPORTED,
    HDOP_RATIO_CLIP,
    MAX_GNSS_SPEED_MPS,
    MIN_VALID_SATS,
    NEUTRAL_RATIO,
    WIND_TAU_SEC,
)
from sortie.sensors.truth import SENSOR_DT_SEC

BASELINE_ALPHA = min(1.0, SENSOR_DT_SEC / BASELINE_TAU_SEC)
WIND_ALPHA = min(1.0, SENSOR_DT_SEC / WIND_TAU_SEC)
MAX_STEP_M = MAX_GNSS_SPEED_MPS * SENSOR_DT_SEC


class Baseline(NamedTuple):
    """A slow running average that starts at its first valid sample."""

    level: float = 0.0
    started: bool = False

    def update(self, value: float) -> Baseline:
        if not self.started:
            return Baseline(value, True)
        return Baseline(self.level + BASELINE_ALPHA * (value - self.level), True)


class ChannelState(NamedTuple):
    has_previous: bool = False
    sane_1: bool = True  # the previous sample was sane
    sane_2: bool = True  # the one before it
    valid_1: bool = False
    pos_n: float = 0.0
    pos_e: float = 0.0
    alt: float = 0.0
    baro: float = 0.0
    sats: Baseline = Baseline()
    hdop: Baseline = Baseline()
    cn0: Baseline = Baseline()
    wind_n: float = 0.0
    wind_e: float = 0.0
    wind_started: bool = False


class ChannelRow(NamedTuple):
    values: tuple[float, ...]  # in CHANNELS order
    valid: bool


def _sane(state: ChannelState, fix: GnssFix) -> bool:
    ok = (
        fix.fix
        and fix.num_sats >= MIN_VALID_SATS
        and HDOP_NOT_REPORTED <= fix.hdop <= HDOP_MAX_VALID
        and math.isfinite(fix.vel_n)
        and math.isfinite(fix.vel_e)
    )
    if not ok or not state.has_previous:
        return ok
    steps = (fix.pos_n - state.pos_n, fix.pos_e - state.pos_e, fix.alt_m - state.alt)
    return all(abs(step) <= MAX_STEP_M for step in steps)  # NaN fails the comparison


def advance_channels(
    state: ChannelState, fix: GnssFix, imu: ImuSample, air: AirSample
) -> tuple[ChannelState, ChannelRow]:
    """One tick: the new filter state and this tick's channel row."""
    sane = _sane(state, fix)
    valid = sane and state.sane_1 and state.sane_2
    both = valid and state.valid_1
    heading = math.radians(air.mag_heading_deg)
    sin_h, cos_h = math.sin(heading), math.cos(heading)
    wind_n, wind_e, started = state.wind_n, state.wind_e, state.wind_started
    resid_n = resid_e = 0.0
    sats, hdop, cn0 = state.sats, state.hdop, state.cn0
    hdop_ratio = 0.0
    if valid:
        obs_n = fix.vel_n - air.airspeed_mps * cos_h
        obs_e = fix.vel_e - air.airspeed_mps * sin_h
        if not started:
            wind_n, wind_e, started = obs_n, obs_e, True
        resid_n, resid_e = obs_n - wind_n, obs_e - wind_e
        wind_n += WIND_ALPHA * resid_n
        wind_e += WIND_ALPHA * resid_e
        sats, cn0 = sats.update(fix.num_sats), cn0.update(fix.cn0_mean)
        hdop_ratio = NEUTRAL_RATIO
        if fix.hdop > HDOP_NOT_REPORTED:
            hdop = hdop.update(fix.hdop)
            hdop_ratio = min(fix.hdop / max(hdop.level, 1e-6), HDOP_RATIO_CLIP)
    d_baro = air.baro_alt_m - state.baro if state.has_previous else 0.0
    values = (
        1.0 if valid else 0.0,
        fix.num_sats / max(sats.level, 1.0) if valid else 0.0,
        hdop_ratio,
        fix.cn0_mean if valid else 0.0,
        fix.cn0_std if valid else 0.0,
        fix.cn0_mean - cn0.level if valid else 0.0,
        fix.cn0_gap if valid else 0.0,
        fix.vel_n if valid else 0.0,
        fix.vel_e if valid else 0.0,
        fix.pos_n - state.pos_n if both else 0.0,
        fix.pos_e - state.pos_e if both else 0.0,
        fix.alt_m - state.alt if both else 0.0,
        imu.acc_n,
        imu.acc_e,
        imu.acc_d,
        imu.yaw_rate_dps,
        sin_h,
        cos_h,
        d_baro,
        air.airspeed_mps,
        wind_n,
        wind_e,
        resid_n,
        resid_e,
        fix.num_sats if valid else 0.0,
        fix.hdop if valid else 0.0,
    )
    new_state = ChannelState(
        has_previous=True,
        sane_1=sane,
        sane_2=state.sane_1,
        valid_1=valid,
        pos_n=fix.pos_n,
        pos_e=fix.pos_e,
        alt=fix.alt_m,
        baro=air.baro_alt_m,
        sats=sats,
        hdop=hdop,
        cn0=cn0,
        wind_n=wind_n,
        wind_e=wind_e,
        wind_started=started,
    )
    return new_state, ChannelRow(values, valid)
