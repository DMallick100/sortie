"""Compass, barometer, airspeed and IMU for one tick: per-sample twins of the Round-2 models.

Formulas are those of `sortie.sensors.air_data` and `sortie.sensors.imu`; the noise comes
pre-drawn from the SensorPlan. As in Round 2, the wind FIELD (slow drift, fronts, turbulence)
changes what the air data reports, not the true track: the true drone is moved by the
constant forecast wind only. So a wind shift makes dead reckoning drift, but an undisturbed
flight stays on the track its keep-out zones were placed around.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from sortie.closedloop.gnss_tick import TrueKinematics
from sortie.closedloop.plan import SensorPlan
from sortie.sensors.truth import GRAVITY_MPS2

MAX_BANK_RAD = math.radians(60.0)


class AirSample(NamedTuple):
    mag_heading_deg: float
    baro_alt_m: float
    airspeed_mps: float


class ImuSample(NamedTuple):
    acc_n: float
    acc_e: float
    acc_d: float
    yaw_rate_dps: float


def air_sample(
    k: int, true: TrueKinematics, plan: SensorPlan, *, horizontal_only: bool = False
) -> AirSample:
    """Sample legacy pitot data or the synthetic horizontal airspeed observation."""
    heading = math.radians(true.heading_deg)
    slow_n = true.airspeed_mps * math.cos(heading) - float(plan.wind_slow[k, 0])
    slow_e = true.airspeed_mps * math.sin(heading) - float(plan.wind_slow[k, 1])
    air_n, air_e = slow_n - float(plan.gust[k, 0]), slow_e - float(plan.gust[k, 1])
    nose_deg = (
        math.degrees(math.atan2(slow_e, slow_n))
        + plan.trim_sideslip_deg
        + plan.skid_gain_sec * true.yaw_rate_dps
    )
    sideslip_deg = (math.degrees(math.atan2(air_e, air_n)) - nose_deg + 180.0) % 360.0 - 180.0
    speed_squared = air_n * air_n + air_e * air_e
    if not horizontal_only:
        speed_squared += true.vel_d * true.vel_d
    speed = math.sqrt(speed_squared)
    turn_accel = true.airspeed_mps * math.radians(abs(true.yaw_rate_dps))
    bank = min(math.atan(turn_accel / GRAVITY_MPS2), MAX_BANK_RAD)
    along_nose = (
        speed * math.cos(math.radians(sideslip_deg)) * math.cos(plan.aoa_trim_rad / math.cos(bank))
    )
    airspeed = along_nose * plan.airspeed_scale + plan.airspeed_offset
    return AirSample(
        mag_heading_deg=(nose_deg + float(plan.heading_err[k])) % 360.0,
        baro_alt_m=true.alt_m + float(plan.baro_err[k]),
        airspeed_mps=max(airspeed + float(plan.airspeed_noise[k]), 0.0),
    )


def imu_sample(k: int, true: TrueKinematics, plan: SensorPlan) -> ImuSample:
    heading = math.radians(true.heading_deg)
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    fwd, right, down = (float(v) for v in plan.imu_body[k])
    return ImuSample(
        acc_n=true.acc_n + fwd * cos_h - right * sin_h + float(plan.leak[k, 0]),
        acc_e=true.acc_e + fwd * sin_h + right * cos_h + float(plan.leak[k, 1]),
        acc_d=true.acc_d - GRAVITY_MPS2 + down,
        yaw_rate_dps=true.yaw_rate_dps + float(plan.gyro_err[k]),
    )
