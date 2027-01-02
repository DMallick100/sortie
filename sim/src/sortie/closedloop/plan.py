"""Everything random about one episode's sensors, drawn up front with the Round-2 models.

Per-tick rendering has to be fast, so every noise PROCESS that does not depend on where the
drone flies (satellite C/N0 wander, airframe masking, receiver position error, the spoofer's
counterfeit C/N0, wind drift and gusts, IMU bias and vibration, compass wander, ...) is drawn
here for the longest the episode can last, by the same functions the open-loop renderer uses.
The per-tick code (gnss_tick.py, air_tick.py) then only combines row k with the true state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sortie.sensors.attacks import GPS_L1_MIN_RECEIVED_DBW, Spoofer
from sortie.sensors.constellations import GPS, Sky, hdop_for_count, sample_sky
from sortie.sensors.gnss import _flicker, _masking, _nominal_cn0, _not_yet_acquired
from sortie.sensors.gnss_glitch import GLITCH_MAX_SATS, glitch_masks
from sortie.sensors.gnss_spoof import Capture, plan_capture
from sortie.sensors.imu import TILT_TAU_SEC, _accel_error
from sortie.sensors.noise import (
    POS_ERROR_SMOOTH_SAMPLES,
    gauss_markov,
    moving_average,
    random_walk,
    white,
)
from sortie.sensors.sampling import SensorSuite
from sortie.sensors.truth import GRAVITY_MPS2, SENSOR_DT_SEC, SENSOR_RATE_HZ
from sortie.sensors.wind_field import simulate_wind_field

SENSOR_STREAMS = 4  # wind field, GNSS, air data, IMU (as in sensors.flight.render)
MIN_PLAN_TICKS = 2


@dataclass(frozen=True, eq=False)
class _Timeline:
    """The three things the Round-2 wind-field model reads from a truth track."""

    n: int
    t_sec: np.ndarray
    airspeed_mps: np.ndarray


@dataclass(frozen=True, eq=False)
class SensorPlan:
    """Pre-drawn noise for `n` ticks. Arrays are indexed by tick; [n, ...] each."""

    n: int
    sky: Sky
    nominal_cn0: np.ndarray  # [n, sats] C/N0 with no interference
    blocked: np.ndarray  # [n, sats] bool: masking, flicker, not yet acquired
    reference_cn0: float
    weaker_by_db: np.ndarray  # [sats] GPS minimum power minus this satellite's
    chip_rate_hz: np.ndarray  # [sats]
    is_gps: np.ndarray  # [sats] bool
    full_sky_hdop: float
    pos_err: np.ndarray  # [n, 3] north, east, up error before thermal/geometry scaling
    vel_err: np.ndarray  # [n, 2]
    capture: Capture | None
    fake_pos_err: np.ndarray  # [n, 3] error of the counterfeit solution
    fake_vel_err: np.ndarray  # [n, 2]
    glitch_invalid: np.ndarray  # [n] bool
    glitch_no_fix: np.ndarray  # [n] bool
    glitch_sats: np.ndarray  # [n]
    wind_slow: np.ndarray  # [n, 2] slow drift + fronts: the nose weathervanes into it
    gust: np.ndarray  # [n, 2] turbulence: becomes sideslip
    imu_body: np.ndarray  # [n, 3] accelerometer error, forward / right / down
    gyro_err: np.ndarray  # [n]
    leak: np.ndarray  # [n, 2] gravity leaking into acc_n / acc_e (tilt error)
    heading_err: np.ndarray  # [n] hard iron + wander + noise, degrees
    baro_err: np.ndarray  # [n]
    airspeed_noise: np.ndarray  # [n]
    trim_sideslip_deg: float
    skid_gain_sec: float
    aoa_trim_rad: float
    airspeed_scale: float
    airspeed_offset: float


def build_plan(
    n: int,
    suite: SensorSuite,
    seed: int | np.random.SeedSequence,
    mean_airspeed_mps: float,
    spoofer: Spoofer | None = None,
) -> SensorPlan:
    """Deterministic in every argument. `n` ticks of SENSOR_DT_SEC each."""
    if n < MIN_PLAN_TICKS:
        raise ValueError(f"a sensor plan needs at least {MIN_PLAN_TICKS} ticks")
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    wind_rng, gnss_rng, air_rng, imu_rng = (
        np.random.default_rng(s) for s in sequence.spawn(SENSOR_STREAMS)
    )
    t_sec = np.arange(n) * SENSOR_DT_SEC
    timeline = _Timeline(n=n, t_sec=t_sec, airspeed_mps=np.full(n, mean_airspeed_mps))
    field = simulate_wind_field(timeline, suite.wind_field, wind_rng)
    return SensorPlan(
        n=n,
        wind_slow=np.stack((field.slow_n, field.slow_e), axis=1),
        gust=np.stack((field.gust_n, field.gust_e), axis=1),
        **_gnss_plan(n, t_sec, suite, gnss_rng, spoofer),
        **_air_plan(n, t_sec, suite, air_rng),
        **_imu_plan(n, suite, imu_rng),
    )


def _gnss_plan(n: int, t_sec: np.ndarray, suite: SensorSuite, rng, spoofer) -> dict:
    spec = suite.gnss
    sky = sample_sky(rng, spec.receiver_class, spec.cn0_mean_dbhz, spec.cn0_limits_dbhz)
    nominal = _nominal_cn0(n, sky, spec, rng)
    blocked = (
        _masking(n, sky.count, spec, rng)
        | _flicker(n, sky.count, spec, rng)
        | _not_yet_acquired(t_sec, sky.count, spec, rng)
    )
    capture = plan_capture(sky, spoofer, t_sec, spec, rng) if spoofer else None
    scale = spoofer.noise_scale if spoofer else 0.0
    vertical = np.array([1.0, 1.0, spec.vertical_factor])
    invalid, no_fix = glitch_masks(n, spec.glitch, rng)
    return {
        "sky": sky,
        "nominal_cn0": nominal,
        "blocked": blocked,
        "reference_cn0": float(nominal.mean()),
        "weaker_by_db": GPS_L1_MIN_RECEIVED_DBW - sky.per_satellite("min_received_dbw"),
        "chip_rate_hz": sky.per_satellite("chip_rate_hz"),
        "is_gps": sky.is_member(GPS.name),
        "full_sky_hdop": float(hdop_for_count(np.array(sky.count), 1.0)),
        "pos_err": _position_error(n, spec, rng, 1.0) * vertical,
        "vel_err": rng.normal(0.0, spec.vel_sigma_mps, (n, 2)),
        "capture": capture,
        "fake_pos_err": _position_error(n, spec, rng, scale) * vertical,
        "fake_vel_err": rng.normal(0.0, spec.vel_sigma_mps * scale, (n, 2)),
        "glitch_invalid": invalid,
        "glitch_no_fix": no_fix,
        "glitch_sats": rng.integers(0, GLITCH_MAX_SATS + 1, n).astype(float),
    }


def _position_error(n: int, spec, rng: np.random.Generator, scale: float) -> np.ndarray:
    """[n, 3] smoothed correlated error + a little white noise (as sensors.gnss._measured)."""
    columns = [
        moving_average(
            gauss_markov(
                rng, spec.pos_corr_sigma_m * scale, spec.pos_corr_tau_sec, SENSOR_DT_SEC, n
            ),
            POS_ERROR_SMOOTH_SAMPLES,
        )
        + white(rng, spec.pos_white_sigma_m * scale, n)
        for _ in range(3)
    ]
    return np.stack(columns, axis=1)


def _air_plan(n: int, t_sec: np.ndarray, suite: SensorSuite, rng: np.random.Generator) -> dict:
    spec = suite.air
    hard_iron = rng.uniform(-spec.mag_hard_iron_max_deg, spec.mag_hard_iron_max_deg)
    wander = gauss_markov(
        rng, spec.heading_wander_deg, spec.heading_wander_tau_sec, SENSOR_DT_SEC, n
    )
    drift = rng.uniform(-spec.baro_drift_max_mps, spec.baro_drift_max_mps)
    scale_error = rng.uniform(-spec.airspeed_scale_error_max, spec.airspeed_scale_error_max)
    return {
        "heading_err": hard_iron + wander + white(rng, spec.mag_noise_deg, n),
        "baro_err": drift * t_sec + white(rng, spec.baro_noise_m, n),
        "airspeed_noise": white(rng, spec.airspeed_noise_mps, n),
        "trim_sideslip_deg": float(
            rng.uniform(-spec.trim_sideslip_max_deg, spec.trim_sideslip_max_deg)
        ),
        "skid_gain_sec": float(rng.uniform(-spec.turn_skid_max_sec, spec.turn_skid_max_sec)),
        "aoa_trim_rad": math.radians(float(rng.uniform(*spec.trim_aoa_deg))),
        "airspeed_scale": 1.0 + float(scale_error),
        "airspeed_offset": float(
            rng.uniform(-spec.airspeed_offset_max_mps, spec.airspeed_offset_max_mps)
        ),
    }


def _imu_plan(n: int, suite: SensorSuite, rng: np.random.Generator) -> dict:
    spec = suite.imu
    root_rate = math.sqrt(SENSOR_RATE_HZ)
    body = np.stack([_accel_error(spec, rng, n, root_rate) for _ in range(3)], axis=1)
    gyro = (
        random_walk(
            rng, rng.normal(0, spec.gyro_bias_sigma_dps), spec.gyro_bias_walk_dps, SENSOR_DT_SEC, n
        )
        + white(rng, spec.gyro_noise_density_dps * root_rate, n)
        + white(rng, spec.gyro_vibration_dps, n)
    )
    leak = np.stack(
        [
            GRAVITY_MPS2
            * np.sin(
                np.radians(gauss_markov(rng, spec.tilt_error_deg, TILT_TAU_SEC, SENSOR_DT_SEC, n))
            )
            for _ in range(2)
        ],
        axis=1,
    )
    return {"imu_body": body, "gyro_err": gyro, "leak": leak}
