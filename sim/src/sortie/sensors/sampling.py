"""Draw one flight's sensors, air mass and attacker from a ScenarioConfig.

Everything random about a flight other than its route and the noise itself is decided here,
so a caller (the dataset generator, or an adversary searching for a spoofer that evades the
detector) can also build a SensorSuite or a Spoofer by hand and pass it to flight.render.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from sortie.sensors.air_data import AirDataSpec
from sortie.sensors.attacks import SPOOF_SCOPES, Jammer, Spoofer
from sortie.sensors.constellations import RECEIVER_CLASS_NAMES
from sortie.sensors.gnss import GNSS_RATES_HZ, GnssSpec
from sortie.sensors.gnss_glitch import GlitchSpec
from sortie.sensors.imu import ImuSpec
from sortie.sensors.scenario import ScenarioConfig, uniform
from sortie.sensors.truth import TruthTrack
from sortie.sensors.wind_field import WindFieldSpec

JAMMER_ALT_M = 2.0  # a ground-level transmitter
# The drone passes abeam the jammer somewhere in this fraction of the flight left after switch-on.
JAMMER_APPROACH_FRAC: tuple[float, float] = (0.2, 0.9)
HDOP_REPORT_STEP = 0.1
SECONDS_PER_MINUTE = 60.0
TURN_SKID_MAX_SEC = 0.3  # up to 0.3 deg of sideslip per deg/s of yaw rate (assumption)


@dataclass(frozen=True)
class SensorSuite:
    """Every per-flight sensor and air-mass parameter."""

    gnss: GnssSpec
    imu: ImuSpec
    air: AirDataSpec
    wind_field: WindFieldSpec


def sample_suite(rng: np.random.Generator, config: ScenarioConfig) -> SensorSuite:
    return SensorSuite(
        gnss=_gnss_spec(rng, config),
        imu=ImuSpec().scaled(uniform(rng, config.imu_grade)),
        air=_air_spec(rng, config),
        wind_field=WindFieldSpec(
            slow_sigma_mps=uniform(rng, config.wind_slow_sigma_mps),
            front_rate_per_sec=uniform(rng, config.fronts_per_min) / SECONDS_PER_MINUTE,
            front_step_mps=config.front_step_mps,
            turbulence_sigma_mps=uniform(rng, config.turbulence_sigma_mps),
            turbulence_length_m=uniform(rng, config.turbulence_length_m),
        ),
    )


def _gnss_spec(rng: np.random.Generator, config: ScenarioConfig) -> GnssSpec:
    weights = np.asarray(config.receiver_weights, dtype=float)
    receiver = RECEIVER_CLASS_NAMES[int(rng.choice(len(weights), p=weights / weights.sum()))]
    hiccups = rng.random() < config.glitch_prob
    glitch_rate = uniform(rng, config.glitch_per_min) / SECONDS_PER_MINUTE
    pos_latency = uniform(rng, config.gnss_pos_latency_sec)
    return GnssSpec(
        pos_latency_sec=pos_latency,
        vel_latency_sec=pos_latency + uniform(rng, config.gnss_vel_extra_latency_sec),
        late_frac=uniform(rng, config.late_sat_frac),
        receiver_class=receiver,
        cn0_mean_dbhz=uniform(rng, config.sky_cn0_dbhz),
        hdop_geometry=uniform(rng, config.hdop_geometry),
        hdop_step=HDOP_REPORT_STEP if rng.random() < config.hdop_step_prob else 0.0,
        pos_corr_sigma_m=uniform(rng, config.pos_corr_sigma_m),
        pos_white_sigma_m=uniform(rng, config.pos_white_sigma_m),
        vel_sigma_mps=uniform(rng, config.gnss_vel_sigma_mps),
        masking_rate_per_sec=uniform(rng, config.masking_per_min) / SECONDS_PER_MINUTE,
        flicker_frac=uniform(rng, config.flicker_frac),
        flicker_dwell_sec=uniform(rng, config.flicker_dwell_sec),
        rate_hz=GNSS_RATES_HZ[0] if rng.random() < config.gnss_5hz_prob else GNSS_RATES_HZ[1],
        glitch=GlitchSpec(
            rate_per_sec=glitch_rate if hiccups else 0.0,
            hdop_sentinel=float(rng.choice((99.99, 9999.0))),
        ),
    )


def _air_spec(rng: np.random.Generator, config: ScenarioConfig) -> AirDataSpec:
    return replace(
        AirDataSpec(),
        mag_hard_iron_max_deg=uniform(rng, config.heading_bias_max_deg),
        heading_wander_deg=uniform(rng, config.heading_wander_deg),
        baro_noise_m=uniform(rng, config.baro_noise_m),
        airspeed_noise_mps=uniform(rng, config.airspeed_noise_mps),
        airspeed_scale_error_max=uniform(rng, config.airspeed_scale_error_max),
        airspeed_offset_max_mps=uniform(rng, config.airspeed_offset_max_mps),
        trim_sideslip_max_deg=uniform(rng, config.trim_sideslip_max_deg),
        turn_skid_max_sec=TURN_SKID_MAX_SEC,
    )


def sample_jammer(
    rng: np.random.Generator, config: ScenarioConfig, truth: TruthTrack, on_sec: float
) -> Jammer:
    """Beside the track, abeam a point the drone reaches after the jammer switches on."""
    first = int(np.searchsorted(truth.t_sec, on_sec))
    rest = truth.n - 1 - first
    k = first + int(rest * uniform(rng, JAMMER_APPROACH_FRAC))
    side = math.radians(float(truth.heading_deg[k]) + (90.0 if rng.random() < 0.5 else -90.0))
    standoff = uniform(rng, config.jam_standoff_m)
    return Jammer(
        north_m=float(truth.north_m[k]) + standoff * math.cos(side),
        east_m=float(truth.east_m[k]) + standoff * math.sin(side),
        alt_m=JAMMER_ALT_M,
        eirp_dbw=uniform(rng, config.jam_eirp_dbw),
        on_sec=on_sec,
        q_factor=uniform(rng, config.jam_q),
    )


def sample_spoofer(rng: np.random.Generator, config: ScenarioConfig, on_sec: float) -> Spoofer:
    loud = rng.random() < config.spoof_loud_prob
    offset = config.spoof_loud_offset_db if loud else config.spoof_matched_offset_db
    spread = config.spoof_loud_spread_db if loud else config.spoof_matched_spread_db
    low, high = config.spoof_sats_dropped
    return Spoofer(
        on_sec=on_sec,
        drift_mps=uniform(rng, config.spoof_drift_mps),
        drift_dir_deg=uniform(rng, (0.0, 360.0)),
        ramp_sec=uniform(rng, config.spoof_ramp_sec),
        scope=SPOOF_SCOPES[0] if rng.random() < config.spoof_gps_only_prob else SPOOF_SCOPES[1],
        cn0_offset_db=uniform(rng, offset),
        cn0_spread_db=uniform(rng, spread),
        sats_dropped=int(rng.integers(low, high + 1)),
        noise_scale=uniform(rng, config.spoof_noise_scale),
    )
