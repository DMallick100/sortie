"""One labelled flight: true trajectory -> sensors (+ optional attack) -> channels + labels.

Open loop: the attack changes what the sensors REPORT, not where the drone flies (Sortie's
autopilot follows the true position). A real spoofed drone would be steered off course,
which this does not model; see docs/nav-detector.md, Limitations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from sortie.domain import Route
from sortie.sensors.air_data import AirDataReadings, AirDataSpec, simulate_air_data
from sortie.sensors.attacks import JAM_LABEL_DB, Jammer, Spoofer
from sortie.sensors.channels import RawSensors, build_channels
from sortie.sensors.gnss import GnssReadings, GnssSpec, simulate_gnss
from sortie.sensors.imu import ImuReadings, ImuSpec, simulate_imu
from sortie.sensors.scenario import (
    JAMMED,
    NORMAL,
    SPOOFED,
    ScenarioConfig,
    sample_class,
    sample_wind,
    uniform,
)
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack, fly_truth
from sortie.vehicle import VehicleParams

JAMMER_ALT_M = 2.0  # a ground-level transmitter
# The drone passes abeam the jammer somewhere in this fraction of the flight left after switch-on.
JAMMER_APPROACH_FRAC: tuple[float, float] = (0.2, 0.9)
NO_ONSET = math.nan


@dataclass(frozen=True)
class FlightMeta:
    mission_id: int
    flight_id: int
    attack_class: int  # what the flight was set up with (the labels say when it shows)
    onset_sec: float  # first labelled attack sample, NaN if the attack never shows
    duration_sec: float
    speed_mps: float
    wind_mps: float
    imu_grade: float
    jam_eirp_dbw: float = math.nan
    jam_standoff_m: float = math.nan
    spoof_drift_mps: float = math.nan
    spoof_ramp_sec: float = math.nan


@dataclass(frozen=True, eq=False)
class FlightRecord:
    series: np.ndarray  # [N, len(CHANNELS)] float32
    labels: np.ndarray  # [N] int8, NORMAL / JAMMED / SPOOFED per sample
    meta: FlightMeta


def simulate_flight(
    route: Route, mission_id: int, flight_id: int, config: ScenarioConfig, seed: int
) -> FlightRecord:
    """Deterministic in (route, ids, config, seed)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, mission_id, flight_id]))
    speed, wind = uniform(rng, config.speed_mps), sample_wind(rng, config)
    attack_class = sample_class(rng, config)
    truth = fly_truth(route, VehicleParams(cruise_speed_mps=speed), wind)
    grade = uniform(rng, config.imu_grade)
    gnss_spec = replace(GnssSpec(), cn0_mean_dbhz=uniform(rng, config.sky_cn0_dbhz))
    air_spec = replace(AirDataSpec(), turbulence_sigma_mps=uniform(rng, config.gust_sigma_mps))
    onset = uniform(rng, config.onset_frac) * truth.duration_sec
    jammer = _jammer(rng, config, truth, onset) if attack_class == JAMMED else None
    spoofer = _spoofer(rng, config, onset) if attack_class == SPOOFED else None
    gnss = simulate_gnss(truth, gnss_spec, rng, jammer, spoofer)
    air = simulate_air_data(truth, air_spec, rng)
    raw = _raw_sensors(gnss, simulate_imu(truth, ImuSpec().scaled(grade), rng), air)
    labels = label_samples(gnss)
    meta = FlightMeta(
        mission_id=mission_id,
        flight_id=flight_id,
        attack_class=attack_class,
        onset_sec=_first_attack_sec(truth, labels),
        duration_sec=truth.duration_sec,
        speed_mps=speed,
        wind_mps=math.hypot(wind.north_mps, wind.east_mps),
        imu_grade=grade,
        **_attack_meta(truth, jammer, spoofer),
    )
    return FlightRecord(series=build_channels(raw), labels=labels, meta=meta)


def _raw_sensors(gnss: GnssReadings, imu: ImuReadings, air: AirDataReadings) -> RawSensors:
    return RawSensors(
        dt_sec=SENSOR_DT_SEC,
        fix=gnss.fix,
        num_sats=gnss.num_sats,
        cn0_mean=gnss.cn0_mean,
        cn0_std=gnss.cn0_std,
        hdop=gnss.hdop,
        pos_n=gnss.pos_n,
        pos_e=gnss.pos_e,
        alt_gnss=gnss.alt_m,
        vel_n=gnss.vel_n,
        vel_e=gnss.vel_e,
        acc_n=imu.acc_n,
        acc_e=imu.acc_e,
        acc_d=imu.acc_d,
        yaw_rate_dps=imu.yaw_rate_dps,
        mag_heading_deg=air.mag_heading_deg,
        baro_alt=air.baro_alt_m,
        airspeed=air.airspeed_mps,
    )


def label_samples(gnss: GnssReadings) -> np.ndarray:
    """Spoofed while the spoofer holds the receiver; jammed while interference costs >= 3 dB."""
    jammed = gnss.jam_degradation_db >= JAM_LABEL_DB
    return np.where(gnss.spoofed, SPOOFED, np.where(jammed, JAMMED, NORMAL)).astype(np.int8)


def _jammer(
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


def _spoofer(rng: np.random.Generator, config: ScenarioConfig, on_sec: float) -> Spoofer:
    return Spoofer(
        on_sec=on_sec,
        drift_mps=uniform(rng, config.spoof_drift_mps),
        drift_dir_deg=uniform(rng, (0.0, 360.0)),
        ramp_sec=uniform(rng, config.spoof_ramp_sec),
        cn0_level_dbhz=uniform(rng, config.spoof_cn0_dbhz),
        cn0_spread_db=uniform(rng, config.spoof_spread_db),
        num_sats=int(rng.integers(config.spoof_sats[0], config.spoof_sats[1] + 1)),
        hdop=uniform(rng, config.spoof_hdop),
        noise_scale=uniform(rng, config.spoof_noise_scale),
    )


def _first_attack_sec(truth: TruthTrack, labels: np.ndarray) -> float:
    hits = np.flatnonzero(labels != NORMAL)
    return float(truth.t_sec[hits[0]]) if len(hits) else NO_ONSET


def _attack_meta(
    truth: TruthTrack, jammer: Jammer | None, spoofer: Spoofer | None
) -> dict[str, float]:
    if jammer is not None:
        closest = np.hypot(truth.north_m - jammer.north_m, truth.east_m - jammer.east_m).min()
        return {"jam_eirp_dbw": jammer.eirp_dbw, "jam_standoff_m": float(closest)}
    if spoofer is not None:
        return {"spoof_drift_mps": spoofer.drift_mps, "spoof_ramp_sec": spoofer.ramp_sec}
    return {}
