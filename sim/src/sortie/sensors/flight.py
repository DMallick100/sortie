"""One labelled flight: true trajectory -> sensors (+ optional attack) -> channels + labels.

`render` is the reusable core: given a true track, a SensorSuite, a seed and an optional
jammer or spoofer it returns channels and labels. Each sensor draws from its own random
stream, so two renders of the same flight and seed that differ only in the attacker share the
same IMU, air-data and wind noise (common random numbers: what an attack-parameter search
needs to compare attackers fairly). `simulate_flight` wraps it for the dataset generator.

Open loop: the attack changes what the sensors REPORT, not where the drone flies (Sortie's
autopilot follows the true position). A real spoofed drone would be steered off course,
which this does not model; see docs/nav-detector.md, Limitations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sortie.domain import Route
from sortie.sensors.air_data import AirDataReadings, simulate_air_data
from sortie.sensors.attacks import JAM_LABEL_DB, SPOOF_SCOPES, Jammer, Spoofer
from sortie.sensors.channels import RawSensors, build_channels
from sortie.sensors.constellations import RECEIVER_CLASS_NAMES
from sortie.sensors.gnss import GnssReadings, simulate_gnss
from sortie.sensors.imu import ImuReadings, simulate_imu
from sortie.sensors.sampling import SensorSuite, sample_jammer, sample_spoofer, sample_suite
from sortie.sensors.scenario import (
    JAMMED,
    NORMAL,
    SPOOFED,
    UNDETERMINED,
    ScenarioConfig,
    sample_class,
    sample_wind,
    uniform,
)
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack, fly_truth
from sortie.sensors.wind_field import simulate_wind_field
from sortie.vehicle import VehicleParams

NO_ONSET = math.nan
NO_SCOPE = -1
SENSOR_STREAMS = 4  # wind field, GNSS, air data, IMU


@dataclass(frozen=True)
class FlightMeta:
    mission_id: int
    flight_id: int
    attack_class: int  # what the flight was set up with (the labels say when it shows)
    onset_sec: float  # first sample labelled jammed/spoofed, NaN if the attack never shows
    duration_sec: float
    speed_mps: float
    wind_mps: float
    receiver_class: int  # index into constellations.RECEIVER_CLASS_NAMES
    sats_in_view: int
    gnss_rate_hz: float
    turbulence_mps: float
    jam_eirp_dbw: float = math.nan
    jam_standoff_m: float = math.nan
    spoof_drift_mps: float = math.nan
    spoof_ramp_sec: float = math.nan
    spoof_scope: int = NO_SCOPE  # index into attacks.SPOOF_SCOPES
    spoof_capture_sec: float = math.nan  # when the spoofer took its satellites (before onset)
    spoof_weight: float = math.nan  # mean share of counterfeit satellites while captured
    spoof_cn0_offset_db: float = math.nan


@dataclass(frozen=True, eq=False)
class FlightRecord:
    series: np.ndarray  # [N, len(CHANNELS)] float32
    labels: np.ndarray  # [N] int8, NORMAL / JAMMED / SPOOFED per sample
    meta: FlightMeta


@dataclass(frozen=True, eq=False)
class Rendered:
    series: np.ndarray  # [N, len(CHANNELS)] float32
    labels: np.ndarray  # [N] int8
    gnss: GnssReadings  # includes the labelling truth (spoof weight, jam degradation)


def render(
    truth: TruthTrack,
    suite: SensorSuite,
    seed: int | np.random.SeedSequence,
    jammer: Jammer | None = None,
    spoofer: Spoofer | None = None,
    transform: Callable[[RawSensors], RawSensors] | None = None,
) -> Rendered:
    """Sensors for one true flight. Deterministic in every argument."""
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    wind_rng, gnss_rng, air_rng, imu_rng = (
        np.random.default_rng(s) for s in sequence.spawn(SENSOR_STREAMS)
    )
    field = simulate_wind_field(truth, suite.wind_field, wind_rng)
    gnss = simulate_gnss(truth, suite.gnss, gnss_rng, jammer, spoofer)
    air = simulate_air_data(truth, suite.air, field, air_rng)
    raw = _raw_sensors(gnss, simulate_imu(truth, suite.imu, imu_rng), air)
    if transform is not None:  # e.g. benign sensor faults; labels stay simulator truth
        raw = transform(raw)
    return Rendered(series=build_channels(raw), labels=label_samples(gnss), gnss=gnss)


def simulate_flight(
    route: Route,
    mission_id: int,
    flight_id: int,
    config: ScenarioConfig,
    seed: int,
    transform: Callable[[RawSensors], RawSensors] | None = None,
) -> FlightRecord:
    """Deterministic in (route, ids, config, seed)."""
    sequence = np.random.SeedSequence([seed, mission_id, flight_id])
    setup_seed, sensor_seed = sequence.spawn(2)
    rng = np.random.default_rng(setup_seed)
    speed, wind = uniform(rng, config.speed_mps), sample_wind(rng, config)
    attack_class = sample_class(rng, config)
    truth = fly_truth(route, VehicleParams(cruise_speed_mps=speed), wind)
    suite = sample_suite(rng, config)
    onset = uniform(rng, config.onset_frac) * truth.duration_sec
    jammer = sample_jammer(rng, config, truth, onset) if attack_class == JAMMED else None
    spoofer = sample_spoofer(rng, config, onset) if attack_class == SPOOFED else None
    rendered = render(truth, suite, sensor_seed, jammer, spoofer, transform)
    meta = FlightMeta(
        mission_id=mission_id,
        flight_id=flight_id,
        attack_class=attack_class,
        onset_sec=_first_attack_sec(truth, rendered.labels),
        duration_sec=truth.duration_sec,
        speed_mps=speed,
        wind_mps=math.hypot(wind.north_mps, wind.east_mps),
        receiver_class=RECEIVER_CLASS_NAMES.index(suite.gnss.receiver_class),
        sats_in_view=rendered.gnss.sats_in_view,
        gnss_rate_hz=suite.gnss.rate_hz,
        turbulence_mps=suite.wind_field.turbulence_sigma_mps,
        **_attack_meta(truth, jammer, spoofer, rendered.gnss),
    )
    return FlightRecord(series=rendered.series, labels=rendered.labels, meta=meta)


def _raw_sensors(gnss: GnssReadings, imu: ImuReadings, air: AirDataReadings) -> RawSensors:
    return RawSensors(
        dt_sec=SENSOR_DT_SEC,
        fix=gnss.fix,
        num_sats=gnss.num_sats,
        cn0_mean=gnss.cn0_mean,
        cn0_std=gnss.cn0_std,
        cn0_gap=gnss.cn0_gap,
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
    """Per-sample class.

    SPOOFED once the spoofer has pulled the position past the alert limit, UNDETERMINED while
    it holds satellites but has not (yet), JAMMED while interference costs >= 3 dB of C/N0.
    """
    jammed = gnss.jam_degradation_db >= JAM_LABEL_DB
    labels = np.where(jammed, JAMMED, NORMAL)
    labels = np.where(gnss.spoof_weight > 0, UNDETERMINED, labels)
    return np.where(gnss.spoofed, SPOOFED, labels).astype(np.int8)


def _first_attack_sec(truth: TruthTrack, labels: np.ndarray) -> float:
    hits = np.flatnonzero(labels > NORMAL)
    return float(truth.t_sec[hits[0]]) if len(hits) else NO_ONSET


def _attack_meta(
    truth: TruthTrack, jammer: Jammer | None, spoofer: Spoofer | None, gnss: GnssReadings
) -> dict[str, float]:
    if jammer is not None:
        closest = np.hypot(truth.north_m - jammer.north_m, truth.east_m - jammer.east_m).min()
        return {"jam_eirp_dbw": jammer.eirp_dbw, "jam_standoff_m": float(closest)}
    if spoofer is not None:
        held = gnss.spoof_weight[gnss.spoof_weight > 0]
        return {
            "spoof_capture_sec": spoofer.on_sec,
            "spoof_drift_mps": spoofer.drift_mps,
            "spoof_ramp_sec": spoofer.ramp_sec,
            "spoof_scope": SPOOF_SCOPES.index(spoofer.scope),
            "spoof_weight": float(held.mean()) if len(held) else 0.0,
            "spoof_cn0_offset_db": spoofer.cn0_offset_db,
        }
    return {}
