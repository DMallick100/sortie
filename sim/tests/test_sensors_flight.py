"""One labelled flight: deterministic by seed, labels consistent with the attack set up."""

import math

import numpy as np
import pytest

from sortie.disturbance import CALM_AIR
from sortie.sensors.attacks import Spoofer
from sortie.sensors.channels import CHANNELS
from sortie.sensors.constellations import RECEIVER_CLASS_NAMES
from sortie.sensors.flight import render, simulate_flight
from sortie.sensors.sampling import sample_suite
from sortie.sensors.scenario import (
    ABLATIONS,
    IN_DISTRIBUTION,
    NORMAL,
    OUT_OF_DISTRIBUTION,
    PRESETS,
    SPOOFED,
    UNDETERMINED,
    ScenarioConfig,
    sample_route,
)
from sortie.sensors.truth import fly_truth
from sortie.vehicle import VehicleParams

ROUTE = sample_route(np.random.default_rng(0), IN_DISTRIBUTION, "m0")


def _config(attack: int) -> ScenarioConfig:
    weights = [0.0, 0.0, 0.0]
    weights[attack] = 1.0
    return ScenarioConfig(class_weights=tuple(weights))


def test_same_seed_same_flight_and_different_seed_differs():
    a = simulate_flight(ROUTE, 0, 0, IN_DISTRIBUTION, seed=11)
    b = simulate_flight(ROUTE, 0, 0, IN_DISTRIBUTION, seed=11)
    c = simulate_flight(ROUTE, 0, 0, IN_DISTRIBUTION, seed=12)
    assert np.array_equal(a.series, b.series) and np.array_equal(a.labels, b.labels)
    assert repr(a.meta) == repr(b.meta)  # NaN-safe: nan != nan
    assert not np.array_equal(a.series, c.series)


def test_normal_flight_is_all_normal_with_no_onset():
    flight = simulate_flight(ROUTE, 0, 1, _config(NORMAL), seed=1)
    assert flight.series.shape == (len(flight.labels), len(CHANNELS))
    assert set(flight.labels) == {NORMAL} and math.isnan(flight.meta.onset_sec)


def test_spoofed_flight_is_normal_then_undetermined_then_spoofed_from_its_onset():
    config = ScenarioConfig(class_weights=(0, 0, 1), spoof_gps_only_prob=0.0)
    flight = simulate_flight(ROUTE, 0, 2, config, seed=1)
    capture = int(round(flight.meta.spoof_capture_sec * 10))
    onset = int(round(flight.meta.onset_sec * 10))
    assert capture < onset
    assert set(flight.labels[:capture]) == {NORMAL}
    assert set(flight.labels[capture + 1 : onset]) == {UNDETERMINED}
    assert set(flight.labels[onset:]) == {SPOOFED}
    assert flight.meta.spoof_drift_mps >= IN_DISTRIBUTION.spoof_drift_mps[0]
    assert flight.meta.spoof_weight == 1.0


def test_strong_close_jammer_produces_jammed_samples_and_metadata():
    config = ScenarioConfig(
        class_weights=(0, 1, 0), jam_eirp_dbw=(-20, -20), jam_standoff_m=(100, 100)
    )
    flight = simulate_flight(ROUTE, 0, 3, config, seed=1)
    assert (flight.labels == 1).sum() > 100
    assert flight.meta.jam_standoff_m <= 100.5 and not math.isnan(flight.meta.onset_sec)


def test_scenario_validation_and_ood_shift():
    with pytest.raises(ValueError):
        ScenarioConfig(class_weights=(0, 0, 0))
    with pytest.raises(ValueError):
        ScenarioConfig(speed_mps=(20.0, 10.0))
    with pytest.raises(ValueError, match="probability"):
        ScenarioConfig(glitch_prob=1.5)
    with pytest.raises(ValueError, match="receiver"):
        ScenarioConfig(receiver_weights=(1.0, 1.0))
    assert OUT_OF_DISTRIBUTION.spoof_drift_mps[1] <= IN_DISTRIBUTION.spoof_drift_mps[0]
    assert OUT_OF_DISTRIBUTION.turbulence_sigma_mps[0] >= IN_DISTRIBUTION.turbulence_sigma_mps[1]
    assert OUT_OF_DISTRIBUTION.spoof_loud_prob == 0.0  # every OOD spoofer looks normal in C/N0


def test_each_ablation_removes_exactly_one_ingredient():
    gps_only = simulate_flight(ROUTE, 0, 4, PRESETS["abl_gps_only"], seed=2)
    assert gps_only.meta.receiver_class == RECEIVER_CLASS_NAMES.index("gps_only")
    assert PRESETS["abl_no_glitch"].glitch_prob == 0.0
    assert PRESETS["abl_clean_air"].heading_wander_deg == (0.0, 0.0)
    for name, config in ABLATIONS.items():
        changed = {k for k, v in vars(config).items() if v != getattr(IN_DISTRIBUTION, k)}
        assert changed, name
        assert not changed & {"class_weights", "spoof_drift_mps", "jam_eirp_dbw"}  # same attackers


def test_receiver_class_is_randomized_across_flights():
    seen = {
        simulate_flight(ROUTE, 0, i, _config(NORMAL), seed=3).meta.receiver_class for i in range(25)
    }
    assert seen == set(range(len(RECEIVER_CLASS_NAMES)))


def test_render_shares_air_and_imu_noise_between_attackers_and_is_deterministic():
    truth = fly_truth(ROUTE, VehicleParams(cruise_speed_mps=16.0), CALM_AIR)
    suite = sample_suite(np.random.default_rng(1), IN_DISTRIBUTION)
    spoofer = Spoofer(on_sec=30.0, drift_mps=3.0, drift_dir_deg=45.0, ramp_sec=10.0)
    clean, again = render(truth, suite, 9), render(truth, suite, 9)
    attacked = render(truth, suite, 9, spoofer=spoofer)
    assert np.array_equal(clean.series, again.series)
    for name in ("imu_acc_n", "imu_yaw_rate", "airspeed", "mag_heading_sin", "baro_dalt"):
        column = CHANNELS.index(name)
        assert np.array_equal(clean.series[:, column], attacked.series[:, column])
    assert not np.array_equal(clean.series, attacked.series)
    assert set(clean.labels) == {NORMAL} and SPOOFED in set(attacked.labels.tolist())
    assert not np.array_equal(clean.series, render(truth, suite, 10).series)
