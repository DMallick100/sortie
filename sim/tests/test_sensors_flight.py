"""One labelled flight: deterministic by seed, labels consistent with the attack set up."""

import math

import numpy as np
import pytest

from sortie.sensors.channels import CHANNELS
from sortie.sensors.flight import simulate_flight
from sortie.sensors.scenario import (
    IN_DISTRIBUTION,
    NORMAL,
    OUT_OF_DISTRIBUTION,
    SPOOFED,
    ScenarioConfig,
    sample_route,
)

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


def test_spoofed_flight_is_normal_then_spoofed_from_its_onset():
    flight = simulate_flight(ROUTE, 0, 2, _config(SPOOFED), seed=1)
    onset = int(round(flight.meta.onset_sec * 10))
    assert set(flight.labels[:onset]) == {NORMAL}
    assert set(flight.labels[onset:]) == {SPOOFED}
    assert flight.meta.spoof_drift_mps >= IN_DISTRIBUTION.spoof_drift_mps[0]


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
    assert OUT_OF_DISTRIBUTION.spoof_drift_mps[1] < IN_DISTRIBUTION.spoof_drift_mps[0] + 0.5
