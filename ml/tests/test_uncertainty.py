"""Seed spread and bootstrap confidence intervals over flights."""

import numpy as np
import pytest

from sortie_ml.aggregate import detection_summary, false_alarm_summary
from sortie_ml.uncertainty import fraction_ci, mean_std, rate_ci


def test_mean_std_drops_missing_seeds():
    assert mean_std([1.0, 2.0, 3.0]) == {"mean": 2.0, "std": 1.0, "n": 3}
    assert mean_std([4.0, None]) == {"mean": 4.0, "std": 0.0, "n": 1}
    assert mean_std([None]) == {"mean": None, "std": None, "n": 0}


def test_rate_ci_brackets_the_rate_and_narrows_with_more_flights():
    rng = np.random.default_rng(0)
    hours = np.full(40, 0.1)
    counts = rng.poisson(0.5, 40)
    few = rate_ci(counts, hours)
    assert few["value"] == pytest.approx(counts.sum() / 4.0)
    assert few["ci_low"] <= few["value"] <= few["ci_high"] and few["flights"] == 40
    many = rate_ci(np.tile(counts, 25), np.tile(hours, 25))
    assert many["ci_high"] - many["ci_low"] < (few["ci_high"] - few["ci_low"]) / 3
    assert rate_ci(counts, hours) == few  # a fixed bootstrap seed: reproducible


def test_rate_ci_averages_seeds_per_flight_and_no_alarms_gives_a_zero_interval():
    hours = np.array([0.5, 0.5])
    two_seeds = rate_ci(np.array([[2, 0], [0, 0]]), hours)
    assert two_seeds["value"] == pytest.approx(1.0)
    quiet = rate_ci(np.zeros(5), np.ones(5))
    assert quiet["value"] == quiet["ci_low"] == quiet["ci_high"] == 0.0
    with pytest.raises(ValueError):
        rate_ci(np.zeros(3), np.ones(4))
    with pytest.raises(ValueError):
        rate_ci(np.zeros(0), np.zeros(0))


def test_fraction_ci_is_within_zero_one_and_contains_the_mean():
    hits = np.array([1] * 30 + [0] * 10)
    out = fraction_ci(hits)
    assert (
        out["value"] == pytest.approx(0.75) and 0.0 <= out["ci_low"] <= 0.75 <= out["ci_high"] <= 1
    )


def test_summaries_combine_seed_spread_with_the_flight_bootstrap():
    alarms = np.array([[1, 0, 0, 2], [0, 0, 0, 2], [1, 1, 0, 2]])
    hours = np.full(4, 0.25)
    out = false_alarm_summary(alarms, hours)
    assert out["mean"] == pytest.approx(np.mean([3, 2, 4])) and out["n"] == 3 and out["std"] > 0
    assert out["ci_low"] <= out["mean"] <= out["ci_high"] and out["hours"] == 1.0
    found = np.array([[True, True, False], [True, False, False]])
    detected = detection_summary(found)
    assert detected["mean"] == pytest.approx(0.5) and detected["flights"] == 3
    assert detection_summary(np.zeros((2, 0), dtype=bool))["flights"] == 0
    assert false_alarm_summary(np.zeros((1, 0)), np.zeros(0))["mean"] is None
