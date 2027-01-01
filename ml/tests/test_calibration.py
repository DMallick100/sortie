"""Decision rule, vectorized alarm counting and threshold calibration to a false-alarm budget."""

import numpy as np
import pytest

from sortie_ml.calibration import THRESHOLD_GRID, alarm_rate, calibrate, pick_threshold
from sortie_ml.data import clean_window_mask, load_dataset
from sortie_ml.evaluation import Detector, decide, predict_all, proba_all
from sortie_ml.metrics import alarm_onsets, alarm_track, count_alarm_onsets


def test_decide_is_argmax_at_zero_and_demotes_weak_attack_calls():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.05, 0.05, 0.9], [0.4, 0.35, 0.25]])
    assert decide(probs, 0.0).tolist() == [0, 1, 2, 0]
    assert decide(probs, 0.6).tolist() == [0, 0, 2, 0]
    assert decide(probs, 0.95).tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError):
        Detector("bad", lambda w, f: w, threshold=1.5)


def test_vectorized_alarm_count_matches_the_reference_loop():
    rng = np.random.default_rng(0)
    for persistence in (1, 2, 3):
        for _ in range(200):
            calls = rng.choice(3, size=int(rng.integers(0, 40)), p=[0.5, 0.25, 0.25])
            expected = alarm_onsets(alarm_track(calls, persistence))
            assert count_alarm_onsets(calls, persistence) == expected
    assert count_alarm_onsets(np.array([2, 2, 2, 1, 1, 1]), 3) == 2  # a class flip restarts it
    with pytest.raises(ValueError):
        count_alarm_onsets(np.zeros(3), 0)


def _noisy_flights(rng: np.random.Generator, n: int = 30) -> list[np.ndarray]:
    """Attack-free flights on which P(spoofed) wanders up to ~0.8."""
    flights = []
    for _ in range(n):
        p_spoof = np.clip(rng.normal(0.35, 0.2, 200), 0.0, 0.98)
        flights.append(np.stack([1 - p_spoof, np.zeros(200), p_spoof], axis=1))
    return flights


def test_alarm_rate_falls_as_the_threshold_rises_and_the_pick_meets_the_budget():
    flights = _noisy_flights(np.random.default_rng(1))
    hours = 30 * 200 / 3600.0
    rates = [alarm_rate(flights, t, hours) for t in THRESHOLD_GRID]
    assert rates[0] > 20.0 and rates[-1] == 0.0  # (not monotone: a threshold can split an alarm)
    threshold, rate = pick_threshold(flights, hours, target=5.0)
    assert rate <= 5.0 and threshold > 0.0
    assert alarm_rate(flights, THRESHOLD_GRID[THRESHOLD_GRID.index(threshold) - 1], hours) > 5.0
    always = [np.tile([0.0, 0.0, 1.0], (50, 1))]
    assert pick_threshold(always, 1.0, target=0.5) == (THRESHOLD_GRID[-1], 1.0)
    with pytest.raises(ValueError):
        alarm_rate(flights, 0.5, 0.0)


def test_calibrate_returns_new_detectors_and_shared_models_run_once(tiny_dirs):
    data = load_dataset(tiny_dirs[0])
    calls = {"n": 0}

    def jumpy(windows: np.ndarray, _features: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        p = np.clip(np.abs(windows[:, -1, 5]) / 20.0, 0.0, 0.97)  # some arbitrary channel
        return np.stack([1 - p, np.zeros(len(p)), p], axis=1)

    original = Detector("jumpy", jumpy)
    (calibrated,), info = calibrate(data, np.arange(data.n_flights), [original], target=1.0)
    assert original.threshold == 0.0 and calibrated.name == "jumpy"
    assert info["jumpy"]["threshold"] == calibrated.threshold
    assert info["jumpy"]["val_false_alarms_per_hour"] <= 1.0 or calibrated.threshold == 0.999
    calls["n"] = 0
    windows = np.zeros((5, 100, data.series.shape[1]), np.float32)
    both = proba_all([original, calibrated], windows)
    assert calls["n"] == 1 and np.array_equal(both["jumpy"], both["jumpy"])
    assert set(predict_all([original], windows)["jumpy"].tolist()) == {0}
    with pytest.raises(ValueError):
        calibrate(data, np.arange(data.n_flights), [original], target=0.0)


def test_undetermined_windows_are_not_clean():
    labels = np.array([0, -1, -1, 2], dtype=np.int8)
    frac = np.array([0.0, 0.5, 1.0, 1.0], dtype=np.float32)
    assert clean_window_mask(labels, frac).tolist() == [True, False, False, True]
