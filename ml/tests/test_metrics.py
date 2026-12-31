"""Alarm logic, latency and false-alarm accounting."""

import numpy as np
import pytest

from sortie_ml.metrics import (
    alarm_onsets,
    alarm_track,
    false_alarm_rate,
    flight_latency,
    stream_predictions,
    summarize_latency,
    window_metrics,
)


def test_persistence_needs_k_same_class_calls_in_a_row():
    preds = np.array([0, 1, 0, 1, 1, 1, 2, 2, 0])
    assert alarm_track(preds, 1).tolist() == [0, 1, 0, 1, 1, 1, 2, 2, 0]
    assert alarm_track(preds, 3).tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0]
    with pytest.raises(ValueError):
        alarm_track(preds, 0)


def test_alarm_onsets_count_rising_edges():
    assert alarm_onsets(np.array([1, 1, 0, 2, 0, 0, 1])) == 3
    assert alarm_onsets(np.array([], dtype=int)) == 0


def test_latency_is_first_correct_alarm_after_onset():
    ends = np.arange(99, 1000, 10)  # every second from t = 9.9 s
    alarms = np.zeros(len(ends), dtype=int)
    alarms[5] = 2  # before onset: ignored
    alarms[30] = 1  # wrong class
    alarms[40] = 2
    latency = flight_latency(ends, alarms, attack_class=2, onset_sec=30.0, rate_hz=10.0)
    assert latency == pytest.approx(ends[40] / 10.0 - 30.0)
    assert flight_latency(ends, np.zeros(len(ends), int), 2, 30.0, 10.0) is None


def test_latency_and_false_alarm_summaries():
    summary = summarize_latency([1.0, 3.0, None, 2.0])
    assert summary["detected_frac"] == 0.75 and summary["median_sec"] == 2.0
    assert summarize_latency([]) == {"flights": 0}
    assert summarize_latency([None])["median_sec"] is None
    rate = false_alarm_rate([0, 2, 1], hours=1.5)
    assert rate["per_flight_hour"] == pytest.approx(2.0)
    assert rate["flights_with_alarm_frac"] == pytest.approx(2 / 3)
    assert false_alarm_rate([], 0.0)["per_flight_hour"] is None


def test_window_metrics_shape():
    report = window_metrics(np.array([0, 1, 2, 2]), np.array([0, 1, 2, 0]))
    assert report["per_class"]["spoofed"]["recall"] == 0.5
    assert report["confusion"][2] == [1, 0, 1]


def test_stream_predictions_runs_the_predictor_per_window():
    series = np.zeros((300, 3), np.float32)
    ends, preds = stream_predictions(series, lambda w: np.ones(len(w), int), 100)
    assert len(ends) == len(preds) == 21
    ends, preds = stream_predictions(series[:10], lambda w: np.ones(len(w), int), 100)
    assert len(preds) == 0
