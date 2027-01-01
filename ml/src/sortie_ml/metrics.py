"""Scoring: per-window classification metrics and per-flight streaming metrics.

Streaming = what an operator would see: the detector runs every STREAM_STRIDE samples (1 s)
on the last 10 s. An ALARM is raised when the window is classified as an attack on
`persistence` consecutive evaluations (1 = every single non-normal call alarms).
- Detection latency: seconds from the attack onset (first labelled attack sample) to the first
  alarm of the correct class. A flight never alarmed correctly counts as missed.
- False alarms per flight-hour: alarm onsets (normal -> alarm transitions) on flights with no
  attack, divided by those flights' evaluated hours.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sortie.sensors.scenario import CLASS_NAMES, NORMAL

from sortie_ml.data import sliding_windows

STREAM_STRIDE = 10  # samples between detector runs (1 s at 10 Hz)
SECONDS_PER_HOUR = 3600.0

Predictor = Callable[[np.ndarray], np.ndarray]  # windows [K, T, C] -> class ids [K]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0))


def window_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "per_class": per_class,
        "macro_f1": macro_f1(y_true, y_pred),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def alarm_track(predictions: np.ndarray, persistence: int) -> np.ndarray:
    """Alarm class per evaluation (NORMAL = no alarm) after a k-in-a-row persistence filter."""
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    alarms = np.full(len(predictions), NORMAL, dtype=np.int64)
    run = 0
    for k, pred in enumerate(predictions):
        if pred == NORMAL:
            run = 0
        elif k > 0 and pred == predictions[k - 1]:
            run += 1
        else:
            run = 1
        if run >= persistence:
            alarms[k] = pred
    return alarms


def count_alarm_onsets(calls: np.ndarray, persistence: int) -> int:
    """alarm_onsets(alarm_track(calls, persistence)) without the Python loop.

    An alarm is up at evaluation k when calls[k-persistence+1 .. k] are the same attack class.
    Used where the count is needed thousands of times (threshold calibration).
    """
    if persistence < 1:
        raise ValueError("persistence must be >= 1")
    calls = np.asarray(calls)
    if len(calls) < persistence:
        return 0
    up = calls[persistence - 1 :] != NORMAL
    for back in range(1, persistence):
        up &= calls[persistence - 1 - back : len(calls) - back] == calls[persistence - 1 :]
    return int(up[0]) + int(np.sum(up[1:] & ~up[:-1]))


def alarm_onsets(alarms: np.ndarray) -> int:
    on = alarms != NORMAL
    return int(on[0]) + int(np.sum(on[1:] & ~on[:-1])) if len(on) else 0


def stream_predictions(
    series: np.ndarray, predict: Predictor, window: int, stride: int = STREAM_STRIDE
) -> tuple[np.ndarray, np.ndarray]:
    ends, windows = sliding_windows(series, window, stride)
    return ends, (predict(windows) if len(ends) else np.zeros(0, dtype=np.int64))


def flight_latency(
    ends: np.ndarray, alarms: np.ndarray, attack_class: int, onset_sec: float, rate_hz: float
) -> float | None:
    """Seconds from onset to the first correct alarm, or None if it never comes."""
    times = ends / rate_hz
    hits = np.flatnonzero((times >= onset_sec) & (alarms == attack_class))
    return float(times[hits[0]] - onset_sec) if len(hits) else None


def summarize_latency(latencies: list[float | None]) -> dict:
    found = np.array([x for x in latencies if x is not None])
    if len(latencies) == 0:
        return {"flights": 0}
    return {
        "flights": len(latencies),
        "detected_frac": float(len(found) / len(latencies)),
        "median_sec": float(np.median(found)) if len(found) else None,
        "p90_sec": float(np.percentile(found, 90)) if len(found) else None,
    }


def false_alarm_rate(alarm_counts: list[int], hours: float) -> dict:
    return {
        "alarms": int(sum(alarm_counts)),
        "flight_hours": float(hours),
        "per_flight_hour": float(sum(alarm_counts) / hours) if hours > 0 else None,
        "flights_with_alarm_frac": float(np.mean([c > 0 for c in alarm_counts]))
        if alarm_counts
        else None,
    }
