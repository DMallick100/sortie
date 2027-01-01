"""Run fitted detectors over a dataset: window metrics and streaming (latency / false alarms)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sortie.sensors.features import hand_features
from sortie.sensors.scenario import CLASS_NAMES, NORMAL

from sortie_ml.baseline import FeatureModel
from sortie_ml.cnn import WindowCNN, predict_proba
from sortie_ml.data import Dataset, channel_columns, gather, sliding_windows
from sortie_ml.metrics import (
    STREAM_STRIDE,
    alarm_onsets,
    alarm_track,
    false_alarm_rate,
    flight_latency,
    summarize_latency,
    window_metrics,
)

PERSISTENCE_LEVELS = (1, 3)
BATCH_WINDOWS = 20_000
ARGMAX = 0.0  # threshold 0 = plain argmax, the milestone-1 decision rule

# windows_full [K, T, all channels], features [K, F] -> class probabilities [K, 3]
Proba = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Detector:
    """A fitted model plus its decision rule.

    The call is the most likely class, except that an attack call (jammed / spoofed) needs a
    probability of at least `threshold`; below it the window is called normal. Raising the
    threshold trades missed attacks for fewer false alarms (calibration.py picks it).
    """

    name: str
    proba: Proba
    threshold: float = ARGMAX

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be a probability")


def decide(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Class ids from probabilities under a Detector's decision rule."""
    calls = probs.argmax(axis=1)
    weak = (calls != NORMAL) & (probs.max(axis=1) < threshold)
    return np.where(weak, NORMAL, calls)


def feature_detector(name: str, model: FeatureModel) -> Detector:
    columns = list(model.feature_columns)

    def proba(_windows: np.ndarray, feats: np.ndarray) -> np.ndarray:
        fitted = model.model
        out = np.zeros((len(feats), len(CLASS_NAMES)))
        out[:, np.asarray(fitted.classes_, dtype=int)] = fitted.predict_proba(feats[:, columns])
        return out  # a class absent from training keeps probability 0

    return Detector(name, proba)


def cnn_detector(name: str, model: WindowCNN, channels: tuple[str, ...]) -> Detector:
    columns = channel_columns(channels)
    return Detector(name, lambda windows, _f: predict_proba(model, windows[:, :, columns]))


def proba_all(detectors: list[Detector], windows_full: np.ndarray) -> dict[str, np.ndarray]:
    """Every detector's class probabilities [K, 3].

    Batched so hand features never blow up memory; detectors that share a model (the same
    `proba` callable under different thresholds) run it once.
    """
    out: dict[str, list[np.ndarray]] = {d.name: [] for d in detectors}
    for start in range(0, len(windows_full), BATCH_WINDOWS):
        batch = windows_full[start : start + BATCH_WINDOWS]
        feats = hand_features(batch)
        cache: dict[int, np.ndarray] = {}
        for d in detectors:
            if id(d.proba) not in cache:
                cache[id(d.proba)] = np.asarray(d.proba(batch, feats))
            out[d.name].append(cache[id(d.proba)])
    empty = np.zeros((0, len(CLASS_NAMES)))
    return {k: np.concatenate(v) if v else empty for k, v in out.items()}


def predict_all(detectors: list[Detector], windows_full: np.ndarray) -> dict[str, np.ndarray]:
    """Every detector's class ids [K] under its own threshold."""
    probs = proba_all(detectors, windows_full)
    return {d.name: decide(probs[d.name], d.threshold) for d in detectors}


def evaluate_windows(
    data: Dataset, window_ids: np.ndarray, detectors: list[Detector]
) -> dict[str, dict]:
    all_channels = tuple(data.meta["channels"])
    predictions = {d.name: [] for d in detectors}
    for start in range(0, len(window_ids), BATCH_WINDOWS):
        chunk = gather(data, window_ids[start : start + BATCH_WINDOWS], all_channels)
        for name, pred in predict_all(detectors, chunk).items():
            predictions[name].append(pred)
    truth = data.win_label[window_ids]
    return {
        name: window_metrics(truth, np.concatenate(p) if p else np.zeros(0, np.int64))
        for name, p in predictions.items()
    }


def evaluate_streaming(
    data: Dataset, flights: np.ndarray, detectors: list[Detector]
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """(report, per_flight). The report has latency per attack class and false alarms per hour
    at each persistence level; per_flight has the raw per-flight outcomes behind it (see
    `_per_flight_arrays`), which the bootstrap confidence intervals resample.
    """
    rate = float(data.meta["rate_hz"])
    keys = [(d.name, p) for d in detectors for p in PERSISTENCE_LEVELS]
    alarms_by = {k: [] for k in keys}
    latency_by = {k: [] for k in keys}
    normal, attacked = [], []
    for f in flights:
        series, _ = data.flight(int(f))
        ends, windows = sliding_windows(series, data.window, STREAM_STRIDE)
        if len(ends) == 0:
            continue
        predictions = predict_all(detectors, windows)
        attack = int(data.flight_meta["attack_class"][f])
        onset = float(data.flight_meta["onset_sec"][f])
        if attack == NORMAL:
            normal.append((int(f), len(ends) * STREAM_STRIDE / rate / 3600.0))
        elif not np.isnan(onset):
            attacked.append((int(f), attack))
        else:
            continue  # an attack that never showed: neither a normal flight nor a target
        for name, p in keys:
            track = alarm_track(predictions[name], p)
            if attack == NORMAL:
                alarms_by[(name, p)].append(alarm_onsets(track))
            else:
                latency_by[(name, p)].append(flight_latency(ends, track, attack, onset, rate))
    per_flight = _per_flight_arrays(normal, attacked, alarms_by, latency_by)
    return _streaming_report(detectors, per_flight), per_flight


def _per_flight_arrays(normal, attacked, alarms_by, latency_by) -> dict[str, np.ndarray]:
    """Flat arrays: which flights, their hours / attack class, and each detector's outcome.

    alarms/<detector>/p<k>  [normal flights] alarm onsets
    latency/<detector>/p<k> [attacked flights] seconds to the first correct alarm, NaN = missed
    """
    out = {
        "normal_flight": np.array([f for f, _ in normal], dtype=np.int64),
        "normal_hours": np.array([h for _, h in normal], dtype=np.float64),
        "attack_flight": np.array([f for f, _ in attacked], dtype=np.int64),
        "attack_class": np.array([c for _, c in attacked], dtype=np.int64),
    }
    for (name, p), counts in alarms_by.items():
        out[f"alarms/{name}/p{p}"] = np.array(counts, dtype=np.int64)
    for (name, p), values in latency_by.items():
        out[f"latency/{name}/p{p}"] = np.array(
            [np.nan if v is None else v for v in values], dtype=np.float64
        )
    return out


def _streaming_report(detectors, per_flight: dict[str, np.ndarray]) -> dict[str, dict]:
    hours = float(per_flight["normal_hours"].sum())
    classes = per_flight["attack_class"]
    report: dict[str, dict] = {}
    for d in detectors:
        report[d.name] = {}
        for p in PERSISTENCE_LEVELS:
            latency = per_flight[f"latency/{d.name}/p{p}"]
            report[d.name][f"persistence_{p}"] = {
                "false_alarms": false_alarm_rate(
                    per_flight[f"alarms/{d.name}/p{p}"].tolist(), hours
                ),
                "latency": {
                    CLASS_NAMES[c]: summarize_latency(
                        [None if np.isnan(v) else float(v) for v in latency[classes == c]]
                    )
                    for c in (1, 2)
                },
            }
    return report
