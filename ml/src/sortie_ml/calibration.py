"""Pick each detector's alarm threshold for a false-alarm budget, on simulated validation flights.

A detector that must run for hours cannot be judged at "most likely class": with balanced
training its false-alarm rate is whatever falls out. The usual practice is to fix a
false-alarm budget and report how much is still detected. Here the budget is
TARGET_FALSE_ALARMS_PER_HOUR on the attack-free flights of the VALIDATION missions (never the
test missions, never real logs): the threshold is the smallest one on THRESHOLD_GRID whose
streaming alarm rate (persistence 3) meets the budget. If none does, the highest is used and
the rate it reached is recorded.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from sortie.sensors.scenario import NORMAL

from sortie_ml.aggregate import PERSISTENCE
from sortie_ml.data import Dataset, sliding_windows
from sortie_ml.evaluation import ARGMAX, Detector, decide, proba_all
from sortie_ml.metrics import STREAM_STRIDE, count_alarm_onsets

TARGET_FALSE_ALARMS_PER_HOUR = 1.0
THRESHOLD_GRID: tuple[float, ...] = (
    ARGMAX,
    *np.round(np.arange(0.40, 0.99, 0.02), 2).tolist(),
    0.99,
    0.995,
    0.999,
)
SECONDS_PER_HOUR = 3600.0


def normal_flight_probabilities(
    data: Dataset, flights: np.ndarray, detectors: list[Detector]
) -> tuple[float, dict[str, list[np.ndarray]]]:
    """(evaluated hours, per-detector list of [K, 3] streaming probabilities per flight)."""
    rate = float(data.meta["rate_hz"])
    hours = 0.0
    probs: dict[str, list[np.ndarray]] = {d.name: [] for d in detectors}
    for f in flights:
        if int(data.flight_meta["attack_class"][f]) != NORMAL:
            continue
        ends, windows = sliding_windows(data.flight(int(f))[0], data.window, STREAM_STRIDE)
        if len(ends) == 0:
            continue
        hours += len(ends) * STREAM_STRIDE / rate / SECONDS_PER_HOUR
        for name, p in proba_all(detectors, windows).items():
            probs[name].append(p)
    return hours, probs


def alarm_rate(flight_probs: list[np.ndarray], threshold: float, hours: float) -> float:
    """Alarm onsets per hour over attack-free flights at one threshold."""
    if hours <= 0:
        raise ValueError("no attack-free flight time to calibrate on")
    alarms = sum(count_alarm_onsets(decide(p, threshold), PERSISTENCE) for p in flight_probs)
    return alarms / hours


def pick_threshold(
    flight_probs: list[np.ndarray], hours: float, target: float
) -> tuple[float, float]:
    """(threshold, its alarm rate): the lowest grid threshold within the budget, else the top."""
    rate = float("inf")
    for threshold in THRESHOLD_GRID:
        rate = alarm_rate(flight_probs, threshold, hours)
        if rate <= target:
            return threshold, rate
    return THRESHOLD_GRID[-1], rate


def calibrate(
    data: Dataset,
    flights: np.ndarray,
    detectors: list[Detector],
    target: float = TARGET_FALSE_ALARMS_PER_HOUR,
) -> tuple[list[Detector], dict[str, dict[str, float]]]:
    """Copies of `detectors` with calibrated thresholds, and what each reached on `flights`."""
    if target <= 0:
        raise ValueError("target must be positive")
    hours, probs = normal_flight_probabilities(data, flights, detectors)
    calibrated, info = [], {}
    for d in detectors:
        threshold, rate = pick_threshold(probs[d.name], hours, target)
        calibrated.append(replace(d, threshold=threshold))
        info[d.name] = {
            "threshold": threshold,
            "val_false_alarms_per_hour": rate,
            "val_false_alarms_per_hour_argmax": alarm_rate(probs[d.name], ARGMAX, hours),
            "val_hours": hours,
        }
    return calibrated, info
