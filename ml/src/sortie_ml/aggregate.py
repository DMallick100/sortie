"""Combine per-seed results into one summary: mean +/- std over seeds, bootstrap CIs over flights.

Input: for every seed, the metrics dict written by experiment.run_seed and the per-flight
outcome arrays from evaluation.evaluate_streaming. Output, per split and per detector:
  macro_f1, f1[class]                     mean / std over seeds
  false_alarms_per_hour                   mean / std over seeds + bootstrap CI over normal flights
  detected[class], latency_*[class]       mean / std over seeds (+ bootstrap CI for detected)
  spoof_detected_by_scope[gps|all]        detection rate split by what the spoofer counterfeits
"""

from __future__ import annotations

import numpy as np
from sortie.sensors.attacks import SPOOF_SCOPES
from sortie.sensors.scenario import CLASS_NAMES, SPOOFED

from sortie_ml.uncertainty import fraction_ci, mean_std, rate_ci

PERSISTENCE = 3  # the headline alarm rule: three consecutive attack calls
ATTACK_CLASSES = (1, 2)


def summarize_seeds(
    metrics: list[dict],
    per_flight: list[dict[str, dict[str, np.ndarray]]],
    flight_meta: dict[str, dict[str, np.ndarray]],
) -> dict:
    if not metrics or len(metrics) != len(per_flight):
        raise ValueError("need one metrics dict and one per-flight dict per seed")
    return {
        split: {
            name: _detector_summary(
                [m[split] for m in metrics],
                [p[split] for p in per_flight],
                name,
                flight_meta[split],
            )
            for name in metrics[0][split]["windows"]
        }
        for split in per_flight[0]
    }


def _detector_summary(
    reports: list[dict], flights: list[dict[str, np.ndarray]], name: str, meta: dict
) -> dict:
    windows = [r["windows"][name] for r in reports]
    latency = np.stack([f[f"latency/{name}/p{PERSISTENCE}"] for f in flights])
    classes = flights[0]["attack_class"]
    summary = {
        "macro_f1": mean_std([w["macro_f1"] for w in windows]),
        "f1": {c: mean_std([w["per_class"][c]["f1"] for w in windows]) for c in CLASS_NAMES},
        "false_alarms_per_hour": false_alarm_summary(
            np.stack([f[f"alarms/{name}/p{PERSISTENCE}"] for f in flights]),
            flights[0]["normal_hours"],
        ),
        "detected": {},
        "latency_median_sec": {},
        "latency_p90_sec": {},
    }
    for c in ATTACK_CLASSES:
        found = ~np.isnan(latency[:, classes == c])
        stream = [
            r["streaming"][name][f"persistence_{PERSISTENCE}"]["latency"][CLASS_NAMES[c]]
            for r in reports
        ]
        summary["detected"][CLASS_NAMES[c]] = detection_summary(found)
        for key in ("median_sec", "p90_sec"):
            summary[f"latency_{key}"][CLASS_NAMES[c]] = mean_std([s.get(key) for s in stream])
    summary["spoof_detected_by_scope"] = _by_scope(latency, flights[0], meta)
    return summary


def false_alarm_summary(alarms: np.ndarray, hours: np.ndarray) -> dict:
    """alarms [seeds, flights], hours [flights] -> rate with seed spread and bootstrap CI."""
    if hours.sum() <= 0:
        return {"mean": None, "std": None, "n": 0}
    per_seed = (alarms.sum(axis=1) / hours.sum()).tolist()
    return {**mean_std(per_seed), **_ci(rate_ci(alarms, hours))}


def detection_summary(found: np.ndarray) -> dict:
    """found [seeds, flights] bool -> detection rate with seed spread and bootstrap CI."""
    if found.shape[1] == 0:
        return {"mean": None, "std": None, "n": 0, "flights": 0}
    return {**mean_std(found.mean(axis=1).tolist()), **_ci(fraction_ci(found))}


def _by_scope(latency: np.ndarray, flights: dict[str, np.ndarray], meta: dict) -> dict:
    scopes = np.asarray(meta["spoof_scope"])[flights["attack_flight"]]
    spoofed = flights["attack_class"] == SPOOFED
    return {
        scope: detection_summary(~np.isnan(latency[:, spoofed & (scopes == i)]))
        for i, scope in enumerate(SPOOF_SCOPES)
    }


def _ci(interval: dict) -> dict:
    return {k: v for k, v in interval.items() if k != "value"}
