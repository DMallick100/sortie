"""Compare the frozen and retrained gbm_px4 on held-out simulated sets and real normal logs.

  python -m sortie_ml.defensive.evaluate --data DIR --frozen RESULTS_V2 --models OUT \
      --real NAME=LOG_DIR ... --out summary.json

Four detectors per seed: {frozen, retrained} x {same, recalibrated}. "same" gives both models
the frozen model's threshold (identical decision rule); "recalibrated" gives each the threshold
calibrated on validation missions. Alarms need 3 consecutive calls. Real logs are assumed
normal flight (they have no attack labels) and have all been looked at in earlier rounds.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from sortie_ml.aggregate import PERSISTENCE, detection_summary, false_alarm_summary
from sortie_ml.data import load_dataset, select_windows
from sortie_ml.defensive.train import MODEL_NAME, load_frozen
from sortie_ml.evaluation import Detector, evaluate_streaming, evaluate_windows, feature_detector
from sortie_ml.px4.real_eval import score_log
from sortie_ml.uncertainty import mean_std, rate_ci

ARMS = ("frozen", "retrained")
RULES = ("same", "recalibrated")
CLASSES = ("normal", "jammed", "spoofed")
ATTACKS = {1: "jammed", 2: "spoofed"}


def name_of(seed: int, arm: str, rule: str) -> str:
    return f"s{seed}|{arm}|{rule}"


def detectors_for(seed: int, frozen_dir: Path, models_dir: Path) -> list[Detector]:
    frozen, same = load_frozen(frozen_dir / f"seed_{seed}")
    retrained, _ = load_frozen(models_dir / f"seed_{seed}")
    metrics = json.loads((models_dir / f"seed_{seed}" / "metrics.json").read_text())
    recalibrated = {
        "frozen": metrics["thresholds"]["frozen_recalibrated"]["threshold"],
        "retrained": metrics["thresholds"][MODEL_NAME]["threshold"],
    }
    out = []
    for arm, model in zip(ARMS, (frozen, retrained), strict=True):
        base = feature_detector(arm, model)  # one proba callable, so it runs once per batch
        out.append(replace(base, name=name_of(seed, arm, "same"), threshold=same))
        out.append(
            replace(base, name=name_of(seed, arm, "recalibrated"), threshold=recalibrated[arm])
        )
    return out


def paired_change(alarms: dict, hours: np.ndarray, rule: str) -> dict:
    """Retrained minus frozen false alarms per hour on the same flights (bootstrap CI)."""
    return rate_ci(alarms[("retrained", rule)] - alarms[("frozen", rule)], hours)


def window_summary(windows: dict, names: list[str]) -> dict:
    per_class = {}
    for c in CLASSES:
        per_class[c] = {
            key: mean_std([windows[n]["per_class"][c][key] for n in names])["mean"]
            for key in ("precision", "recall", "f1")
        }
        per_class[c]["support"] = windows[names[0]]["per_class"][c]["support"]
    return {
        "macro_f1": mean_std([windows[n]["macro_f1"] for n in names]),
        "per_class": per_class,
        "confusion_seed_sum": np.sum([windows[n]["confusion"] for n in names], axis=0).tolist(),
    }


def score_simulated(directory: Path, detectors: list[Detector], seeds: list[int]) -> dict:
    data = load_dataset(directory)
    flights = np.arange(data.n_flights)
    windows = evaluate_windows(data, select_windows(data, flights), detectors)
    _, per_flight = evaluate_streaming(data, flights, detectors)
    hours, classes = per_flight["normal_hours"], per_flight["attack_class"]
    result: dict = {
        "flights": data.n_flights,
        "normal_hours": float(hours.sum()),
        "attack_flights": {n: int((classes == c).sum()) for c, n in ATTACKS.items()},
    }
    alarms = {}
    for arm in ARMS:
        for rule in RULES:
            names = [name_of(s, arm, rule) for s in seeds]
            alarms[(arm, rule)] = np.stack(
                [per_flight[f"alarms/{n}/p{PERSISTENCE}"] for n in names]
            )
            latency = np.stack([per_flight[f"latency/{n}/p{PERSISTENCE}"] for n in names])
            result.setdefault(arm, {})[rule] = {
                **window_summary(windows, names),
                "false_alarms_per_hour": false_alarm_summary(alarms[(arm, rule)], hours),
                "detected": {
                    label: detection_summary(~np.isnan(latency[:, classes == c]))
                    for c, label in ATTACKS.items()
                },
            }
    result["false_alarm_change"] = {r: paired_change(alarms, hours, r) for r in RULES}
    return result


def summarize_real(logs: list[dict], seeds: list[int]) -> dict:
    flown = [e for e in logs if "hours" in e]
    out: dict = {"logs_found": len(logs), "logs_scored": len(flown)}
    if not flown:
        return out
    hours = np.array([e["hours"] for e in flown])
    alarms = {
        (arm, rule): np.array([[e["alarms"][name_of(s, arm, rule)] for e in flown] for s in seeds])
        for arm in ARMS
        for rule in RULES
    }
    out["flight_hours"] = float(hours.sum())
    out["false_alarm_change"] = {r: paired_change(alarms, hours, r) for r in RULES}
    for (arm, rule), counts in alarms.items():
        out.setdefault(arm, {})[rule] = {
            **false_alarm_summary(counts, hours),
            "alarms_per_seed": counts.sum(axis=1).tolist(),
        }
    return out


def score_real(log_sets: dict[str, Path], detectors: list[Detector], seeds: list[int]) -> dict:
    """False alarms per hour on real logs assumed normal, per set and pooled."""
    entries = {
        name: [score_log(p, detectors) for p in sorted(folder.glob("*.ulg"))]
        for name, folder in log_sets.items()
    }
    entries["all_reused"] = [e for name in log_sets for e in entries[name]]
    return {name: summarize_real(logs, seeds) for name, logs in entries.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen vs retrained gbm_px4")
    parser.add_argument("--data", type=Path, required=True, help="folder holding fresh_* sets")
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--real", nargs="*", default=[], metavar="NAME=DIR")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    sets = sorted(p for p in args.data.glob("fresh_*") if p.is_dir())
    if not sets:
        parser.error(f"no fresh_* datasets in {args.data}")
    log_sets = {k: Path(v) for k, v in (item.split("=", 1) for item in args.real)}
    for folder in log_sets.values():
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder")
    detectors = [d for s in args.seeds for d in detectors_for(s, args.frozen, args.models)]
    result: dict = {"seeds": args.seeds, "persistence": PERSISTENCE, "simulated": {}}
    for directory in sets:
        result["simulated"][directory.name] = score_simulated(directory, detectors, args.seeds)
        print(f"scored {directory.name}", flush=True)
    if log_sets:
        result["real_logs_reused_assumed_normal"] = score_real(log_sets, detectors, args.seeds)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
