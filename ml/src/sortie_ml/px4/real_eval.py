"""False alarms of the trained "px4" detectors on real, normal PX4 flights.

  python -m sortie_ml.px4.real_eval --logs LOG_DIR --models RESULTS_DIR --out real.json

RESULTS_DIR is an experiment output with one seed_<s>/ folder per training seed. There is no
labelled real jamming here: every real flight is assumed normal, so the only thing this can
measure is how often the detectors cry wolf on real sensor data. Per detector, at its
calibrated threshold and at plain argmax ("<name>@argmax"), it reports
false alarms per flight-hour as mean +/- std over seeds, with a bootstrap 95 % confidence
interval over LOGS (one log = one flight; its cruise segments are pooled).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sortie.sensors.channels import build_channels
from sortie.sensors.scenario import CLASS_NAMES

from sortie_ml.aggregate import PERSISTENCE, false_alarm_summary
from sortie_ml.cnn import WindowCNN
from sortie_ml.data import CHANNEL_SETS, sliding_windows
from sortie_ml.evaluation import Detector, cnn_detector, feature_detector, predict_all
from sortie_ml.experiment import ARGMAX_SUFFIX
from sortie_ml.metrics import STREAM_STRIDE, alarm_onsets, alarm_track
from sortie_ml.px4.ulog_map import MappingError, load_segments

SET_NAME = "px4"
MODEL_KINDS: tuple[str, ...] = ("gbm", "logreg", "cnn")
WINDOW = 100
RATE_HZ = 10.0
SEED_PREFIX = "seed_"


def seed_dirs(models_dir: Path) -> list[Path]:
    found = sorted(
        (p for p in models_dir.glob(f"{SEED_PREFIX}*") if p.is_dir()),
        key=lambda p: int(p.name.removeprefix(SEED_PREFIX)),
    )
    if not found:
        raise FileNotFoundError(f"{models_dir} has no {SEED_PREFIX}<n> folders")
    return found


def load_detectors(seed_dir: Path) -> list[Detector]:
    """The three px4 detectors of one seed at both decision rules.

    '<seed dir>/<kind>_px4' uses the threshold calibrated on simulated validation flights
    (read from the seed's metrics.json); '<seed dir>/<kind>_px4@argmax' is the plain argmax.
    """
    thresholds = json.loads((seed_dir / "metrics.json").read_text())["thresholds"]
    channels = CHANNEL_SETS[SET_NAME]
    state = torch.load(seed_dir / f"cnn_{SET_NAME}.pt", map_location="cpu", weights_only=True)
    zeros = np.zeros(len(channels))
    model = WindowCNN(len(channels), len(CLASS_NAMES), zeros, np.ones(len(channels)))
    model.load_state_dict(state)
    # Our own artifact, written by sortie_ml.experiment; never unpickle files from elsewhere.
    gbm, logreg = pickle.loads((seed_dir / f"baselines_{SET_NAME}.pkl").read_bytes())
    plain = [
        feature_detector(f"gbm_{SET_NAME}", gbm),
        feature_detector(f"logreg_{SET_NAME}", logreg),
        cnn_detector(f"cnn_{SET_NAME}", model, channels),
    ]
    prefix = f"{seed_dir.name}/"
    calibrated = [
        replace(d, name=f"{prefix}{d.name}", threshold=thresholds[d.name]["threshold"])
        for d in plain
    ]
    argmax = [replace(d, name=f"{prefix}{d.name}{ARGMAX_SUFFIX}") for d in plain]
    return [*calibrated, *argmax]


def score_segment(series: np.ndarray, detectors: list[Detector]) -> dict:
    """Evaluated seconds and, per detector, alarm onsets and the share of each predicted class."""
    ends, windows = sliding_windows(series, WINDOW, STREAM_STRIDE)
    predictions = predict_all(detectors, windows)
    out = {
        "evaluated_sec": float(len(ends) * STREAM_STRIDE / RATE_HZ),
        "valid_frac": float(series[:, 0].mean()) if len(series) else 0.0,
    }
    for name, pred in predictions.items():
        out[name] = {
            "class_frac": (np.bincount(pred, minlength=3) / max(len(pred), 1)).tolist(),
            "alarms": alarm_onsets(alarm_track(pred, PERSISTENCE)),
        }
    return out


# What a damaged or unusual log can raise while being parsed and mapped; such a log is
# reported as skipped with its reason rather than aborting the whole evaluation.
LOG_ERRORS = (MappingError, ValueError, KeyError, IndexError, OSError)


def score_log(path: Path, detectors: list[Detector]) -> dict:
    """One log = one flight: its cruise segments pooled."""
    try:
        raws = load_segments(str(path))
        segments = [score_segment(build_channels(raw), detectors) for raw in raws]
    except LOG_ERRORS as exc:
        return {"log": path.stem, "skipped": f"{type(exc).__name__}: {exc}"}
    hours = sum(s["evaluated_sec"] for s in segments) / 3600.0
    if hours <= 0:
        return {"log": path.stem, "skipped": "no cruise segment long enough"}
    return {
        "log": path.stem,
        "segments": len(segments),
        "hours": hours,
        "valid_frac": float(np.mean([s["valid_frac"] for s in segments])),
        "alarms": {d.name: sum(s[d.name]["alarms"] for s in segments) for d in detectors},
    }


def summarize(logs: list[dict], seeds: list[str]) -> dict:
    """Per model kind: false alarms per hour over seeds, with a bootstrap CI over logs."""
    flown = [entry for entry in logs if "hours" in entry]
    if not flown:
        raise ValueError("no log produced a usable cruise segment")
    hours = np.array([entry["hours"] for entry in flown])
    summary = {"logs": len(flown), "flight_hours": float(hours.sum()), "seeds": len(seeds)}
    names = [f"{kind}_{SET_NAME}{rule}" for rule in ("", ARGMAX_SUFFIX) for kind in MODEL_KINDS]
    for name in names:
        alarms = np.array([[entry["alarms"][f"{s}/{name}"] for entry in flown] for s in seeds])
        summary[name] = {
            **false_alarm_summary(alarms, hours),
            "alarms_per_seed": alarms.sum(axis=1).tolist(),
            "logs_with_alarm_frac": float((alarms.mean(axis=0) > 0).mean()),
        }
    return summary


def run(log_dir: Path, models_dir: Path) -> dict:
    seeds = seed_dirs(models_dir)
    detectors = [d for seed in seeds for d in load_detectors(seed)]
    paths = sorted(log_dir.glob("*.ulg"))
    if not paths:
        raise FileNotFoundError(f"no .ulg files in {log_dir}")
    logs = [score_log(path, detectors) for path in paths]
    return {"logs": logs, "summary": summarize(logs, [s.name for s in seeds])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="False alarms on real PX4 logs")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="experiment output directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.logs, args.models)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
