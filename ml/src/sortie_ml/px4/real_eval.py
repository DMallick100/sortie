"""False alarms of the trained "px4" detectors on real, normal PX4 flights.

  python -m sortie_ml.px4.real_eval --logs LOG_DIR --models RESULTS_DIR --sim IN_DIR --out real.json

There is no labelled real jamming here: every real flight is assumed normal, so the only
thing this can measure is how often the detectors cry wolf on real sensor data. It also
reports simple channel statistics next to the simulated ones, to show the sim-to-real gap.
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
from sortie.sensors.channels import CHANNELS, RawSensors, build_channels
from sortie.sensors.gnss import GnssSpec
from sortie.sensors.scenario import CLASS_NAMES

from sortie_ml.cnn import WindowCNN
from sortie_ml.data import CHANNEL_SETS, load_dataset, sliding_windows
from sortie_ml.evaluation import (
    PERSISTENCE_LEVELS,
    Detector,
    cnn_detector,
    feature_detector,
    predict_all,
)
from sortie_ml.metrics import STREAM_STRIDE, alarm_onsets, alarm_track
from sortie_ml.px4.ulog_map import MappingError, load_segments

SET_NAME = "px4"
WINDOW = 100
RATE_HZ = 10.0
GAP_CHANNELS = (
    "gnss_num_sats",
    "gnss_hdop",
    "airspeed",
    "vel_resid_n",
    "vel_resid_e",
    "imu_acc_n",
    "imu_yaw_rate",
)
SIM_SAMPLE_ROWS = 2_000_000


def load_detectors(models_dir: Path) -> list[Detector]:
    channels = CHANNEL_SETS[SET_NAME]
    state = torch.load(models_dir / f"cnn_{SET_NAME}.pt", map_location="cpu", weights_only=True)
    zeros = np.zeros(len(channels))
    model = WindowCNN(len(channels), len(CLASS_NAMES), zeros, np.ones(len(channels)))
    model.load_state_dict(state)
    # Our own artifact, written by sortie_ml.experiment; never unpickle files from elsewhere.
    gbm, logreg = pickle.loads((models_dir / f"baselines_{SET_NAME}.pkl").read_bytes())
    return [
        feature_detector(f"gbm_{SET_NAME}", gbm),
        feature_detector(f"logreg_{SET_NAME}", logreg),
        cnn_detector(f"cnn_{SET_NAME}", model, channels),
    ]


def score_segment(series: np.ndarray, detectors: list[Detector]) -> dict:
    ends, windows = sliding_windows(series, WINDOW, STREAM_STRIDE)
    predictions = predict_all(detectors, windows)
    out = {"evaluated_sec": float(len(ends) * STREAM_STRIDE / RATE_HZ)}
    for name, pred in predictions.items():
        out[name] = {
            "class_frac": (np.bincount(pred, minlength=3) / max(len(pred), 1)).tolist(),
            **{f"alarms_p{p}": alarm_onsets(alarm_track(pred, p)) for p in PERSISTENCE_LEVELS},
        }
    return out


def channel_stats(series: np.ndarray) -> dict:
    return {
        c: {
            "mean": float(series[:, CHANNELS.index(c)].mean()),
            "std": float(series[:, CHANNELS.index(c)].std()),
        }
        for c in GAP_CHANNELS
    }


def summarize(segments: list[dict], detectors: list[Detector]) -> dict:
    hours = sum(s["evaluated_sec"] for s in segments) / 3600.0
    summary = {"segments": len(segments), "flight_hours": hours}
    for d in detectors:
        for p in PERSISTENCE_LEVELS:
            alarms = sum(s[d.name][f"alarms_p{p}"] for s in segments)
            summary[f"{d.name}_p{p}"] = {
                "alarms": alarms,
                "per_flight_hour": alarms / hours if hours > 0 else None,
            }
    return summary


def clamp_gnss_to_sim(raw: RawSensors) -> RawSensors:
    """DIAGNOSTIC ONLY: squeeze satellite count and HDOP into the simulated receiver's range.

    Real multi-constellation receivers report 25-45 satellites at HDOP ~0.5; the sim has 8-14
    GPS satellites at HDOP 0.7-1.3. Re-scoring with these two clamped shows how much of the
    false-alarm rate comes from that mismatch versus the air-data/GNSS consistency channels.
    """
    spec = GnssSpec()
    return replace(
        raw,
        num_sats=np.clip(raw.num_sats, *spec.sats_in_view),
        hdop=np.clip(raw.hdop, *spec.hdop_range),
    )


def run(log_dir: Path, models_dir: Path, sim_dir: Path, clamp_gnss: bool = False) -> dict:
    detectors = load_detectors(models_dir)
    logs, segments = [], []
    for path in sorted(log_dir.glob("*.ulg")):
        try:
            raws = load_segments(str(path))
        except MappingError as exc:
            logs.append({"log": path.stem, "skipped": str(exc)})
            continue
        scored = []
        for raw in raws:
            series = build_channels(clamp_gnss_to_sim(raw) if clamp_gnss else raw)
            scored.append({**score_segment(series, detectors), "channels": channel_stats(series)})
        logs.append({"log": path.stem, "segments": scored})
        segments += scored
    sim = load_dataset(sim_dir)
    return {
        "clamp_gnss_to_sim": clamp_gnss,
        "logs": logs,
        "summary": summarize(segments, detectors),
        "sim_channels": channel_stats(sim.series[:SIM_SAMPLE_ROWS]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="False alarms on real PX4 logs")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--sim", type=Path, required=True, help="sim dataset, for comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--clamp-gnss", action="store_true", help="diagnostic: clamp sats/HDOP to the sim range"
    )
    args = parser.parse_args(argv)
    result = run(args.logs, args.models, args.sim, args.clamp_gnss)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
