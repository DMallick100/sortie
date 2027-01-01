"""Which round-2 ingredient matters: the same detector trained on worlds with one removed.

  python -m sortie_ml.ablation --variants full=DIR gps_only=DIR clean_air=DIR no_glitch=DIR \\
      --ood OOD_DIR --logs dev=LOG_DIR test=LOG_DIR --out ablation.json --seeds 0 1 2 3 4

Each variant is a dataset generated with one `abl_*` preset (sortie.sensors.scenario). For
every variant and seed this fits the gradient-boosting detector without C/N0 (`gbm_px4`: the
cheapest model that runs on real logs, seconds to train), calibrates its alarm threshold on
the variant's own validation flights, then scores every model on the same
real logs (false alarms per flight-hour) and the same OOD dataset. The channel builder,
including validity masking and ratio scaling, is identical for all variants; only the training
world differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sortie_ml.aggregate import PERSISTENCE, detection_summary, false_alarm_summary
from sortie_ml.baseline import train_baselines
from sortie_ml.calibration import calibrate
from sortie_ml.data import Dataset, gather, load_dataset, select_windows, split_missions
from sortie_ml.evaluation import Detector, evaluate_streaming, feature_detector
from sortie_ml.px4.real_eval import score_log

SPLIT_SEED = 0
CLASS_KEYS = {"jammed": 1, "spoofed": 2}


def fit_variant(name: str, data: Dataset, seeds: list[int], max_train: int) -> list[Detector]:
    """One gbm_px4 per seed: trained on the variant's train missions, threshold calibrated on
    the variant's own validation missions (the same false-alarm budget for every variant)."""
    splits = split_missions(data.flight_meta["mission_id"], SPLIT_SEED)
    full = tuple(data.meta["channels"])
    detectors = []
    for seed in seeds:
        ids = select_windows(data, splits["train"], max_train, seed)
        labels = data.win_label[ids].astype(np.int64)
        gbm, _ = train_baselines(gather(data, ids, full), labels, use_cn0=False, seed=seed)
        detectors.append(feature_detector(f"{name}/seed_{seed}", gbm))
    return calibrate(data, splits["val"], detectors)[0]


def ood_summary(ood: Dataset, detectors: list[Detector], variants: list[str], seeds) -> dict:
    _, flights = evaluate_streaming(ood, np.arange(ood.n_flights), detectors)
    out = {}
    for name in variants:
        keys = [f"{name}/seed_{s}" for s in seeds]
        latency = np.stack([flights[f"latency/{k}/p{PERSISTENCE}"] for k in keys])
        alarms = np.stack([flights[f"alarms/{k}/p{PERSISTENCE}"] for k in keys])
        out[name] = {
            "false_alarms_per_hour": false_alarm_summary(alarms, flights["normal_hours"]),
            "detected": {
                label: detection_summary(~np.isnan(latency[:, flights["attack_class"] == c]))
                for label, c in CLASS_KEYS.items()
            },
        }
    return out


def log_summary(log_dir: Path, detectors: list[Detector], variants: list[str], seeds) -> dict:
    logs = [score_log(path, detectors) for path in sorted(log_dir.glob("*.ulg"))]
    flown = [entry for entry in logs if "hours" in entry]
    if not flown:
        raise ValueError(f"no usable log in {log_dir}")
    hours = np.array([entry["hours"] for entry in flown])
    out = {"logs": len(flown), "flight_hours": float(hours.sum())}
    for name in variants:
        alarms = np.array([[entry["alarms"][f"{name}/seed_{s}"] for entry in flown] for s in seeds])
        out[name] = false_alarm_summary(alarms, hours)
    return out


def parse_pairs(pairs: list[str], what: str) -> dict[str, Path]:
    parsed = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        if not name or not path:
            raise ValueError(f"--{what} expects NAME=DIR, got {pair!r}")
        parsed[name] = Path(path)
    return parsed


def run(args: argparse.Namespace) -> dict:
    variants = parse_pairs(args.variants, "variants")
    detectors = []
    for name, directory in variants.items():
        detectors += fit_variant(name, load_dataset(directory), args.seeds, args.max_train)
        print(f"fitted {name}", flush=True)
    names = list(variants)
    result = {"model": "gbm_px4", "seeds": args.seeds, "variants": names, "real_logs": {}}
    for label, log_dir in parse_pairs(args.logs, "logs").items():
        result["real_logs"][label] = log_summary(log_dir, detectors, names, args.seeds)
    if args.ood:
        result["ood"] = ood_summary(load_dataset(args.ood), detectors, names, args.seeds)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round-2 ingredient ablation (gbm_px4)")
    parser.add_argument("--variants", nargs="+", required=True, help="NAME=DATASET_DIR ...")
    parser.add_argument("--logs", nargs="*", default=[], help="NAME=LOG_DIR ...")
    parser.add_argument("--ood", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-train", type=int, default=200_000)
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
