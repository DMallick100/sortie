"""Train every detector and score it in-distribution and out-of-distribution, for several seeds.

  python -m sortie_ml.experiment --data IN_DIR --ood OOD_DIR --out RESULTS_DIR --seeds 0 1 2 3 4

For each seed and each channel set ("full", and "px4" = no C/N0, which is what stock PX4 logs
carry) it fits gradient boosting and logistic regression on hand features and the small CNN on
the raw window, on the TRAIN missions of IN_DIR. It then scores the TEST missions of IN_DIR and
every flight of OOD_DIR (a separately generated, shifted world the models never saw).

Every detector is reported at two decision rules: calibrated (an alarm threshold chosen on the
VALIDATION missions for a budget of --target-fa false alarms per flight-hour; calibration.py)
under its plain name, and the milestone-1 rule (most likely class) as "<name>@argmax".

A seed changes the training-window sample, the model initialisation and the batch order. The
mission split (--split-seed) is the same for every seed, so all seeds share one test set.
Output: RESULTS_DIR/seed_<s>/ (metrics.json, per_flight_*.npz, fitted models) and
RESULTS_DIR/summary.json (mean +/- std over seeds, bootstrap 95 % CIs over flights).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sortie.sensors.scenario import CLASS_NAMES

from sortie_ml.aggregate import summarize_seeds
from sortie_ml.baseline import train_baselines
from sortie_ml.calibration import TARGET_FALSE_ALARMS_PER_HOUR, calibrate
from sortie_ml.cnn import TrainConfig, build_model, parameter_count, train
from sortie_ml.data import (
    CHANNEL_SETS,
    Dataset,
    gather,
    load_dataset,
    select_windows,
    split_missions,
)
from sortie_ml.evaluation import (
    Detector,
    cnn_detector,
    evaluate_streaming,
    evaluate_windows,
    feature_detector,
)
from sortie_ml.metrics import macro_f1
from sortie_ml.uncertainty import mean_std

MAX_VAL_WINDOWS = 60_000
ARGMAX_SUFFIX = "@argmax"


def fit_channel_set(
    data: Dataset, splits: dict, set_name: str, args: argparse.Namespace, seed: int, out_dir: Path
) -> tuple[list[Detector], dict]:
    channels = CHANNEL_SETS[set_name]
    full = tuple(data.meta["channels"])
    train_ids = select_windows(data, splits["train"], args.max_train, seed)
    val_ids = select_windows(data, splits["val"], MAX_VAL_WINDOWS, seed)
    x_train, y_train = gather(data, train_ids, full), data.win_label[train_ids].astype(np.int64)
    x_val, y_val = gather(data, val_ids, full), data.win_label[val_ids].astype(np.int64)
    started = time.perf_counter()
    gbm, logreg = train_baselines(x_train, y_train, use_cn0=set_name == "full", seed=seed)
    baseline_sec = time.perf_counter() - started
    columns = [full.index(c) for c in channels]
    started = time.perf_counter()
    model, history = _fit_cnn(
        (x_train[:, :, columns], y_train), (x_val[:, :, columns], y_val), args.epochs, seed
    )
    cnn_sec = time.perf_counter() - started
    torch.save(model.state_dict(), out_dir / f"cnn_{set_name}.pt")
    (out_dir / f"baselines_{set_name}.pkl").write_bytes(pickle.dumps((gbm, logreg)))
    info = {
        "channels": list(channels),
        "train_windows": int(len(train_ids)),
        "val_windows": int(len(val_ids)),
        "train_class_counts": np.bincount(y_train, minlength=3).tolist(),
        "cnn_parameters": parameter_count(model),
        "cnn_history": history,
        "cnn_train_sec": round(cnn_sec, 1),
        "baseline_train_sec": round(baseline_sec, 1),
    }
    detectors = [
        feature_detector(f"gbm_{set_name}", gbm),
        feature_detector(f"logreg_{set_name}", logreg),
        cnn_detector(f"cnn_{set_name}", model, channels),
    ]
    return detectors, info


def _fit_cnn(
    train_xy: tuple[np.ndarray, np.ndarray],
    val_xy: tuple[np.ndarray, np.ndarray],
    epochs: int,
    seed: int,
) -> tuple:
    x_train = np.ascontiguousarray(train_xy[0])
    model = build_model(x_train, len(CLASS_NAMES), seed)
    return train(
        model,
        (x_train, train_xy[1]),
        (np.ascontiguousarray(val_xy[0]), val_xy[1]),
        TrainConfig(epochs=epochs, seed=seed),
        score=macro_f1,
    )


def score(
    data: Dataset, flights: np.ndarray, detectors: list[Detector]
) -> tuple[dict, dict[str, np.ndarray]]:
    window_ids = select_windows(data, flights)
    streaming, per_flight = evaluate_streaming(data, flights, detectors)
    report = {
        "flights": int(len(flights)),
        "clean_windows": int(len(window_ids)),
        "windows": evaluate_windows(data, window_ids, detectors),
        "streaming": streaming,
    }
    return report, per_flight


def with_both_rules(
    data: Dataset, val_flights: np.ndarray, detectors: list[Detector], target: float
) -> tuple[list[Detector], dict]:
    """Each detector calibrated on validation flights, plus its argmax twin "<name>@argmax"."""
    calibrated, info = calibrate(data, val_flights, detectors, target)
    twins = [replace(d, name=f"{d.name}{ARGMAX_SUFFIX}") for d in detectors]
    return [*calibrated, *twins], info


def run_seed(
    data: Dataset, ood: Dataset, splits: dict, args: argparse.Namespace, seed: int
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Train and score every detector for one seed; writes models into out/seed_<seed>/."""
    out_dir = args.out / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    detectors, training = [], {}
    for set_name in args.channel_sets:
        fitted, info = fit_channel_set(data, splits, set_name, args, seed, out_dir)
        detectors += fitted
        training[set_name] = info
        brief = {k: v for k, v in info.items() if k != "cnn_history"}
        print(f"[seed {seed}] [{set_name}] trained: {json.dumps(brief)}", flush=True)
    detectors, thresholds = with_both_rules(data, splits["val"], detectors, args.target_fa)
    print(f"[seed {seed}] thresholds: {json.dumps(thresholds)}", flush=True)
    in_report, in_flights = score(data, splits["test"], detectors)
    ood_report, ood_flights = score(ood, np.arange(ood.n_flights), detectors)
    metrics = {
        "seed": seed,
        "training": training,
        "target_false_alarms_per_hour": args.target_fa,
        "thresholds": thresholds,
        "in_distribution_test": in_report,
        "ood": ood_report,
        "seed_sec": round(time.perf_counter() - started, 1),
    }
    per_flight = {"in_distribution_test": in_flights, "ood": ood_flights}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for split, arrays in per_flight.items():
        np.savez_compressed(out_dir / f"per_flight_{split}.npz", **arrays)
    return metrics, per_flight


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    data, ood = load_dataset(args.data), load_dataset(args.ood)
    splits = split_missions(data.flight_meta["mission_id"], args.split_seed)
    runs = [run_seed(data, ood, splits, args, seed) for seed in args.seeds]
    metas = {"in_distribution_test": data.flight_meta, "ood": ood.flight_meta}
    return {
        "seeds": list(args.seeds),
        "split_seed": args.split_seed,
        "target_false_alarms_per_hour": args.target_fa,
        "thresholds": threshold_summary([m["thresholds"] for m, _ in runs]),
        "datasets": {"in_distribution": data.meta, "ood": ood.meta},
        "split_flights": {k: int(len(v)) for k, v in splits.items()},
        "training_sec_per_seed": [m["seed_sec"] for m, _ in runs],
        **summarize_seeds([m for m, _ in runs], [p for _, p in runs], metas),
    }


def threshold_summary(per_seed: list[dict]) -> dict:
    """Per detector: the calibrated threshold and validation alarm rates, mean/std over seeds."""
    return {
        name: {key: mean_std([seed[name][key] for seed in per_seed]) for key in per_seed[0][name]}
        for name in per_seed[0]
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and score the GNSS attack detectors")
    parser.add_argument("--data", type=Path, required=True, help="in-distribution dataset dir")
    parser.add_argument("--ood", type=Path, required=True, help="out-of-distribution dataset dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds")
    parser.add_argument("--split-seed", type=int, default=0, help="mission split, fixed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=250_000)
    parser.add_argument(
        "--target-fa",
        type=float,
        default=TARGET_FALSE_ALARMS_PER_HOUR,
        help="false alarms per flight-hour allowed on validation flights",
    )
    parser.add_argument("--channel-sets", nargs="+", default=list(CHANNEL_SETS))
    args = parser.parse_args(argv)
    if set(args.channel_sets) - set(CHANNEL_SETS):
        parser.error(f"--channel-sets must be from {sorted(CHANNEL_SETS)}")
    if args.epochs <= 0 or args.max_train <= 0 or args.target_fa <= 0:
        parser.error("--epochs, --max-train and --target-fa must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    results = run(args)
    results["total_sec"] = round(time.perf_counter() - started, 1)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out / 'summary.json'} in {results['total_sec']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
