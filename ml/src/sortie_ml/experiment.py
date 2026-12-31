"""Train every detector and score it in-distribution and out-of-distribution.

  python -m sortie_ml.experiment --data IN_DIR --ood OOD_DIR --out RESULTS_DIR

For each channel set ("full", and "px4" = no C/N0, which is what stock PX4 logs carry) it fits
gradient boosting and logistic regression on hand features and the small CNN on the raw
window, on the TRAIN missions of IN_DIR. It then scores the TEST missions of IN_DIR and every
flight of OOD_DIR (a separately generated, shifted world the models never saw), and writes
metrics.json, the fitted models and plots to RESULTS_DIR.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sortie.sensors.scenario import CLASS_NAMES

from sortie_ml.baseline import train_baselines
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

MAX_VAL_WINDOWS = 60_000


def fit_channel_set(
    data: Dataset, splits: dict, set_name: str, args: argparse.Namespace, out_dir: Path
) -> tuple[list[Detector], dict]:
    channels = CHANNEL_SETS[set_name]
    full = tuple(data.meta["channels"])
    train_ids = select_windows(data, splits["train"], args.max_train, args.seed)
    val_ids = select_windows(data, splits["val"], MAX_VAL_WINDOWS, args.seed)
    x_train, y_train = gather(data, train_ids, full), data.win_label[train_ids].astype(np.int64)
    x_val, y_val = gather(data, val_ids, full), data.win_label[val_ids].astype(np.int64)
    started = time.perf_counter()
    gbm, logreg = train_baselines(x_train, y_train, use_cn0=set_name == "full", seed=args.seed)
    baseline_sec = time.perf_counter() - started
    columns = [full.index(c) for c in channels]
    started = time.perf_counter()
    model, history = _fit_cnn(
        (x_train[:, :, columns], y_train), (x_val[:, :, columns], y_val), args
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
    args: argparse.Namespace,
) -> tuple:
    x_train = np.ascontiguousarray(train_xy[0])
    model = build_model(x_train, len(CLASS_NAMES))
    return train(
        model,
        (x_train, train_xy[1]),
        (np.ascontiguousarray(val_xy[0]), val_xy[1]),
        TrainConfig(epochs=args.epochs, seed=args.seed),
        score=macro_f1,
    )


def score(data: Dataset, flights: np.ndarray, detectors: list[Detector]) -> dict:
    window_ids = select_windows(data, flights)
    return {
        "flights": int(len(flights)),
        "clean_windows": int(len(window_ids)),
        "windows": evaluate_windows(data, window_ids, detectors),
        "streaming": evaluate_streaming(data, flights, detectors),
    }


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    data, ood = load_dataset(args.data), load_dataset(args.ood)
    splits = split_missions(data.flight_meta["mission_id"], args.seed)
    detectors, training = [], {}
    for set_name in args.channel_sets:
        fitted, info = fit_channel_set(data, splits, set_name, args, args.out)
        detectors += fitted
        training[set_name] = info
        brief = {k: v for k, v in info.items() if k != "cnn_history"}
        print(f"[{set_name}] trained: {json.dumps(brief)}")
    return {
        "datasets": {"in_distribution": data.meta, "ood": ood.meta},
        "split_flights": {k: int(len(v)) for k, v in splits.items()},
        "training": training,
        "in_distribution_test": score(data, splits["test"], detectors),
        "ood": score(ood, np.arange(ood.n_flights), detectors),
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and score the GNSS attack detectors")
    parser.add_argument("--data", type=Path, required=True, help="in-distribution dataset dir")
    parser.add_argument("--ood", type=Path, required=True, help="out-of-distribution dataset dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=250_000)
    parser.add_argument("--channel-sets", nargs="+", default=list(CHANNEL_SETS))
    args = parser.parse_args(argv)
    if set(args.channel_sets) - set(CHANNEL_SETS):
        parser.error(f"--channel-sets must be from {sorted(CHANNEL_SETS)}")
    if args.epochs <= 0 or args.max_train <= 0:
        parser.error("--epochs and --max-train must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    results = run(args)
    results["total_sec"] = round(time.perf_counter() - started, 1)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out / 'metrics.json'} in {results['total_sec']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
