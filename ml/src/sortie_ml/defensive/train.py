"""Retrain the gbm_px4 detector on clean + benign-faulted windows of the same train missions.

  python -m sortie_ml.defensive.train --base IN_DIR --faulted DIR --frozen RESULTS_V2 --out OUT

Same protocol as the frozen model (features, hyper-parameters, window budget, seeds, mission
split); only the training mix changes: half the window budget clean, half faulted. Alarm
thresholds for both the frozen and the retrained model are calibrated on the VALIDATION
missions only (clean and faulted flights pooled, same false-alarm budget as before).

OUT/seed_<s>/ has baselines_px4.pkl + metrics.json, which `load_gbm_px4` reads. Unpickling is
only safe for our own artifacts.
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

from sortie_ml.baseline import FeatureModel, features_for, train_baselines
from sortie_ml.calibration import (
    TARGET_FALSE_ALARMS_PER_HOUR,
    alarm_rate,
    normal_flight_probabilities,
    pick_threshold,
)
from sortie_ml.data import Dataset, gather, load_dataset, select_windows, split_missions
from sortie_ml.defensive.generate import SPLIT_SEED
from sortie_ml.evaluation import ARGMAX, feature_detector, predict_all
from sortie_ml.metrics import macro_f1

MODEL_NAME = "gbm_px4"
PICKLE_NAME = "baselines_px4.pkl"
MAX_TRAIN_WINDOWS = 150_000
MAX_VAL_WINDOWS = 60_000
FAULT_SAMPLE_OFFSET = 100  # a different window sample for the faulted half


def flights_of_missions(data: Dataset, missions: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(data.flight_meta["mission_id"], missions))


def mission_splits(base: Dataset, faulted: Dataset) -> dict[str, dict[str, np.ndarray]]:
    """{split: {"clean"|"faulted": flight indices}}, by the frozen model's mission split."""
    missions = base.flight_meta["mission_id"]
    splits = split_missions(missions, SPLIT_SEED)
    out = {}
    for name in ("train", "val"):
        ids = np.unique(missions[splits[name]])
        out[name] = {"clean": splits[name], "faulted": flights_of_missions(faulted, ids)}
        if len(out[name]["faulted"]) != len(splits[name]):
            raise ValueError(f"faulted set does not cover the {name} missions")
    return out


def windows_of(data: Dataset, flights: np.ndarray, limit: int, seed: int) -> tuple:
    ids = select_windows(data, flights, limit, seed)
    return gather(data, ids, tuple(data.meta["channels"])), data.win_label[ids].astype(np.int64)


def load_frozen(seed_dir: Path) -> tuple[FeatureModel, float]:
    """The gbm_px4 of one seed folder and its calibrated threshold (our own pickle)."""
    gbm, _logreg = pickle.loads((seed_dir / PICKLE_NAME).read_bytes())
    metrics = json.loads((seed_dir / "metrics.json").read_text())
    return gbm, float(metrics["thresholds"][MODEL_NAME]["threshold"])


def calibrate_pooled(model: FeatureModel, val: list[tuple[Dataset, np.ndarray]]) -> dict:
    """Threshold from the attack-free validation flights of every dataset in `val`, pooled."""
    detector = feature_detector(MODEL_NAME, model)
    hours, probs = 0.0, []
    for data, flights in val:
        h, p = normal_flight_probabilities(data, flights, [detector])
        hours += h
        probs += p[MODEL_NAME]
    threshold, rate = pick_threshold(probs, hours, TARGET_FALSE_ALARMS_PER_HOUR)
    return {
        "threshold": threshold,
        "val_false_alarms_per_hour": rate,
        "val_false_alarms_per_hour_argmax": alarm_rate(probs, ARGMAX, hours),
        "val_hours": hours,
    }


def val_macro_f1(model: FeatureModel, threshold: float, x: np.ndarray, y: np.ndarray) -> float:
    detector = replace(feature_detector(MODEL_NAME, model), threshold=threshold)
    return macro_f1(y, predict_all([detector], x)[MODEL_NAME])


def reproduction_gap(
    base: Dataset,
    train_flights: np.ndarray,
    probe_windows: np.ndarray,
    frozen: FeatureModel,
    seed: int,
    max_train: int,
) -> float:
    """Refit on clean windows only: largest probability difference from the frozen model."""
    x, y = windows_of(base, train_flights, max_train, seed)
    again, _ = train_baselines(x, y, use_cn0=False, seed=seed)
    probe = features_for(probe_windows, frozen.feature_columns)
    gap = again.model.predict_proba(probe) - frozen.model.predict_proba(probe)
    return float(np.abs(gap).max())


def train_seed(
    base: Dataset, faulted: Dataset, splits: dict, seed: int, args: argparse.Namespace
) -> dict:
    started = time.perf_counter()
    half = args.max_train // 2
    x_c, y_c = windows_of(base, splits["train"]["clean"], half, seed)
    x_f, y_f = windows_of(faulted, splits["train"]["faulted"], half, seed + FAULT_SAMPLE_OFFSET)
    y = np.concatenate((y_c, y_f))
    gbm, logreg = train_baselines(np.concatenate((x_c, x_f)), y, use_cn0=False, seed=seed)
    frozen, frozen_threshold = load_frozen(args.frozen / f"seed_{seed}")
    val = [(base, splits["val"]["clean"]), (faulted, splits["val"]["faulted"])]
    v_c = windows_of(base, splits["val"]["clean"], MAX_VAL_WINDOWS // 2, seed)
    v_f = windows_of(faulted, splits["val"]["faulted"], MAX_VAL_WINDOWS // 2, seed)
    x_val, y_val = np.concatenate((v_c[0], v_f[0])), np.concatenate((v_c[1], v_f[1]))
    thresholds = {
        MODEL_NAME: calibrate_pooled(gbm, val),
        "frozen_recalibrated": calibrate_pooled(frozen, val),
    }
    metrics = {
        "seed": seed,
        "thresholds": thresholds,
        "frozen_threshold": frozen_threshold,
        "train_windows": int(len(y)),
        "train_class_counts": np.bincount(y, minlength=3).tolist(),
        "val_macro_f1": val_macro_f1(gbm, thresholds[MODEL_NAME]["threshold"], x_val, y_val),
        "boosting_iterations": int(gbm.model.n_iter_),
    }
    if seed == args.seeds[0]:
        metrics["clean_refit_max_probability_gap"] = reproduction_gap(
            base, splits["train"]["clean"], v_c[0][:5000], frozen, seed, args.max_train
        )
    metrics["train_sec"] = round(time.perf_counter() - started, 1)
    out = args.out / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / PICKLE_NAME).write_bytes(pickle.dumps((gbm, logreg)))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain gbm_px4 with benign sensor faults")
    parser.add_argument("--base", type=Path, required=True, help="frozen model's dataset")
    parser.add_argument("--faulted", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True, help="results_v2 (read only)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-train", type=int, default=MAX_TRAIN_WINDOWS)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.frozen.resolve():
        parser.error("--out must not be the frozen results folder")
    base, faulted = load_dataset(args.base), load_dataset(args.faulted)
    splits = mission_splits(base, faulted)
    runs = [train_seed(base, faulted, splits, seed, args) for seed in args.seeds]
    best = max(runs, key=lambda m: m["val_macro_f1"])["seed"]
    (args.out / "selected_seed.json").write_text(
        json.dumps({"seed": best, "rule": "highest validation macro F1"})
    )
    print(f"selected seed {best} on validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
