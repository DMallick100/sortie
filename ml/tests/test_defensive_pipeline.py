"""The defensive run end to end on a tiny dataset: generate, train, evaluate."""

import json
import pickle

import numpy as np
import pytest
from sortie.sensors.dataset import main as generate_main

from sortie_ml.baseline import train_baselines
from sortie_ml.data import gather, load_dataset, select_windows, split_missions
from sortie_ml.defensive import evaluate, generate, train


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("defensive")
    assert generate_main(["--runs", "90", "--out", str(root / "base"), "--seed", "1"]) == 0
    base = load_dataset(root / "base")
    splits = split_missions(base.flight_meta["mission_id"], 0)
    ids = select_windows(base, splits["train"], 1500, 0)
    models = train_baselines(
        gather(base, ids, tuple(base.meta["channels"])),
        base.win_label[ids].astype(np.int64),
        use_cn0=False,
        seed=0,
    )
    frozen = root / "frozen" / "seed_0"
    frozen.mkdir(parents=True)
    (frozen / "baselines_px4.pkl").write_bytes(pickle.dumps(models))
    metrics = {"thresholds": {"gbm_px4": {"threshold": 0.9}}}
    (frozen / "metrics.json").write_text(json.dumps(metrics))
    generate.generate_train(root / "base", root / "data", workers=1)
    generate.generate_heldout(root / "data", 1, {"fresh_in": 12, "fresh_ood": 9})
    args = ["--base", str(root / "base"), "--faulted", str(root / "data" / "train_faulted")]
    args += ["--frozen", str(root / "frozen"), "--out", str(root / "out"), "--seeds", "0"]
    assert train.main([*args, "--max-train", "1500"]) == 0
    return root


def test_faulted_training_set_holds_only_train_and_validation_missions(run_dir):
    base = load_dataset(run_dir / "base")
    faulted = load_dataset(run_dir / "data" / "train_faulted")
    missions = base.flight_meta["mission_id"]
    held_out = set(missions[split_missions(missions, 0)["test"]].tolist())
    assert held_out.isdisjoint(faulted.flight_meta["mission_id"].tolist())


def test_retrained_folder_has_what_the_live_detector_reads(run_dir):
    seed_dir = run_dir / "out" / "seed_0"
    gbm, _ = pickle.loads((seed_dir / "baselines_px4.pkl").read_bytes())
    metrics = json.loads((seed_dir / "metrics.json").read_text())
    assert 0.0 <= metrics["thresholds"]["gbm_px4"]["threshold"] <= 1.0
    assert gbm.model.n_features_in_ == len(gbm.feature_columns)
    assert metrics["clean_refit_max_probability_gap"] >= 0.0


def test_evaluation_reports_both_models_under_both_rules(run_dir):
    out = run_dir / "summary.json"
    args = ["--data", str(run_dir / "data"), "--frozen", str(run_dir / "frozen")]
    args += ["--models", str(run_dir / "out"), "--seeds", "0", "--out", str(out)]
    assert evaluate.main(args) == 0
    result = json.loads(out.read_text())["simulated"]
    assert "fresh_in_severe" in result and "fresh_ood_clean" in result
    for arm in ("frozen", "retrained"):
        for rule in ("same", "recalibrated"):
            entry = result["fresh_in_combined"][arm][rule]
            assert set(entry["per_class"]) == {"normal", "jammed", "spoofed"}
            assert "false_alarms_per_hour" in entry


def test_training_refuses_to_write_into_the_frozen_folder(run_dir):
    folder = str(run_dir / "frozen")
    with pytest.raises(SystemExit):
        train.main(["--base", "x", "--faulted", "y", "--frozen", folder, "--out", folder])
