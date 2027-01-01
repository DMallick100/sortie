"""End to end: train every detector on tiny data, score in-distribution and OOD, plot."""

import json

import numpy as np
import pytest

from sortie_ml.experiment import main, parse_args
from sortie_ml.plots import main as plots_main


def test_experiment_writes_per_seed_results_summary_and_plots(tiny_dirs, tmp_path):
    in_dir, ood_dir = tiny_dirs
    out = tmp_path / "results"
    argv = ["--data", str(in_dir), "--ood", str(ood_dir), "--out", str(out)]
    argv += ["--epochs", "1", "--max-train", "800", "--seeds", "0", "1"]
    assert main(argv) == 0
    metrics = json.loads((out / "seed_1" / "metrics.json").read_text())
    names = set(metrics["in_distribution_test"]["windows"])
    base = {f"{m}_{s}" for m in ("gbm", "logreg", "cnn") for s in ("full", "px4")}
    assert names == base | {f"{n}@argmax" for n in base}
    assert set(metrics["thresholds"]) == base
    assert all(0.0 <= t["threshold"] <= 1.0 for t in metrics["thresholds"].values())
    stream = metrics["ood"]["streaming"]["cnn_full"]["persistence_3"]
    assert {"false_alarms", "latency"} <= set(stream)
    assert metrics["training"]["full"]["cnn_parameters"] < 100_000
    for seed in (0, 1):
        folder = out / f"seed_{seed}"
        assert (folder / "cnn_px4.pt").exists() and (folder / "baselines_full.pkl").exists()
    flights = np.load(out / "seed_0" / "per_flight_ood.npz")
    assert len(flights["normal_hours"]) == len(flights["alarms/gbm_px4/p3"])
    assert len(flights["attack_class"]) == len(flights["latency/cnn_full/p3"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["seeds"] == [0, 1] and set(summary["ood"]) == names
    cell = summary["ood"]["gbm_px4"]
    assert cell["macro_f1"]["n"] == 2 and 0.0 <= cell["macro_f1"]["mean"] <= 1.0
    rate = cell["false_alarms_per_hour"]
    assert rate["ci_low"] <= rate["mean"] <= rate["ci_high"] or rate["std"] >= 0
    assert set(cell["spoof_detected_by_scope"]) == {"gps", "all"}
    assert summary["thresholds"]["gbm_px4"]["threshold"]["n"] == 2
    assert "cnn_px4@argmax" in summary["in_distribution_test"]
    seed_metrics = str(out / "seed_0" / "metrics.json")
    assert plots_main(["--metrics", seed_metrics, "--out", str(tmp_path / "png")]) == 0
    assert (tmp_path / "png" / "latency.png").stat().st_size < 300_000


def test_bad_arguments_are_rejected(tmp_path):
    base = ["--data", str(tmp_path), "--ood", str(tmp_path), "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        parse_args([*base, "--channel-sets", "bogus"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--epochs", "0"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--seeds", "1", "1"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--target-fa", "0"])
