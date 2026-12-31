"""End to end: train every detector on tiny data, score in-distribution and OOD, plot."""

import json

import pytest

from sortie_ml.experiment import main, parse_args
from sortie_ml.plots import main as plots_main


def test_experiment_writes_metrics_models_and_plots(tiny_dirs, tmp_path):
    in_dir, ood_dir = tiny_dirs
    out = tmp_path / "results"
    argv = [
        "--data",
        str(in_dir),
        "--ood",
        str(ood_dir),
        "--out",
        str(out),
        "--epochs",
        "1",
        "--max-train",
        "800",
    ]
    assert main(argv) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    names = set(metrics["in_distribution_test"]["windows"])
    assert names == {f"{m}_{s}" for m in ("gbm", "logreg", "cnn") for s in ("full", "px4")}
    stream = metrics["ood"]["streaming"]["cnn_full"]["persistence_3"]
    assert {"false_alarms", "latency"} <= set(stream)
    assert metrics["training"]["full"]["cnn_parameters"] < 100_000
    assert (out / "cnn_px4.pt").exists() and (out / "baselines_full.pkl").exists()
    assert plots_main(["--metrics", str(out / "metrics.json"), "--out", str(tmp_path / "png")]) == 0
    assert (tmp_path / "png" / "latency.png").stat().st_size < 300_000


def test_bad_arguments_are_rejected(tmp_path):
    base = ["--data", str(tmp_path), "--ood", str(tmp_path), "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        parse_args([*base, "--channel-sets", "bogus"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--epochs", "0"])
