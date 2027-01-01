"""Round-2 figures render from result files and stay small."""

import json
from pathlib import Path

import pytest

from sortie_ml.plots_v2 import ALL_MODELS, PX4_MODELS, REALISM_STATS, main

V1_METRICS = Path(__file__).resolve().parents[1] / "results" / "v1" / "metrics.json"


def _cell(value: float) -> dict:
    return {"mean": value, "std": 0.1, "n": 5, "ci_low": value * 0.5, "ci_high": value * 1.5}


def _v2_dir(tmp_path: Path) -> Path:
    split = {
        m: {"false_alarms_per_hour": _cell(2.0), "detected": {"spoofed": _cell(0.5)}}
        for m in ALL_MODELS
    }
    folder = tmp_path / "v2"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"in_distribution_test": split, "ood": split}))
    real = {"summary": {m: _cell(8.0) for m in PX4_MODELS}}
    (folder / "real_px4_dev.json").write_text(json.dumps(real))
    (folder / "real_px4_dev_v1.json").write_text(json.dumps({m: _cell(0.0) for m in PX4_MODELS}))
    band = {"p10": 0.5, "median": 1.0, "p90": 2.0}
    realism = {src: {key: band for key, _ in REALISM_STATS} for src in ("real", "sim_v1", "sim_v2")}
    (folder / "realism_dev.json").write_text(json.dumps(realism))
    return folder


def test_round_2_figures_are_written_and_small(tmp_path):
    out = tmp_path / "png"
    argv = ["--v1", str(V1_METRICS.parent), "--v2", str(_v2_dir(tmp_path)), "--out", str(out)]
    assert main(argv) == 0
    for name in ("r2_false_alarms.png", "r2_ood_spoofing.png", "r2_sim_vs_real.png"):
        assert 1_000 < (out / name).stat().st_size < 300_000


def test_missing_results_are_reported(tmp_path):
    with pytest.raises(SystemExit):
        main(["--v1", str(tmp_path), "--v2", str(tmp_path), "--out", str(tmp_path)])
