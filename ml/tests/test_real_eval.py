"""Real-log scoring across seeds, the sim-vs-real statistics CLI and the attack-scoring hook."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from sortie.disturbance import CALM_AIR
from sortie.sensors.attacks import Spoofer
from sortie.sensors.channels import CHANNELS
from sortie.sensors.sampling import sample_suite
from sortie.sensors.scenario import IN_DISTRIBUTION, sample_route
from sortie.sensors.truth import fly_truth
from sortie.vehicle import VehicleParams
from test_px4 import _topics

from sortie_ml.attack_score import load_cnn, score_spoofer, window_probabilities
from sortie_ml.evaluation import Detector
from sortie_ml.experiment import main as experiment_main
from sortie_ml.px4 import real_eval, realism, ulog_map, v1_compat


@pytest.fixture(scope="module")
def results(tiny_dirs, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    argv = ["--data", str(tiny_dirs[0]), "--ood", str(tiny_dirs[1]), "--out", str(out)]
    assert experiment_main([*argv, "--epochs", "1", "--max-train", "600", "--seeds", "0", "1"]) == 0
    return out


@pytest.fixture
def fake_ulog(monkeypatch):
    fake = SimpleNamespace(
        data_list=[SimpleNamespace(name=k, data=v, multi_id=0) for k, v in _topics(400.0).items()]
    )
    monkeypatch.setattr(ulog_map, "ULog", lambda *_a, **_k: fake)


def test_segment_scoring_counts_alarm_onsets():
    series = np.zeros((1000, len(CHANNELS)), np.float32)
    series[:, CHANNELS.index("gnss_valid")] = 1.0
    always = Detector("seed_0/gbm_px4", lambda w, _f: np.tile([0.0, 0.1, 0.9], (len(w), 1)))
    scored = real_eval.score_segment(series, [always])
    assert scored["seed_0/gbm_px4"]["alarms"] == 1 and scored["valid_frac"] == 1.0
    assert scored["seed_0/gbm_px4"]["class_frac"][2] == 1


def test_summary_bootstraps_over_logs_and_averages_seeds():
    def log(name: str, hours: float, alarms: tuple[int, int]) -> dict:
        per = {
            f"seed_{s}/{kind}_px4{rule}": alarms[s]
            for s in (0, 1)
            for kind in real_eval.MODEL_KINDS
            for rule in ("", "@argmax")
        }
        return {"log": name, "segments": 1, "hours": hours, "alarms": per}

    logs = [log("a", 0.1, (2, 0)), log("b", 0.1, (0, 0)), {"log": "c", "skipped": "no airspeed"}]
    summary = real_eval.summarize(logs, ["seed_0", "seed_1"])
    assert summary["logs"] == 2 and summary["flight_hours"] == pytest.approx(0.2)
    cell = summary["cnn_px4"]
    assert cell["mean"] == pytest.approx(5.0) and cell["alarms_per_seed"] == [2, 0]
    assert cell["ci_low"] <= cell["mean"] <= cell["ci_high"] and cell["logs_with_alarm_frac"] == 0.5
    with pytest.raises(ValueError):
        real_eval.summarize([{"log": "c", "skipped": "x"}], ["seed_0"])


def test_real_eval_cli_scores_every_seed_on_a_log_folder(results, fake_ulog, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "flight-1.ulg").write_bytes(b"")
    out = tmp_path / "real.json"
    assert real_eval.main(["--logs", str(logs), "--models", str(results), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["summary"]["seeds"] == 2 and result["summary"]["logs"] == 1
    assert set(result["logs"][0]["alarms"]) == {
        f"seed_{s}/{k}_px4{rule}"
        for s in (0, 1)
        for k in real_eval.MODEL_KINDS
        for rule in ("", "@argmax")
    }
    assert {"gbm_px4", "gbm_px4@argmax"} <= set(result["summary"])
    with pytest.raises(SystemExit):
        real_eval.main(["--logs", str(tmp_path / "none"), "--models", str(results), "--out", "x"])
    with pytest.raises(FileNotFoundError):
        real_eval.seed_dirs(tmp_path)


def test_a_log_that_cannot_be_mapped_is_skipped_with_its_reason(monkeypatch, tmp_path):
    def broken(*_args, **_kwargs):
        raise IndexError("empty topic")

    monkeypatch.setattr(ulog_map, "ULog", broken)
    entry = real_eval.score_log(tmp_path / "bad.ulg", [])
    assert entry == {"log": "bad", "skipped": "IndexError: empty topic"}


def test_realism_cli_compares_logs_with_a_sim_dataset(tiny_dirs, fake_ulog, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "flight-1.ulg").write_bytes(b"")
    out = tmp_path / "realism.json"
    argv = ["--logs", str(logs), "--sim", f"v2={tiny_dirs[0]}", "--out", str(out)]
    assert realism.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["real"]["sats_median"]["median"] == 18.0
    assert 4 <= result["sim_v2"]["sats_median"]["median"] <= 45
    assert len(result["real_segments"]) == 1
    with pytest.raises(SystemExit):
        realism.main(["--logs", str(logs), "--sim", "broken", "--out", str(out)])


def test_milestone_1_result_files_get_the_same_bootstrap_summary(tmp_path):
    def segment(alarms: int) -> dict:
        return {"evaluated_sec": 360.0, **{m: {"alarms_p3": alarms} for m in v1_compat.V1_MODELS}}

    v1 = {"logs": [{"log": "a", "segments": [segment(3)]}, {"log": "b", "segments": [segment(1)]}]}
    summary = v1_compat.summarize_v1(v1)
    assert summary["logs"] == 2 and summary["gbm_px4"]["mean"] == pytest.approx(20.0)
    path = tmp_path / "v1.json"
    path.write_text(json.dumps(v1))
    assert v1_compat.main(["--v1", str(path), "--out", str(tmp_path / "s.json")]) == 0
    with pytest.raises(ValueError):
        v1_compat.summarize_v1({"logs": []})


def test_attack_score_is_deterministic_and_sees_a_blatant_spoofer(results):
    model = load_cnn(results / "seed_0" / "cnn_px4.pt", "px4")
    route = sample_route(np.random.default_rng(3), IN_DISTRIBUTION, "m")
    truth = fly_truth(route, VehicleParams(cruise_speed_mps=16.0), CALM_AIR)
    suite = sample_suite(np.random.default_rng(4), IN_DISTRIBUTION)
    spoofer = Spoofer(on_sec=30.0, drift_mps=5.0, drift_dir_deg=0.0, ramp_sec=5.0)
    first = score_spoofer(model, "px4", truth, suite, spoofer, seed=1)
    assert first == score_spoofer(model, "px4", truth, suite, spoofer, seed=1)
    assert first.position_error_m > 50.0 and 0.0 <= first.max_p_spoofed <= 1.0
    assert first.detected == (first.latency_sec is not None)
    strict = score_spoofer(model, "px4", truth, suite, spoofer, seed=1, threshold=1.0)
    assert not strict.detected and strict.max_p_spoofed == first.max_p_spoofed
    still = score_spoofer(model, "px4", truth, suite, Spoofer(30.0, 0.0, 0.0, 5.0), seed=1)
    assert still.position_error_m < 20.0
    ends, probs = window_probabilities(model, np.zeros((250, len(CHANNELS)), np.float32), "px4")
    assert len(ends) == len(probs) and probs.shape[1] == 3
    with pytest.raises(ValueError):
        load_cnn(results / "seed_0" / "cnn_px4.pt", "nope")


def test_ablation_trains_one_model_per_variant_and_seed_and_scores_them(
    tiny_dirs, fake_ulog, tmp_path
):
    from sortie_ml import ablation

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "flight-1.ulg").write_bytes(b"")
    out = tmp_path / "ablation.json"
    argv = ["--variants", f"full={tiny_dirs[0]}", f"other={tiny_dirs[0]}", "--seeds", "0", "1"]
    argv += ["--logs", f"dev={logs}", "--ood", str(tiny_dirs[1]), "--out", str(out)]
    assert ablation.main([*argv, "--max-train", "600"]) == 0
    result = json.loads(out.read_text())
    assert result["variants"] == ["full", "other"] and result["real_logs"]["dev"]["logs"] == 1
    assert result["real_logs"]["dev"]["full"]["n"] == 2
    assert set(result["ood"]["other"]["detected"]) == {"jammed", "spoofed"}
    with pytest.raises(SystemExit):
        ablation.main(["--variants", "broken", "--out", str(out)])
