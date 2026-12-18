import json
from dataclasses import replace
from pathlib import Path

import pytest

from sortie.failures import CONTESTED, HARSH, NOMINAL, FailureConfig
from sortie.mission_io import mission_from_dict
from sortie.montecarlo import FailureCause, run_batch

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"
SAMPLE = mission_from_dict(json.loads(FIXTURE.read_text()))
NO_ZONES = replace(SAMPLE, keep_out_zones=())
RUNS = 100


def _counts(report) -> dict[FailureCause, int]:
    return dict(report.cause_counts)


def test_nominal_mission_without_zone_crossings_always_succeeds():
    report = run_batch(NO_ZONES, NOMINAL, runs=RUNS, seed=1)
    assert (report.runs, report.successes, report.success_rate) == (RUNS, RUNS, 1.0)
    assert report.ci_low == pytest.approx(0.963, abs=1e-3) and report.ci_high == 1.0
    assert all(d.completion_rate == 1.0 for d in report.per_drone)
    assert set(_counts(report).values()) == {0}
    assert report.failure_points == ()


def test_sample_mission_flags_uas_1_entering_the_zone_every_nominal_run():
    report = run_batch(SAMPLE, NOMINAL, runs=10, seed=1)
    assert report.successes == 0
    assert _counts(report)[FailureCause.ZONE_VIOLATION] == 10
    assert {(p.cause, p.asset_id) for p in report.failure_points} == {
        (FailureCause.ZONE_VIOLATION, "uas-1")
    }
    # Zone entry doesn't stop the drone: both still complete their routes.
    assert [d.completion_rate for d in report.per_drone] == [1.0, 1.0]


def test_certain_attrition_means_zero_success():
    report = run_batch(NO_ZONES, FailureConfig(attrition_prob=1.0), runs=RUNS, seed=1)
    assert report.successes == 0 and report.success_rate == 0.0
    assert _counts(report)[FailureCause.LOST] == RUNS * len(NO_ZONES.routes)
    assert all(d.completion_rate == 0.0 for d in report.per_drone)
    assert len(report.failure_points) == RUNS * len(NO_ZONES.routes)


def test_certain_lost_link_counts_as_returned():
    report = run_batch(NO_ZONES, FailureConfig(comms_loss_prob=1.0), runs=10, seed=1)
    assert report.successes == 0
    assert _counts(report)[FailureCause.RETURNED] == 10 * len(NO_ZONES.routes)


def test_tiny_battery_counts_as_battery_failure():
    from sortie.vehicle import VehicleParams

    report = run_batch(NO_ZONES, NOMINAL, runs=3, seed=1, params=VehicleParams(battery_wh=1))
    assert _counts(report)[FailureCause.BATTERY] == 3 * len(NO_ZONES.routes)


def test_same_seed_same_report_different_seed_different_report():
    first = run_batch(SAMPLE, HARSH, runs=50, seed=42)
    again = run_batch(SAMPLE, HARSH, runs=50, seed=42)
    other = run_batch(SAMPLE, HARSH, runs=50, seed=43)
    assert first == again  # runtime_sec is excluded from equality
    assert first != other


def test_contested_is_worse_than_nominal_but_not_hopeless():
    report = run_batch(NO_ZONES, CONTESTED, runs=RUNS, seed=1)
    assert 0 < report.success_rate < 1
    assert report.ci_low < report.success_rate < report.ci_high
    counts = _counts(report)
    assert counts[FailureCause.RETURNED] > 0
    assert counts[FailureCause.LOST] == 0  # contested has no attrition


def test_report_records_flight_time_and_runtime():
    report = run_batch(NO_ZONES, NOMINAL, runs=2, seed=1)
    assert report.mean_flight_time_sec > 0
    assert report.runtime_sec > 0
    assert [c for c, _ in report.cause_counts] == list(FailureCause)


def test_rejects_zero_runs():
    with pytest.raises(ValueError):
        run_batch(SAMPLE, NOMINAL, runs=0)


def test_drone_still_flying_at_timeout_is_incomplete():
    from sortie.engine import simulate
    from sortie.montecarlo import judge_run

    outcome = judge_run(NO_ZONES, simulate(NO_ZONES, max_duration_sec=10))
    assert not outcome.success
    assert {f.cause for f in outcome.failures} == {FailureCause.INCOMPLETE}
    assert outcome.completed == frozenset()
