"""Per-route launch delay: JSON parsing, waiting on the ground, and shifted failure times."""

import random
from dataclasses import replace

import pytest
from scenarios import east_route, mission

from sortie.engine import simulate
from sortie.failures import CONTESTED, HARSH, sample_disturbance
from sortie.mission_io import MissionFormatError, mission_from_dict
from sortie.montecarlo import FailureCause, judge_run, run_batch
from sortie.vehicle import Status, VehicleParams

DELAY_SEC = 60.0


def test_launch_delay_is_optional_in_mission_json(mission_json):
    assert all(r.launch_delay_sec == 0 for r in mission_from_dict(mission_json).routes)
    mission_json["routes"][0]["launchDelaySec"] = 90
    assert mission_from_dict(mission_json).routes[0].launch_delay_sec == 90.0


@pytest.mark.parametrize("bad", [-1, 3601, "soon", True, float("nan"), None])
def test_invalid_launch_delays_are_rejected(mission_json, bad):
    mission_json["routes"][0]["launchDelaySec"] = bad
    with pytest.raises(MissionFormatError, match="launchDelaySec"):
        mission_from_dict(mission_json)


def test_a_delayed_drone_waits_at_its_launch_point_then_flies_the_same_path():
    on_time = simulate(mission(east_route()))
    late = simulate(mission(east_route(delay=DELAY_SEC)))

    waiting = [f.vehicles[0] for f in late.frames if f.t_sec <= DELAY_SEC]
    assert all(v.status is Status.WAITING for v in waiting)
    assert {(v.lat_deg, v.lon_deg, v.battery_frac) for v in waiting} == {
        (on_time.frames[0].vehicles[0].lat_deg, on_time.frames[0].vehicles[0].lon_deg, 1.0)
    }
    assert late.final.t_sec == pytest.approx(on_time.final.t_sec + DELAY_SEC)
    assert late.final.vehicles[0].lat_deg == pytest.approx(on_time.final.vehicles[0].lat_deg)
    assert late.all_complete


def test_failure_times_shift_by_the_delay_with_the_same_draws():
    params = VehicleParams()
    plain = mission(east_route())
    late = mission(east_route(delay=DELAY_SEC))
    for seed in range(20):
        a = dict(sample_disturbance(plain, HARSH, params, random.Random(seed)).drones)["east"]
        b = dict(sample_disturbance(late, HARSH, params, random.Random(seed)).drones)["east"]
        for before, after in ((a.comms_loss_sec, b.comms_loss_sec), (a.loss_sec, b.loss_sec)):
            assert (before is None) == (after is None)
            if before is not None:
                assert after == pytest.approx(before + DELAY_SEC)
        if a.gps_outage is not None:
            assert b.gps_outage.start_sec == pytest.approx(a.gps_outage.start_sec + DELAY_SEC)


def test_a_delayed_drone_that_loses_its_link_is_located_where_it_turned_home():
    late = mission(east_route(delay=DELAY_SEC))
    report = run_batch(late, replace(CONTESTED, comms_loss_prob=1.0, gps_loss_prob=0), runs=3)
    returned = [p for p in report.failure_points if p.cause is FailureCause.RETURNED]
    assert len(returned) == 3
    assert all(p.t_sec > DELAY_SEC for p in returned)  # not the first waiting frame


def test_a_drone_still_waiting_when_time_runs_out_is_incomplete():
    late = mission(east_route(delay=DELAY_SEC))
    result = simulate(late, max_duration_sec=DELAY_SEC / 2)
    assert result.final.vehicles[0].status is Status.WAITING
    outcome = judge_run(late, result)
    assert not outcome.success and outcome.failures[0].cause is FailureCause.INCOMPLETE
