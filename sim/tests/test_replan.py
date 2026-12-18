"""Re-plan on an investigate task: insertion, re-timing, immutability, and feasibility."""

from dataclasses import replace

import pytest

from sortie.domain import Mission, Route, Task, Waypoint
from sortie.geo import haversine_m
from sortie.mission_io import mission_from_dict
from sortie.replan import ReplanError, insert_investigate, next_waypoint_index
from sortie.replan_check import check_replan

CRUISE = 15.0
TARGET = Waypoint(40.4200, -86.9500, 0.0, 0.0)


def _task(target=TARGET, asset_id="uas-1", kind="investigate") -> Task:
    return Task(task_id="t1", asset_id=asset_id, kind=kind, target=target)


def _d(a: Waypoint, b: Waypoint) -> float:
    return haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)


@pytest.fixture
def mission(mission_json) -> Mission:
    return mission_from_dict(mission_json)


def test_target_becomes_the_next_waypoint_and_later_ones_shift(mission):
    old = mission.routes[0].waypoints
    replan = insert_investigate(mission, _task(), next_index=1, cruise_speed_mps=CRUISE)
    new = replan.route.waypoints
    assert len(new) == len(old) + 1 and replan.inserted_index == 1
    assert new[0] == old[0]  # before the target: untouched
    assert (new[1].lat_deg, new[1].lon_deg) == (TARGET.lat_deg, TARGET.lon_deg)
    assert new[1].alt_m == old[0].alt_m  # flies over at the current leg's altitude
    assert new[1].t_sec == pytest.approx(_d(old[0], TARGET) / CRUISE)
    assert new[2].t_sec == pytest.approx(new[1].t_sec + _d(TARGET, old[1]) / CRUISE)
    shift = new[2].t_sec - old[1].t_sec
    assert new[3].t_sec == pytest.approx(old[2].t_sec + shift)  # the rest keeps its pace
    assert replan.added_time_sec == pytest.approx(shift)
    expected_m = _d(old[0], TARGET) + _d(TARGET, old[1]) - _d(old[0], old[1])
    assert replan.added_distance_m == pytest.approx(expected_m)
    assert all(b.t_sec > a.t_sec for a, b in zip(new, new[1:], strict=False))


def test_original_mission_is_not_mutated(mission):
    before = repr(mission)
    replan = insert_investigate(mission, _task(), 1)
    assert repr(mission) == before
    assert replan.mission.routes[1] is mission.routes[1]  # other drones untouched
    assert replan.mission.keep_out_zones == mission.keep_out_zones


def test_past_the_end_appends(mission):
    old = mission.routes[0].waypoints
    replan = insert_investigate(mission, _task(), len(old), CRUISE)
    new = replan.route.waypoints
    assert new[:-1] == old and new[-1].alt_m == old[-1].alt_m
    assert replan.added_time_sec == pytest.approx(_d(old[-1], TARGET) / CRUISE)
    assert replan.added_distance_m == pytest.approx(_d(old[-1], TARGET))


@pytest.mark.parametrize(
    ("task", "index", "message"),
    [
        (_task(asset_id="nope"), 1, "no route for nope"),
        (_task(kind="strike"), 1, "not an investigate task"),
        (Task("t", "uas-1", "investigate", None), 1, "not an investigate task"),
        (_task(), 0, "next waypoint must be 1 to 3"),
        (_task(), 4, "next waypoint must be 1 to 3"),
        (_task(Waypoint(40.4123, -86.9369, 0, 0)), 1, "already flies over"),  # on the start
        (_task(Waypoint(40.4300, -86.9100, 0, 0)), 1, "already flies over"),  # on the next one
    ],
)
def test_impossible_replans_are_refused(mission, task, index, message):
    with pytest.raises(ReplanError, match=message):
        insert_investigate(mission, task, index)


def test_next_waypoint_index_follows_the_plan():
    route = Route(
        "u",
        (Waypoint(0, 0, 100, 0), Waypoint(0, 0.01, 100, 60), Waypoint(0, 0.02, 100, 120)),
        launch_delay_sec=30.0,
    )
    assert next_waypoint_index(route, 0.0) == 1  # still waiting to launch
    assert next_waypoint_index(route, 89.0) == 1
    assert next_waypoint_index(route, 91.0) == 2
    assert next_waypoint_index(route, 500.0) == 3  # finished: append


def test_feasible_replan_completes(mission):
    feasibility = check_replan(mission, insert_investigate(mission, _task(), 1))
    assert feasibility.feasible and feasibility.reason is None
    assert feasibility.outcome == "complete"
    assert 0 < feasibility.battery_frac < 1 and feasibility.finish_t_sec > 0


def test_too_far_target_runs_the_battery_flat(mission):
    far = _task(Waypoint(40.9, -86.9, 0, 0))  # about 54 km away and back
    feasibility = check_replan(mission, insert_investigate(mission, far, 1))
    assert not feasibility.feasible
    assert feasibility.outcome == "battery_depleted"
    assert "can't finish" in feasibility.reason


def test_new_zone_entry_is_infeasible_but_an_old_one_is_not_blamed(mission):
    zone_center = Waypoint(40.435, -86.9175, 0, 0)  # inside stadium-tfr
    # route-2 never entered the zone before, so sending it there is refused.
    task = _task(zone_center, asset_id="route-2")
    raised = replace(mission, routes=(mission.routes[0], _raise(mission.routes[1], 100.0)))
    feasibility = check_replan(raised, insert_investigate(raised, task, 1))
    assert not feasibility.feasible and "stadium-tfr" in feasibility.reason
    # uas-1 already crossed stadium-tfr in the original plan: not the task's fault.
    ok = check_replan(mission, insert_investigate(mission, _task(), 1))
    assert ok.feasible


def _raise(route: Route, alt_m: float) -> Route:
    return replace(route, waypoints=tuple(replace(w, alt_m=alt_m) for w in route.waypoints))
