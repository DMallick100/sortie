"""4D conflict detection: aircraft, drone pairs, and keep-out zones."""

import pytest
from scenarios import (
    ALT_M,
    CROSS_M,
    CROSS_T_SEC,
    LAUNCH_SEC,
    aircraft,
    crossing,
    east_route,
    head_on,
    mission,
    north_route,
    point,
)

from sortie.deconflict import (
    AIRCRAFT_HORIZONTAL_M,
    ConflictKind,
    DeconflictConfig,
    Separation,
    find_conflicts,
)
from sortie.engine import simulate
from sortie.geo import haversine_m
from sortie.mission_io import mission_from_dict
from sortie.zones import find_violations

HEAD_ON_TOLERANCE_SEC = 10


def test_head_on_aircraft_at_the_same_altitude_is_a_conflict():
    conflicts = find_conflicts(mission(east_route()), [head_on()], LAUNCH_SEC)

    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict.kind is ConflictKind.AIRCRAFT
    assert (conflict.asset_id, conflict.other) == ("east", "TEST1")
    assert conflict.start_t_sec < CROSS_T_SEC < conflict.end_t_sec
    assert conflict.closest.t_sec == pytest.approx(CROSS_T_SEC, abs=HEAD_ON_TOLERANCE_SEC)
    assert conflict.closest.horizontal_m < 100 and conflict.closest.vertical_m == 0
    assert haversine_m(*point(CROSS_M), conflict.closest.lat_deg, conflict.closest.lon_deg) < 200
    assert conflict.prediction_age_sec == conflict.start_t_sec  # reported at launch time


def test_300_m_of_vertical_separation_is_no_conflict():
    assert find_conflicts(mission(east_route()), [head_on(alt_m=ALT_M + 300)], LAUNCH_SEC) == ()


def test_ground_elevation_puts_drone_heights_on_the_aircraft_sea_level_scale():
    # Drone at 100 m above ground on 185 m terrain flies at 285 m above sea level.
    plane = head_on(alt_m=285.0)
    assert find_conflicts(mission(east_route()), [plane], LAUNCH_SEC) == ()
    config = DeconflictConfig(ground_elevation_m=185.0)
    assert len(find_conflicts(mission(east_route()), [plane], LAUNCH_SEC, config)) == 1


@pytest.mark.parametrize(
    "plane_kwargs",
    [{"on_ground": True}, {"alt_m": None}],
)
def test_aircraft_on_the_ground_or_without_altitude_are_skipped(plane_kwargs):
    base = head_on()
    plane = aircraft(
        base.lat_deg,
        base.lon_deg,
        plane_kwargs.get("alt_m", ALT_M),
        base.track_deg,
        base.ground_speed_mps,
        on_ground=plane_kwargs.get("on_ground", False),
    )
    assert find_conflicts(mission(east_route()), [plane], LAUNCH_SEC) == ()


def test_far_away_aircraft_are_no_conflict():
    far = aircraft(45.0, -80.0, ALT_M, 90.0, 200.0)
    assert find_conflicts(mission(east_route()), [far], LAUNCH_SEC) == ()


def test_a_crossing_conflict_is_one_continuous_episode():
    conflicts = find_conflicts(mission(east_route()), [crossing()], LAUNCH_SEC)
    assert len(conflicts) == 1
    duration = conflicts[0].end_t_sec - conflicts[0].start_t_sec
    # Inside 1000 m for roughly 2 * 1000 / sqrt(60^2 + 15^2) = 32 s.
    assert 20 < duration < 40


def test_drones_crossing_at_the_same_time_conflict():
    conflicts = find_conflicts(mission(east_route(), north_route()), [], LAUNCH_SEC)
    assert [(c.kind, c.asset_id, c.other) for c in conflicts] == [
        (ConflictKind.DRONE, "east", "north")
    ]
    assert conflicts[0].closest.t_sec == pytest.approx(CROSS_T_SEC, abs=HEAD_ON_TOLERANCE_SEC)
    assert conflicts[0].involves("north") and conflicts[0].involves("east")


def test_drones_crossing_the_same_point_at_different_times_do_not():
    late = north_route(delay=60)
    assert find_conflicts(mission(east_route(), late), [], LAUNCH_SEC) == ()


def test_a_waiting_drone_is_not_airborne_so_traffic_overhead_is_fine():
    # The aircraft passes the launch point at about T+175 s; the drone is still on the ground.
    delayed = east_route(delay=300)
    assert find_conflicts(mission(delayed), [head_on()], LAUNCH_SEC) == ()


def test_only_asset_limits_the_check_to_one_drone():
    both = mission(east_route(), north_route())
    assert find_conflicts(both, [], LAUNCH_SEC, only_asset="north")
    apart = mission(east_route(), north_route(delay=300))  # north waits on the ground
    assert {c.asset_id for c in find_conflicts(apart, [head_on()], LAUNCH_SEC)} == {"east"}
    assert find_conflicts(apart, [head_on()], LAUNCH_SEC, only_asset="north") == ()


def test_sample_mission_has_exactly_the_stadium_zone_conflict(mission_json):
    sample = mission_from_dict(mission_json)
    conflicts = find_conflicts(sample, [], LAUNCH_SEC)

    assert [(c.kind, c.asset_id, c.other) for c in conflicts] == [
        (ConflictKind.ZONE, "uas-1", "stadium-tfr")
    ]
    first_entry = find_violations(simulate(sample).frames, sample.keep_out_zones)[0]
    assert conflicts[0].start_t_sec == first_entry.t_sec
    assert conflicts[0].end_t_sec > conflicts[0].start_t_sec


def test_separation_severity_and_breach():
    sep = Separation(AIRCRAFT_HORIZONTAL_M, 150.0)
    assert sep.breached(999, 149) and not sep.breached(1000, 0) and not sep.breached(0, 150)
    assert sep.severity(500, 30) == 0.5
