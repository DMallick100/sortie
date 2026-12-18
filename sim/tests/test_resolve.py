"""Resolution search: every option is the smallest of its kind and verified to clear."""

from dataclasses import replace

import pytest
from scenarios import (
    ALT_M,
    LAUNCH_SEC,
    crossing,
    east_route,
    head_on,
    mission,
    north_route,
    point,
    route,
)

from sortie.airspace_wire import route_to_dict
from sortie.deconflict import find_conflicts
from sortie.detour import detour_route, route_length_m
from sortie.domain import KeepOutZone
from sortie.failures import NOMINAL
from sortie.mission_io import mission_from_dict
from sortie.montecarlo import run_batch
from sortie.protocol import check_flyable
from sortie.resolve import (
    DELAY_STEP_SEC,
    MAX_ALT_M,
    MIN_ALT_M,
    format_duration,
    suggest_resolutions,
    with_route,
)


def resolve(m, aircraft=()):
    conflicts = find_conflicts(m, aircraft, LAUNCH_SEC)
    assert conflicts, "the scenario should start with a conflict"
    return suggest_resolutions(m, conflicts, aircraft, LAUNCH_SEC)


def still_conflicted(m, new_route, aircraft=()):
    trial = with_route(m, new_route)
    return find_conflicts(trial, aircraft, LAUNCH_SEC, only_asset=new_route.asset_id)


def test_a_launch_delay_clears_a_timing_conflict_and_is_the_smallest_that_does():
    m, traffic = mission(east_route()), [crossing()]
    delays = [r for r in resolve(m, traffic) if r.kinds == ("delay",)]

    assert len(delays) == 1
    option = delays[0]
    assert option.description == f"Delay east launch {format_duration(option.added_delay_sec)}"
    assert option.route.launch_delay_sec == option.added_delay_sec
    assert still_conflicted(m, option.route, traffic) == ()
    one_step_less = replace(option.route, launch_delay_sec=option.added_delay_sec - DELAY_STEP_SEC)
    assert still_conflicted(m, one_step_less, traffic)


def test_an_altitude_change_clears_a_vertical_conflict():
    # Aircraft 130 m above the drone: inside the 150 m band. 30 m lower gives 160 m.
    m, traffic = mission(east_route()), [head_on(alt_m=ALT_M + 130)]
    altitude = [r for r in resolve(m, traffic) if r.kinds == ("altitude",)]

    assert [r.description for r in altitude] == ["Fly east 30 m lower"]
    assert altitude[0].altitude_offset_m == -30
    assert all(w.alt_m == ALT_M - 30 for w in altitude[0].route.waypoints)
    assert still_conflicted(m, altitude[0].route, traffic) == ()


def test_altitude_options_stay_inside_the_legal_band():
    m, traffic = mission(east_route(alt_m=MIN_ALT_M)), [head_on(alt_m=MIN_ALT_M + 100)]
    for option in resolve(m, traffic):
        alts = [w.alt_m for w in option.route.waypoints]
        assert MIN_ALT_M <= min(alts) and max(alts) <= MAX_ALT_M


def test_drone_pair_conflicts_get_options_for_both_drones():
    m = mission(east_route(), north_route())
    options = resolve(m)
    assert {r.asset_id for r in options} == {"east", "north"}
    for option in options:
        assert still_conflicted(m, option.route) == ()


def test_detour_clears_the_stadium_and_makes_nominal_success_100_percent(mission_json):
    sample = mission_from_dict(mission_json)
    options = resolve(sample)

    assert [r.kinds for r in options] == [("detour",)]
    detour = options[0]
    assert detour.description.startswith("Detour uas-1 around stadium-tfr (+")
    assert detour.added_distance_m == pytest.approx(
        route_length_m(detour.route) - route_length_m(sample.routes[0])
    )
    assert len(detour.route.waypoints) > len(sample.routes[0].waypoints)

    fixed = with_route(sample, detour.route)
    assert find_conflicts(fixed, (), LAUNCH_SEC) == ()
    # The new route round-trips through the mission format and passes validation.
    as_json = {**mission_json, "routes": [route_to_dict(r) for r in fixed.routes]}
    check_flyable(mission_from_dict(as_json))
    times = [w.t_sec for w in detour.route.waypoints]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert run_batch(sample, NOMINAL, runs=3).success_rate == 0
    assert run_batch(fixed, NOMINAL, runs=3).success_rate == 1


def test_inputs_are_never_changed(mission_json):
    sample = mission_from_dict(mission_json)
    before = replace(sample)
    resolve(sample)
    assert sample == before


def test_a_waypoint_inside_the_zone_has_no_detour():
    zone = _zone_around(point(2000), half_deg=0.005)
    three_points = route("east", [point(0), point(2000), point(4000)])
    m = replace(mission(three_points), keep_out_zones=(zone,))
    assert resolve(m) == ()
    assert detour_route(m.routes[0], (zone,), 150, 15) is None


def test_detour_goes_round_a_zone_on_a_straight_leg():
    zone = _zone_around(point(2000), half_deg=0.003)
    m = replace(mission(east_route()), keep_out_zones=(zone,))
    (option,) = resolve(m)
    assert option.kinds == ("detour",)
    assert len(option.route.waypoints) == 4  # two corners on the shorter side
    assert option.added_distance_m > 0


@pytest.mark.parametrize(
    ("seconds", "text"), [(30, "30 s"), (90, "90 s"), (150, "2 min 30 s"), (600, "10 min")]
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


def _zone_around(center, half_deg):
    lat, lon = center
    square = (
        (lat - half_deg, lon - half_deg),
        (lat - half_deg, lon + half_deg),
        (lat + half_deg, lon + half_deg),
        (lat + half_deg, lon - half_deg),
    )
    return KeepOutZone("box", polygon=square, floor_m=0, ceiling_m=500)
