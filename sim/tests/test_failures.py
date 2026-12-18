"""Failure models: wind, GPS loss (dead reckoning), lost link, attrition, and sampling."""

import json
import random
from pathlib import Path

import pytest

from sortie.disturbance import CALM, Disturbance, DroneFailures, StepEnv, Wind, Window
from sortie.domain import Mission, Route, Waypoint
from sortie.engine import simulate
from sortie.failures import (
    CONTESTED,
    NOMINAL,
    PRESETS,
    FailureConfig,
    planned_duration_sec,
    sample_disturbance,
)
from sortie.geo import haversine_m
from sortie.mission_io import mission_from_dict
from sortie.vehicle import Status, VehicleParams, initial_state, step

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"
PARAMS = VehicleParams()
NORTH = Route("uas-1", (Waypoint(40.0, -86.0, 100, 0), Waypoint(40.02, -86.0, 100, 0)))  # ~2.2 km
NORTH_MISSION = Mission("north", (NORTH,))
WIND_SPEED_MPS = 5.0
NO_FAILURES = DroneFailures()
CALM_AIR = Wind()


def _run(failures: DroneFailures = NO_FAILURES, wind: Wind = CALM_AIR, walk: float = 0.0):
    disturbance = Disturbance(wind=wind, drones=(("uas-1", failures),), heading_walk_deg=walk)
    return simulate(NORTH_MISSION, disturbance=disturbance)


def test_wind_from_speed_points_downwind():
    from_north = Wind.from_speed(10, 0)  # a north wind blows toward the south
    assert from_north.north_mps == pytest.approx(-10)
    assert from_north.east_mps == pytest.approx(0, abs=1e-9)
    assert Wind().is_calm and not from_north.is_calm


def test_headwind_slows_the_leg_and_costs_more_battery_per_km():
    calm = simulate(NORTH_MISSION)
    headwind = _run(wind=Wind.from_speed(WIND_SPEED_MPS, 0))
    tailwind = _run(wind=Wind.from_speed(WIND_SPEED_MPS, 180))
    assert headwind.final.vehicles[0].status is Status.COMPLETE
    # Ground speed 15 - 5 = 10 m/s instead of 15: about 1.5x the flight time.
    assert headwind.final.t_sec / calm.final.t_sec == pytest.approx(1.5, rel=0.03)
    assert tailwind.final.t_sec < calm.final.t_sec

    def battery_per_km(result):
        v = result.final.vehicles[0]
        return (1 - v.battery_frac) / (v.distance_flown_m / 1000)

    assert battery_per_km(headwind) > battery_per_km(calm) > battery_per_km(tailwind)


def test_one_headwind_step_covers_less_ground():
    s0 = initial_state(NORTH, PARAMS)
    s1 = step(s0, NORTH, PARAMS, 1.0, StepEnv(wind=Wind.from_speed(WIND_SPEED_MPS, 0)))
    ground = haversine_m(s0.lat_deg, s0.lon_deg, s1.lat_deg, s1.lon_deg)
    assert ground == pytest.approx(PARAMS.cruise_speed_mps - WIND_SPEED_MPS, rel=1e-3)
    assert s1.distance_flown_m == pytest.approx(ground, rel=1e-3)


def test_calm_disturbance_matches_the_undisturbed_sim_exactly():
    mission = mission_from_dict(json.loads(FIXTURE.read_text()))
    disturbance = sample_disturbance(mission, NOMINAL, PARAMS, random.Random(7))
    assert simulate(mission, disturbance=disturbance) == simulate(mission)


def test_gps_outage_in_a_crosswind_drifts_off_track_and_misses_the_waypoint():
    outage = DroneFailures(gps_outage=Window(0, 10_000))
    crosswind = Wind.from_speed(WIND_SPEED_MPS, 270)  # from the west: pushes east
    final = _run(outage, wind=crosswind).final.vehicles[0]
    # The drone's estimate ignores the wind, so it "arrives" far east of the real waypoint.
    assert final.status is Status.COMPLETE
    assert final.missed_waypoints == 1
    assert haversine_m(final.lat_deg, final.lon_deg, 40.02, -86.0) > 500


def test_gps_outage_heading_walk_makes_the_drone_drift():
    outage = DroneFailures(gps_outage=Window(0, 10_000))
    final = _run(outage, walk=3.0).final.vehicles[0]
    assert haversine_m(final.lat_deg, final.lon_deg, 40.02, -86.0) > PARAMS.arrival_radius_m


def test_gps_returning_snaps_the_estimate_back_and_the_drone_recovers():
    short_outage = DroneFailures(gps_outage=Window(10, 40))
    result = _run(short_outage, wind=Wind.from_speed(WIND_SPEED_MPS, 270))
    mid = next(f for f in result.frames if f.t_sec == 20).vehicles[0]
    assert mid.nav is not None  # dead reckoning during the outage
    final = result.final.vehicles[0]
    assert final.nav is None
    assert (final.status, final.missed_waypoints) == (Status.COMPLETE, 0)


def test_lost_link_flies_home_and_ends_returned():
    result = _run(DroneFailures(comms_loss_sec=30))
    statuses = [f.vehicles[0].status for f in result.frames]
    assert Status.RETURNING in statuses
    final = result.final.vehicles[0]
    assert final.status is Status.RETURNED
    assert haversine_m(final.lat_deg, final.lon_deg, 40.0, -86.0) <= 2 * PARAMS.turn_radius_m


def test_attrition_stops_the_drone_where_it_was_lost():
    result = _run(DroneFailures(loss_sec=20))
    final = result.final.vehicles[0]
    assert final.status is Status.LOST
    assert result.final.t_sec == pytest.approx(20.5)
    assert step(final, NORTH, PARAMS, 1.0, CALM) == final  # lost drones stay put


def test_sampling_is_reproducible_and_never_uses_the_global_rng():
    mission = mission_from_dict(json.loads(FIXTURE.read_text()))
    random.seed(123)
    before = random.random()
    first = sample_disturbance(mission, CONTESTED, PARAMS, random.Random(5))
    second = sample_disturbance(mission, CONTESTED, PARAMS, random.Random(5))
    random.seed(123)
    assert first == second
    assert random.random() == before  # global RNG state untouched


def test_certain_failures_land_inside_the_planned_flight():
    sure = FailureConfig(
        comms_loss_prob=1.0,
        attrition_prob=1.0,
        gps_loss_prob=1.0,
        gps_outage_min_sec=10,
        gps_outage_max_sec=20,
    )
    disturbance = sample_disturbance(NORTH_MISSION, sure, PARAMS, random.Random(1))
    ((_asset, drone),) = disturbance.drones
    planned = planned_duration_sec(NORTH, PARAMS)
    assert 0 <= drone.loss_sec < planned
    assert 0 <= drone.comms_loss_sec < planned
    assert 10 <= drone.gps_outage.end_sec - drone.gps_outage.start_sec <= 20


def test_presets_escalate():
    assert set(PRESETS) == {"nominal", "contested", "harsh"}
    assert PRESETS["nominal"] == FailureConfig()
    assert PRESETS["contested"].gps_loss_prob > 0 and PRESETS["contested"].comms_loss_prob > 0
    harsh = PRESETS["harsh"]
    assert harsh.max_wind_mps > 0 and harsh.attrition_prob > 0
    assert harsh.gps_loss_prob == CONTESTED.gps_loss_prob


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attrition_prob": 1.5},
        {"gps_loss_prob": -0.1},
        {"gps_outage_min_sec": 30, "gps_outage_max_sec": 10},
        {"max_wind_mps": -1},
    ],
)
def test_invalid_configs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        FailureConfig(**kwargs)


def test_drone_without_drawn_failures_still_feels_the_wind():
    disturbance = Disturbance(wind=Wind.from_speed(WIND_SPEED_MPS, 0))  # no per-drone entries
    calm = simulate(NORTH_MISSION)
    assert simulate(NORTH_MISSION, disturbance=disturbance).final.t_sec > calm.final.t_sec
