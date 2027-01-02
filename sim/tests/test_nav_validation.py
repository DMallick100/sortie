"""Analytic and end-to-end invariants for the simulated navigator."""

import math
from dataclasses import replace

import numpy as np
import pytest

from sortie.closedloop.air_tick import AirSample
from sortie.closedloop.episode import NO_ATTACK, sample_episode
from sortie.closedloop.frame import LocalFrame
from sortie.closedloop.gnss_tick import GnssFix
from sortie.closedloop.guidance import Command, Maneuver
from sortie.closedloop.navigator import NavMode, NavState, advance_nav
from sortie.closedloop.world import TICKS_PER_SECOND, start, tick
from sortie.disturbance import CALM_AIR, Wind
from sortie.domain import Route, Waypoint
from sortie.sensors.truth import SENSOR_DT_SEC
from sortie.vehicle import Status

DR = NavMode.DEAD_RECKONING
FIX = GnssFix(True, 20, 45, 2, 14, 1, 900, -900, 100, 12, 2)


@pytest.mark.parametrize(
    ("heading", "north", "east"), [(0, 30, 0), (90, 0, 30), (180, -30, 0), (270, 0, -30)]
)
def test_two_second_cardinal_motion_in_north_east_metres(heading, north, east):
    assert SENSOR_DT_SEC == pytest.approx(0.1)
    assert TICKS_PER_SECOND == 10
    nav = NavState(57, -89)
    for _ in range(20):
        nav = advance_nav(nav, DR, True, FIX, AirSample(heading, 100, 15))
    assert (nav.north_m, nav.east_m) == pytest.approx((57 + north, -89 + east))
    assert (nav.air_path_n, nav.air_path_e) == pytest.approx((north, east), abs=1e-9)
    assert nav.coast_ticks == 20
    assert not nav.wind_started


def test_discrete_turn_uses_current_heading_and_wraps_north():
    # 120 right-endpoint samples, 3 degrees per tick, make one full turn.
    # Uniformly spaced unit vectors cancel over a full turn and have the
    # geometric-series sum below after one quarter-turn.
    phase = complex(math.cos(math.pi / 60), math.sin(math.pi / 60))
    nav = NavState(0, 0)
    for k in range(1, 121):
        nav = advance_nav(nav, DR, True, FIX, AirSample((k * 3) % 360, 100, 20))
        if k == 30:
            expected = 2 * phase * (1 - phase**30) / (1 - phase)
            assert (nav.north_m, nav.east_m) == pytest.approx((expected.real, expected.imag))
    assert (nav.north_m, nav.east_m) == pytest.approx((0, 0), abs=1e-10)


def test_wind_is_learned_from_velocity_then_frozen_until_a_valid_gnss_update():
    air = AirSample(0, 100, 10)
    nav = advance_nav(NavState(0, 0), NavMode.GNSS, True, FIX, air)
    assert nav[:6] == pytest.approx((900, -900, 2, 2, True, 0))
    for mode in (DR, NavMode.GNSS):
        nav = advance_nav(nav, mode, False, FIX, air)
    assert nav[:6] == pytest.approx((902.4, -899.6, 2, 2, True, 2))
    nav = advance_nav(nav, NavMode.GNSS, True, FIX._replace(vel_n=16, vel_e=-2), air)
    assert nav[:6] == pytest.approx((900, -900, 2.02, 1.98, True, 0))


def test_local_frame_axes_at_60_degrees_latitude():
    frame = LocalFrame(60, -100)
    # For a 6,371,008.8 m sphere, 0.01 degrees is ~1,111.951 m at the equator.
    expected = (1111.950802, -555.975401)
    assert frame.to_local(60.01, -100.01) == pytest.approx(expected, abs=1e-5)
    assert frame.to_geo(*expected) == pytest.approx((60.01, -100.01), abs=1e-9)


def _ideal_level_world(wind=CALM_AIR, route_ne=((0, 0), (1200, 0))):
    frame = LocalFrame(40, -100)
    route = Route(
        "ideal",
        tuple(
            Waypoint(*frame.to_geo(n, e), alt_m=100, t_sec=float(i))
            for i, (n, e) in enumerate(route_ne)
        ),
    )
    episode = sample_episode(0, NO_ATTACK)
    episode = replace(
        episode,
        route=route,
        zones=(),
        wind=wind,
        params=replace(episode.params, cruise_speed_mps=15),
        max_ticks=800,
    )
    plan, state = start(episode)
    plan = replace(
        plan,
        wind_slow=np.zeros_like(plan.wind_slow),
        gust=np.zeros_like(plan.gust),
        heading_err=np.zeros_like(plan.heading_err),
        airspeed_noise=np.zeros_like(plan.airspeed_noise),
        trim_sideslip_deg=0,
        skid_gain_sec=0,
        aoa_trim_rad=0,
        airspeed_scale=1,
        airspeed_offset=0,
    )
    return episode, plan, state


@pytest.mark.parametrize(("wind", "true_east"), [(Wind(), 0), (Wind(east_mps=4), 240)])
def test_world_straight_first_minute_on_ideal_air_data(wind, true_east):
    episode, plan, state = _ideal_level_world(wind)
    for _ in range(600):
        state, _ = tick(episode, plan, state, Command(DR))
    assert state.k == state.nav.coast_ticks == 600
    assert state.vehicle.status is Status.FLYING
    assert not state.nav.wind_started
    assert (state.nav.north_m, state.nav.east_m) == pytest.approx((900, 0), abs=0.01)
    assert (state.true.north_m, state.true.east_m) == pytest.approx((900, true_east), abs=0.04)


def test_world_tracks_a_level_turn_with_ideal_air_data():
    episode, plan, state = _ideal_level_world(route_ne=((0, 0), (240, 0), (240, 900)))
    for _ in range(400):
        state, _ = tick(episode, plan, state, Command(DR))
    assert state.vehicle.status is Status.FLYING
    assert state.vehicle.next_wp == 2
    assert 80 < state.true.heading_deg < 100
    assert state.true.east_m > 300
    assert (state.nav.north_m, state.nav.east_m) == pytest.approx(
        (state.true.north_m, state.true.east_m), abs=0.06
    )


@pytest.mark.parametrize(("target_alt", "expected_alt"), [(220, 130), (0, 70)])
def test_ideal_calm_vertical_motion_preserves_horizontal_distance(target_alt, expected_alt):
    episode, plan, state = _ideal_level_world()
    launch, destination = episode.route.waypoints
    route = replace(episode.route, waypoints=(launch, replace(destination, alt_m=target_alt)))
    episode = replace(episode, route=route, synthetic_horizontal_air_data=True)
    for _ in range(100):
        state, _ = tick(episode, plan, state, Command(DR))
    assert state.true.alt_m == pytest.approx(expected_alt)
    assert state.true.north_m == pytest.approx(150)
    assert state.air.airspeed_mps == pytest.approx(15)
    assert state.nav.north_m == pytest.approx(state.true.north_m, abs=0.01)


def test_synthetic_horizontal_air_data_keeps_sensor_errors():
    episode, plan, state = _ideal_level_world()
    episode = replace(episode, synthetic_horizontal_air_data=True)
    plan = replace(
        plan,
        airspeed_scale=1.1,
        airspeed_offset=-0.25,
        airspeed_noise=np.full_like(plan.airspeed_noise, 0.75),
        heading_err=np.full_like(plan.heading_err, 30),
    )
    state, _ = tick(episode, plan, state, Command(DR, climb=True))
    assert state.true.alt_m == pytest.approx(100.3)
    assert state.air.airspeed_mps == pytest.approx(17)
    assert (state.nav.north_m, state.nav.east_m) == pytest.approx(
        (1.7 * math.cos(math.radians(30)), 1.7 * math.sin(math.radians(30)))
    )


@pytest.mark.parametrize(
    ("maneuver", "battery_wh", "terminal_status", "wind", "expected_ground_step"),
    [
        (Maneuver.ROUTE, 100, Status.COMPLETE, CALM_AIR, 1.5),
        (Maneuver.RETURN, 100, Status.RETURNED, CALM_AIR, 1.5),
        (Maneuver.ROUTE, 0.001, Status.BATTERY_DEPLETED, CALM_AIR, 1.5),
        (Maneuver.ROUTE, 0.001, Status.BATTERY_DEPLETED, Wind(north_mps=-15), 0),
    ],
)
def test_ideal_stop_integrates_the_terminal_air_motion(
    maneuver, battery_wh, terminal_status, wind, expected_ground_step
):
    episode, plan, state = _ideal_level_world(wind=wind, route_ne=((0, 0), (90, 0)))
    episode = replace(
        episode,
        params=replace(episode.params, battery_wh=battery_wh),
        synthetic_horizontal_air_data=True,
    )
    for _ in range(100):
        previous = state
        state, _ = tick(episode, plan, state, Command(DR, maneuver))
        if state.vehicle.status is terminal_status:
            break
    assert state.vehicle.status is terminal_status
    assert state.vehicle.speed_mps == 0
    assert state.air.airspeed_mps == pytest.approx(15)
    true_step = state.true.north_m - previous.true.north_m
    assert true_step == pytest.approx(expected_ground_step, abs=1e-6)
    assert state.nav.north_m - previous.nav.north_m == pytest.approx(1.5, abs=0.01)

    stationary, _ = tick(episode, plan, state, Command(DR))
    assert stationary.vehicle.status is terminal_status
    assert stationary.true.north_m == state.true.north_m
    assert stationary.air.airspeed_mps == 0
    assert stationary.nav.north_m == state.nav.north_m
