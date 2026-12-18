import pytest

from sortie.domain import Route, Waypoint
from sortie.geo import haversine_m
from sortie.vehicle import Status, VehicleParams, initial_state, step


def _route(*points: tuple[float, float, float]) -> Route:
    return Route("uas-1", tuple(Waypoint(lat, lon, alt, 0) for lat, lon, alt in points))


NORTH_ROUTE = _route((40.0, -86.0, 100), (40.01, -86.0, 100))  # ~1.1 km due north
PARAMS = VehicleParams()


def test_initial_state_starts_at_first_waypoint_facing_the_second():
    s = initial_state(NORTH_ROUTE, PARAMS)
    assert (s.lat_deg, s.lon_deg, s.next_wp, s.status) == (40.0, -86.0, 1, Status.FLYING)
    assert s.heading_deg == pytest.approx(0, abs=1e-6)


def test_initial_state_rejects_single_waypoint_route():
    with pytest.raises(ValueError, match="at least 2 waypoints"):
        initial_state(_route((40, -86, 100)), PARAMS)


def test_step_moves_speed_times_dt_and_does_not_mutate():
    s0 = initial_state(NORTH_ROUTE, PARAMS)
    s1 = step(s0, NORTH_ROUTE, PARAMS, 2.0)
    moved = haversine_m(s0.lat_deg, s0.lon_deg, s1.lat_deg, s1.lon_deg)
    assert moved == pytest.approx(PARAMS.cruise_speed_mps * 2.0, rel=1e-6)
    assert s0.lat_deg == 40.0  # original untouched


def test_turn_is_limited_by_max_turn_rate():
    # Facing north, target due east: wants +90 deg, may only turn 30 deg/s * 1 s.
    route = _route((40.0, -86.0, 100), (40.0, -85.99, 100))
    s0 = initial_state(NORTH_ROUTE, PARAMS)
    s1 = step(s0, route, PARAMS, 1.0)
    assert s1.heading_deg == pytest.approx(30, abs=0.5)


def test_climb_is_limited_by_climb_rate():
    route = _route((40.0, -86.0, 100), (40.01, -86.0, 200))
    s1 = step(initial_state(route, PARAMS), route, PARAMS, 1.0)
    assert s1.alt_m == pytest.approx(100 + PARAMS.climb_rate_mps)


def test_battery_drains_and_depletion_stops_the_drone():
    tiny = VehicleParams(battery_wh=0.01, power_w=150)  # 0.24 s of flight
    s = step(initial_state(NORTH_ROUTE, tiny), NORTH_ROUTE, tiny, 1.0)
    assert s.status is Status.BATTERY_DEPLETED
    assert s.battery_frac == 0
    assert step(s, NORTH_ROUTE, tiny, 1.0) == s  # finished drones don't move


def test_flies_the_route_to_completion():
    s = initial_state(NORTH_ROUTE, PARAMS)
    for _ in range(1000):
        s = step(s, NORTH_ROUTE, PARAMS, 0.5)
        if s.status is not Status.FLYING:
            break
    assert s.status is Status.COMPLETE
    assert haversine_m(s.lat_deg, s.lon_deg, 40.01, -86.0) <= PARAMS.arrival_radius_m + 10


def test_waypoint_inside_turning_circle_is_captured_not_orbited():
    # Second waypoint sits 30 m to the side: too tight to hit head-on at a 28.6 m turn radius.
    route = _route((40.0, -86.0, 100), (40.0, -86.00035, 100), (40.01, -86.0, 100))
    s = initial_state(_route((40.0, -86.0, 100), (40.01, -86.0, 100)), PARAMS)  # facing north
    for _ in range(2000):
        s = step(s, route, PARAMS, 0.5)
        if s.status is not Status.FLYING:
            break
    assert s.status is Status.COMPLETE
