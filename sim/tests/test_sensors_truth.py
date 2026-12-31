"""Truth track from simulate(): speed, wind drift, projection, read-only."""

import math

import numpy as np
import pytest

from sortie.disturbance import Wind
from sortie.domain import Route, Waypoint
from sortie.sensors.truth import SENSOR_DT_SEC, fly_truth, to_local_m, track_from_samples
from sortie.vehicle import VehicleParams

NORTH_ROUTE = Route("t", (Waypoint(40.0, -86.0, 100, 0), Waypoint(40.02, -86.0, 100, 1)))


def test_truth_is_sampled_at_the_sensor_rate_with_cruise_ground_speed():
    truth = fly_truth(NORTH_ROUTE, VehicleParams(), Wind())
    assert np.diff(truth.t_sec) == pytest.approx(SENSOR_DT_SEC)
    speed = np.hypot(truth.vel_n, truth.vel_e)[5:-5]
    assert speed == pytest.approx(15.0, abs=1e-3)
    assert truth.vel_n[10] > 14.9  # flying north


def test_wind_shows_up_in_ground_velocity_but_not_airspeed():
    truth = fly_truth(NORTH_ROUTE, VehicleParams(), Wind(north_mps=0.0, east_mps=4.0))
    heading = np.radians(truth.heading_deg)
    drift_e = (truth.vel_e - 15.0 * np.sin(heading))[5:-5]  # ground minus air velocity
    drift_n = (truth.vel_n - 15.0 * np.cos(heading))[5:-5]
    assert np.median(drift_e) == pytest.approx(4.0, abs=0.05)
    assert np.median(drift_n) == pytest.approx(0.0, abs=0.05)
    assert truth.airspeed_mps == pytest.approx(15.0)


def test_level_flight_has_no_vertical_acceleration_and_arrays_are_read_only():
    truth = fly_truth(NORTH_ROUTE, VehicleParams(), Wind())
    assert np.abs(truth.acc_d).max() < 1e-6
    with pytest.raises(ValueError):
        truth.north_m[0] = 1.0


def test_local_projection_matches_metres_per_degree():
    north, east = to_local_m(np.array([40.001]), np.array([-86.999]), 40.0, -87.0)
    assert north[0] == pytest.approx(111.195, rel=1e-3)
    assert east[0] == pytest.approx(111.195 * math.cos(math.radians(40.0)), rel=1e-3)


def test_track_needs_two_samples():
    one = np.array([0.0])
    with pytest.raises(ValueError):
        track_from_samples(one, one, one, one, one, one, Wind())


def test_too_short_flight_is_rejected():
    tiny = Route("t", (Waypoint(40.0, -86.0, 100, 0), Waypoint(40.0, -86.0, 100, 1)))
    with pytest.raises(ValueError, match="too short"):
        fly_truth(tiny, VehicleParams(), Wind())
