import pytest

from sortie.geo import bearing_deg, destination, haversine_m, wrap_180


def test_one_degree_of_latitude_is_about_111_km():
    assert haversine_m(0, 0, 1, 0) == pytest.approx(111_195, abs=10)


@pytest.mark.parametrize(
    ("lat2", "lon2", "expected"),
    [(1, 0, 0), (0, 1, 90), (-1, 0, 180), (0, -1, 270)],
)
def test_bearing_points_the_compass_way(lat2, lon2, expected):
    assert bearing_deg(0, 0, lat2, lon2) == pytest.approx(expected, abs=1e-6)


def test_destination_round_trips_with_distance_and_bearing():
    lat, lon = destination(40.41, -86.93, 45, 1000)
    assert haversine_m(40.41, -86.93, lat, lon) == pytest.approx(1000, abs=0.01)
    assert bearing_deg(40.41, -86.93, lat, lon) == pytest.approx(45, abs=0.01)


@pytest.mark.parametrize(
    ("angle", "expected"), [(350, -10), (-350, 10), (180, 180), (-180, 180), (90, 90), (540, 180)]
)
def test_wrap_180_gives_shortest_turn(angle, expected):
    assert wrap_180(angle) == pytest.approx(expected)
