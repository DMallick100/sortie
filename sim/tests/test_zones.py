import json
from pathlib import Path

import pytest

from sortie.domain import KeepOutZone
from sortie.engine import simulate
from sortie.mission_io import mission_from_dict
from sortie.zones import find_violations, in_zone, point_in_polygon

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"
SQUARE = ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0))  # (lat, lon)
# A "C" shape: the notch (lat 0.4-0.6, lon 0.5-1) is outside.
NOTCHED = ((0, 0), (0, 1), (0.4, 1), (0.4, 0.5), (0.6, 0.5), (0.6, 1), (1, 1), (1, 0))


@pytest.mark.parametrize(
    ("lat", "lon", "polygon", "inside"),
    [
        (0.5, 0.5, SQUARE, True),
        (1.5, 0.5, SQUARE, False),
        (0.5, -0.1, SQUARE, False),
        (0.5, 2.0, SQUARE, False),
        (0.5, 0.75, NOTCHED, False),  # in the notch
        (0.2, 0.75, NOTCHED, True),  # in a prong
        (0.5, 0.25, NOTCHED, True),  # in the spine
    ],
)
def test_point_in_polygon(lat, lon, polygon, inside):
    assert point_in_polygon(lat, lon, polygon) is inside


def test_closed_ring_with_repeated_first_point_works_too():
    assert point_in_polygon(0.5, 0.5, (*SQUARE, SQUARE[0]))


def test_altitude_band_is_part_of_the_zone():
    zone = KeepOutZone("z", SQUARE, floor_m=100, ceiling_m=200)
    assert in_zone(0.5, 0.5, 150, zone)
    assert in_zone(0.5, 0.5, 100, zone)  # inclusive
    assert not in_zone(0.5, 0.5, 50, zone)  # flies under it
    assert not in_zone(0.5, 0.5, 250, zone)  # flies over it
    assert not in_zone(2.0, 0.5, 150, zone)


def test_sample_mission_uas_1_enters_the_stadium_zone():
    mission = mission_from_dict(json.loads(FIXTURE.read_text()))
    violations = find_violations(simulate(mission).frames, mission.keep_out_zones)
    assert [(v.asset_id, v.zone_id) for v in violations] == [("uas-1", "stadium-tfr")]
    entry = violations[0]
    assert point_in_polygon(entry.lat_deg, entry.lon_deg, mission.keep_out_zones[0].polygon)
    assert entry.t_sec > 0
