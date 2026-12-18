"""OpenSky state-vector parsing, the bounding box, dead reckoning, and the recorded snapshot."""

import pytest
from scenarios import aircraft

from sortie.geo import haversine_m
from sortie.traffic import (
    OUTSIDE_RECORDED,
    PARTLY_RECORDED,
    BoundingBox,
    load_recorded,
    parse_state,
    parse_states,
    predict,
)

NOW = 1_800_000_000.0


def row(**overrides):
    """A complete OpenSky state vector (17 fields), with named fields overridden."""
    fields = {
        "icao24": "a1b2c3",
        "callsign": "SWA1483 ",
        "country": "United States",
        "time_position": NOW,
        "last_contact": NOW,
        "lon": -86.9,
        "lat": 40.4,
        "baro": 3000.0,
        "on_ground": False,
        "velocity": 200.0,
        "track": 90.0,
        "vrate": -2.5,
        "sensors": None,
        "geo": 3100.0,
        "squawk": "1200",
        "spi": False,
        "source": 0,
    }
    return list({**fields, **overrides}.values())


def test_parses_a_full_state_vector():
    plane = parse_state(row())
    assert plane is not None
    assert (plane.icao24, plane.callsign) == ("a1b2c3", "SWA1483")
    assert (plane.lat_deg, plane.lon_deg, plane.alt_m) == (40.4, -86.9, 3000.0)
    assert (plane.ground_speed_mps, plane.track_deg, plane.vertical_rate_mps) == (200, 90, -2.5)
    assert plane.on_ground is False and plane.position_time_sec == NOW


def test_nulls_become_none_and_geo_altitude_fills_in_for_baro():
    plane = parse_state(
        row(callsign=None, baro=None, velocity=None, track=None, vrate=None, on_ground=None)
    )
    assert plane is not None
    assert plane.callsign is None and plane.alt_m == 3100.0
    assert (plane.ground_speed_mps, plane.track_deg, plane.vertical_rate_mps) == (None,) * 3
    assert plane.on_ground is False


def test_zero_baro_altitude_is_kept_not_replaced_by_geo():
    assert parse_state(row(baro=0.0)).alt_m == 0.0


def test_no_altitude_at_all_is_none_and_blank_callsign_is_none():
    plane = parse_state(row(baro=None, geo=None, callsign="        "))
    assert plane.alt_m is None and plane.callsign is None


@pytest.mark.parametrize(
    "bad",
    [
        row(lat=None),
        row(lon=None),
        row(time_position=None),
        row(icao24=None),
        row(lat=95.0),
        row(lon="east"),
        row(lat=True),
        row()[:10],
        "not a row",
    ],
)
def test_rows_without_a_usable_position_are_skipped(bad):
    assert parse_state(bad) is None


def test_parse_states_keeps_good_rows_and_handles_an_empty_box():
    time_sec, planes = parse_states({"time": NOW, "states": [row(), row(lat=None), row()]})
    assert time_sec == NOW and len(planes) == 2
    assert parse_states({"time": NOW, "states": None}) == (NOW, ())


@pytest.mark.parametrize("bad", [None, [], {"states": []}, {"time": "x"}, {"time": 1, "states": 3}])
def test_parse_states_rejects_a_bad_envelope(bad):
    with pytest.raises(ValueError):
        parse_states(bad)


def test_constant_velocity_prediction_moves_along_track_and_vertical_rate():
    plane = aircraft(40.0, -87.0, 1000.0, 90.0, 100.0, vertical_rate=-5.0)
    lat, lon, alt = predict(plane, plane.position_time_sec + 60)
    assert haversine_m(40.0, -87.0, lat, lon) == pytest.approx(6000, rel=1e-6)
    assert lon > -87.0 and lat == pytest.approx(40.0, abs=1e-3)
    assert alt == pytest.approx(700.0)


def test_missing_velocity_or_track_means_it_stays_put():
    for plane in (aircraft(40, -87, 500, None, 100), aircraft(40, -87, 500, 90, None)):
        assert predict(plane, plane.position_time_sec + 600) == (40, -87, 500)


def test_prediction_without_altitude_returns_none_altitude():
    assert predict(aircraft(40, -87, None, 90, 0), NOW)[2] is None


def test_bounding_box_validation_and_area():
    box = BoundingBox(40.0, -87.0, 41.0, -86.5)
    assert box.area_sq_deg == 0.5 and box.contains(40.5, -86.7) and not box.contains(39, -86.7)
    for bad in ((41, -87, 40, -86), (40, -86, 41, -87), (-91, 0, 0, 1), (0, 0, 1, 181)):
        with pytest.raises(ValueError):
            BoundingBox(*bad)


def test_recorded_snapshot_is_labeled_retimed_and_cut_to_the_box():
    everywhere = BoundingBox(-90, -180, 90, 180)
    snap = load_recorded(NOW, everywhere, "why")
    assert snap.source == "recorded" and snap.notice == f"why {PARTLY_RECORDED}"
    assert snap.time_sec == NOW and snap.recorded_at_sec < NOW
    assert len(snap.aircraft) == 34
    # Re-timed: every report keeps its real age relative to the snapshot (a few are minutes old).
    ages = [NOW - a.position_time_sec for a in snap.aircraft]
    assert min(ages) == 0 and max(ages) < 300
    near_klaf = load_recorded(NOW, BoundingBox(40.3, -87.1, 40.5, -86.8), "why")
    assert 0 < len(near_klaf.aircraft) < 34 and near_klaf.notice == "why"


def test_recorded_snapshot_outside_lafayette_is_empty_with_a_clear_notice():
    san_jose = BoundingBox(37.0, -122.5, 38.0, -121.5)
    snap = load_recorded(NOW, san_jose, "why")
    assert snap.source == "recorded" and snap.aircraft == ()
    assert snap.notice == OUTSIDE_RECORDED
    assert "only covers Lafayette, IN" in OUTSIDE_RECORDED


def test_box_containment_and_overlap():
    outer = BoundingBox(30, -100, 50, -80)
    assert outer.contains_box(BoundingBox(40, -90, 41, -89)) and outer.contains_box(outer)
    assert not outer.contains_box(BoundingBox(40, -90, 51, -89))
    assert outer.intersects(BoundingBox(49, -81, 60, -70))
    assert not outer.intersects(BoundingBox(50, -80, 60, -70))  # touching edges only
    assert not outer.intersects(BoundingBox(10, 0, 20, 10))
