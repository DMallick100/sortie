"""Track/task -> CoT XML -> back: exact attributes, round trips, type mapping, altitude."""

import xml.etree.ElementTree as ET
from datetime import timedelta

import pytest
from cot_fixtures import NOW, event_xml

from sortie.adapters.cot import (
    AltitudeReference,
    CotError,
    CotOptions,
    cot_to_track,
    event_to_task,
    investigate_task_to_cot,
    parse_event,
    track_to_cot,
)
from sortie.adapters.cot.encode import format_time
from sortie.adapters.cot.mapping import GEOID_UNDULATION_KLAF_M, HOW_SIMULATED, kind_for_type
from sortie.domain import Track, TrackKind

DRONE = Track("uas-1", TrackKind.FRIENDLY_UAS, 40.4123, -86.9369, 120.0, 12.5, 45.0, 15.0, 0.87)


def _root(xml: str) -> ET.Element:
    return ET.fromstring(xml)


def test_drone_event_has_the_expected_attributes():
    root = _root(track_to_cot(DRONE, NOW))
    assert root.tag == "event"
    assert root.attrib == {
        "version": "2.0",
        "uid": "sortie-uas-1",
        "type": "a-f-A-M-F-Q",
        "how": "m-g",
        "time": "2026-12-17T15:00:00.000Z",
        "start": "2026-12-17T15:00:00.000Z",
        "stale": "2026-12-17T15:00:15.000Z",
    }
    assert root.find("point").attrib == {
        "lat": "40.4123000",
        "lon": "-86.9369000",
        "hae": f"{120.0 + GEOID_UNDULATION_KLAF_M:.1f}",
        "ce": "9999999.0",
        "le": "9999999.0",
    }
    assert root.find("detail/contact").get("callsign") == "uas-1"
    assert root.find("detail/track").attrib == {"course": "45.0", "speed": "15.00"}
    assert root.find("detail/status").get("battery") == "87"
    assert root.find("detail/remarks") is None


def test_stale_is_after_time():
    event = parse_event(track_to_cot(DRONE, NOW))
    assert event.stale > event.time == event.start == NOW


def test_simulated_option_marks_how_and_remarks():
    options = CotOptions(how=HOW_SIMULATED, remarks="SIMULATED <rehearsal>")
    root = _root(track_to_cot(DRONE, NOW, options))
    assert root.get("how") == "m-s"
    assert root.find("detail/remarks").text == "SIMULATED <rehearsal>"


@pytest.mark.parametrize("kind", list(TrackKind))
def test_round_trip_keeps_every_field(kind):
    track = Track("t-9", kind, -33.5, 151.25, 300.0, 0.0, 359.5, 42.25, 0.5)
    back = cot_to_track(track_to_cot(track, NOW))
    assert back.track_id == "sortie-t-9"  # the CoT uid is the identity on the way back in
    assert back.kind is kind
    assert back.lat_deg == pytest.approx(track.lat_deg)
    assert back.lon_deg == pytest.approx(track.lon_deg)
    assert back.alt_m == pytest.approx(track.alt_m)
    assert back.heading_deg == pytest.approx(track.heading_deg)
    assert back.speed_mps == pytest.approx(track.speed_mps)
    assert back.battery_frac == pytest.approx(track.battery_frac)
    assert back.t_sec == NOW.timestamp()


def test_hostile_track_id_is_escaped_not_injected():
    track = Track('x"/><point lat="0', TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0)
    root = _root(track_to_cot(track, NOW))
    assert len(root.findall("point")) == 1
    assert root.find("detail/contact").get("callsign") == 'x"/><point lat="0'


@pytest.mark.parametrize(
    "track",
    [
        Track("a\x00b", TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0),
        Track("", TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0),
        Track("x" * 200, TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0),
        Track("nan", TrackKind.FRIENDLY_UAS, float("nan"), 2.0, 3.0, 0.0),
        Track("lat", TrackKind.FRIENDLY_UAS, 91.0, 2.0, 3.0, 0.0),
        Track("bat", TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0, battery_frac=float("inf")),
    ],
)
def test_unusable_tracks_are_refused(track):
    with pytest.raises(CotError):
        track_to_cot(track, NOW)


def test_naive_time_is_refused():
    with pytest.raises(CotError, match="timezone"):
        track_to_cot(DRONE, NOW.replace(tzinfo=None))


def test_bad_stale_option_is_refused():
    with pytest.raises(CotError, match="stale"):
        track_to_cot(DRONE, NOW, CotOptions(stale_after_sec=0))


def test_format_time_uses_milliseconds_and_z():
    assert format_time(NOW + timedelta(microseconds=123456)) == "2026-12-17T15:00:00.123Z"


def test_task_round_trip():
    xml = investigate_task_to_cot("task-7", "uas-1", 40.43, -86.92, NOW, remarks="Smoke")
    root = _root(xml)
    assert root.get("type") == "b-m-p-s-p-i" and root.get("how") == "h-e"
    assert root.find("point").get("hae") == "9999999.0"
    assert root.find("detail/marti/dest").get("callsign") == "uas-1"
    task = event_to_task(parse_event(xml), AltitudeReference())
    assert (task.task_id, task.asset_id, task.kind) == ("task-7", "uas-1", "investigate")
    assert (task.target.lat_deg, task.target.lon_deg, task.target.alt_m) == (40.43, -86.92, 0.0)
    assert task.params == {"remarks": "Smoke"}


def test_task_with_known_altitude_converts_it():
    xml = event_xml(
        cot_type="b-m-p-s-p-i", hae="167.0", detail='<marti><dest callsign="u"/></marti>'
    )
    task = event_to_task(parse_event(xml), AltitudeReference(ground_elevation_m=185.0))
    assert task.target.alt_m == pytest.approx(167.0 - 185.0 - GEOID_UNDULATION_KLAF_M)


@pytest.mark.parametrize(
    ("cot_type", "kind"),
    [
        ("a-f-A-M-F-Q", TrackKind.FRIENDLY_UAS),
        ("a-a-A-M-H-Q", TrackKind.FRIENDLY_UAS),
        ("a-f-A-C-F-q", TrackKind.FRIENDLY_UAS),
        ("a-f-A-M-F", TrackKind.AIRCRAFT),
        ("a-n-A-C-F", TrackKind.AIRCRAFT),
        ("a-h-A-M-F-Q", TrackKind.AIRCRAFT),  # a hostile drone is traffic to avoid, not ours
        ("a-u-G", TrackKind.DETECTION),
        ("a-h-G-E-V-A-T", TrackKind.DETECTION),
        ("a-s-S", TrackKind.DETECTION),
    ],
)
def test_kind_for_type(cot_type, kind):
    assert kind_for_type(cot_type) is kind


@pytest.mark.parametrize("cot_type", ["b-m-p-s-m", "a-f", "a-f-G-U-C", "a-n-G", "t-x-c"])
def test_types_sortie_does_not_track_are_refused(cot_type):
    with pytest.raises(CotError):
        kind_for_type(cot_type)


def test_altitude_reference_round_trips():
    ref = AltitudeReference(ground_elevation_m=185.0, geoid_undulation_m=-33.0)
    assert ref.to_hae(120.0) == 272.0
    assert ref.from_hae(272.0) == 120.0
