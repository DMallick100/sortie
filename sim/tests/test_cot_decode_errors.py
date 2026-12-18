"""Hostile and malformed CoT is refused with a clear CotError, never half-parsed."""

import pytest
from cot_fixtures import NOW, event_xml, task_xml

from sortie.adapters.cot import (
    AltitudeReference,
    CotError,
    cot_to_track,
    event_to_task,
    parse_event,
)
from sortie.adapters.cot.decode import MAX_EVENT_BYTES

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE lolz [
 <!ENTITY lol "lol">
 <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
 <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
 <!ENTITY lol9 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">
]>
<event version="2.0" uid="&lol9;" type="a-u-G" how="m-g" time="2026-12-17T15:00:00Z"
 start="2026-12-17T15:00:00Z" stale="2026-12-17T15:01:00Z">
<point lat="0" lon="0" hae="0" ce="0" le="0"/></event>"""

EXTERNAL_ENTITY = """<?xml version="1.0"?>
<!DOCTYPE event [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<event version="2.0" uid="&xxe;" type="a-u-G" how="m-g" time="2026-12-17T15:00:00Z"
 start="2026-12-17T15:00:00Z" stale="2026-12-17T15:01:00Z">
<point lat="0" lon="0" hae="0" ce="0" le="0"/></event>"""


def test_billion_laughs_is_refused_before_expansion():
    with pytest.raises(CotError, match="DTD or entity"):
        parse_event(BILLION_LAUGHS)


def test_external_entity_is_refused():
    with pytest.raises(CotError, match="DTD or entity"):
        parse_event(EXTERNAL_ENTITY)


def test_oversized_event_is_refused_without_parsing():
    padding = "x" * MAX_EVENT_BYTES
    with pytest.raises(CotError, match="larger than 64 KB"):
        parse_event(event_xml(detail=f"<remarks>{padding}</remarks>"))


@pytest.mark.parametrize(
    ("xml", "message"),
    [
        ("", "empty"),
        (b"", "empty"),
        ("not xml at all", "not well-formed"),
        ("<event", "not well-formed"),
        ("<chat/>", "Expected a CoT <event>"),
        (event_xml().replace('version="2.0"', 'version="1.0"'), 'version="2.0"'),
        (event_xml().replace('<point lat="40.42"', '<pt lat="40.42"'), "exactly one <point>"),
        (
            event_xml(detail='<point lat="1" lon="1" hae="1" ce="1" le="1"/>')
            .replace("<detail>", "")
            .replace("</detail>", ""),
            "exactly one <point>",
        ),
        (event_xml().replace('uid="ANDROID-1" ', ""), "missing its uid"),
        (event_xml(uid="  "), "uid must not be empty"),
        (event_xml(uid="x" * 200), "longer than"),
        (event_xml(uid="a&#1;b"), "not well-formed"),
        (event_xml(cot_type="a f"), "not a valid CoT code"),
        (event_xml(cot_type="a--f"), "not a valid CoT code"),
        (event_xml().replace('how="m-g"', 'how=""'), "not a valid CoT code"),
        (event_xml().replace('time="2026', 'time="yesterday'), "not an ISO 8601 time"),
        (event_xml().replace('00.000Z" start', '00.000" start'), "must be UTC"),
        (event_xml(lat="91"), "out of range"),
        (event_xml(lon="-180.5"), "out of range"),
        (event_xml(lat="NaN"), "out of range"),
        (event_xml(lat="north"), "not a number"),
        (event_xml(hae="200000"), "out of range"),
        (event_xml(hae="-5000"), "out of range"),
        (event_xml().replace(' ce="10.0"', ""), "missing its ce"),
        (event_xml(detail='<track course="400" speed="1"/>'), "course=400"),
        (event_xml(detail='<track course="1" speed="-1"/>'), "speed=-1"),
        (event_xml(detail='<status battery="150"/>'), "battery=150"),
        (event_xml(detail='<contact callsign=""/>'), "callsign must not be empty"),
        (event_xml(detail="<remarks>a\x01b</remarks>"), "not well-formed"),
        (event_xml(detail="<marti>" + '<dest callsign="u"/>' * 17 + "</marti>"), "at most 16"),
    ],
)
def test_malformed_events_are_refused(xml, message):
    with pytest.raises(CotError, match=message):
        parse_event(xml)


def test_unknown_detail_is_ignored_like_tak_does():
    event = parse_event(event_xml(detail='<__group name="Cyan"/><takv platform="ATAK"/>'))
    assert event.callsign is None and event.dest_callsigns == ()


def test_event_without_detail_parses():
    xml = (
        event_xml()
        .replace("<detail>", "")
        .replace("</detail>", "")
        .replace('<contact callsign="N123"/><track course="90.0" speed="50.0"/>', "")
    )
    event = parse_event(xml)
    assert (event.callsign, event.course_deg, event.remarks) == (None, None, None)


def test_dest_by_uid_only_is_skipped_not_refused():
    event = parse_event(event_xml(detail='<marti><dest uid="ANDROID-2"/></marti>'))
    assert event.dest_callsigns == ()


def test_bytes_input_with_encoding_declaration_parses():
    assert parse_event(event_xml().encode("utf-8")).uid == "ANDROID-1"


def test_air_track_without_altitude_is_refused():
    with pytest.raises(CotError, match="known altitude"):
        cot_to_track(event_xml(hae="9999999.0"))


def test_ground_detection_without_altitude_sits_on_the_ground():
    track = cot_to_track(event_xml(cot_type="a-u-G", hae="9999999.0"))
    assert track.alt_m == 0.0 and track.heading_deg == 90.0


def test_task_needs_exactly_one_destination():
    no_dest = parse_event(event_xml(cot_type="b-m-p-s-p-i", detail=""))
    two = parse_event(
        event_xml(
            cot_type="b-m-p-s-p-i", detail='<marti><dest callsign="a"/><dest callsign="b"/></marti>'
        )
    )
    for event in (no_dest, two):
        with pytest.raises(CotError, match="exactly one Sortie asset"):
            event_to_task(event, AltitudeReference())


def test_non_task_type_is_not_a_task():
    with pytest.raises(CotError, match="not a task"):
        event_to_task(parse_event(event_xml()), AltitudeReference())


def test_drop_track_convention_counts_as_stale():
    event = parse_event(event_xml(stale_after=-1.0))
    assert event.is_stale(NOW.replace(year=2000))


def test_task_fixture_parses():
    assert parse_event(task_xml()).dest_callsigns == ("uas-1",)
