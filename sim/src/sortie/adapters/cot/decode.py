"""CoT XML -> Sortie. This is a network boundary: every byte is untrusted until it passes here.

Parsing uses defusedxml with DTDs forbidden, so entity tricks (billion laughs, external entities
that read local files or call out to the network) are refused before any expansion happens.
Every problem becomes a CotError with a message a person can act on.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from sortie.adapters.cot.event import (
    COT_VERSION,
    UNKNOWN_VALUE,
    CotError,
    CotEvent,
    CotPoint,
    check_text,
)
from sortie.adapters.cot.mapping import (
    TYPE_INVESTIGATE_TASK,
    AltitudeReference,
    kind_for_type,
)
from sortie.domain import Task, Track, TrackKind, Waypoint

MAX_EVENT_BYTES = 64 * 1024  # a UDP datagram can't be bigger; real events are under 2 KB
MAX_REMARKS_LENGTH = 1000
MAX_TYPE_LENGTH = 64
MAX_DESTINATIONS = 16
# "a-f-A-M-F-Q", "b-m-p-s-p-i", "m-g", "h-g-i-g-o": letters/digits separated by single hyphens.
CODE_PATTERN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
MIN_HAE_M, MAX_HAE_M = -1000.0, 100_000.0
MAX_SPEED_MPS = 1000.0
FULL_CIRCLE_DEG = 360.0
PERCENT = 100.0
INVESTIGATE = "investigate"


def parse_event(data: str | bytes) -> CotEvent:
    """Validate one CoT event. Raises CotError if it is malformed, hostile, or incomplete."""
    root = _parse_xml(data)
    if root.tag != "event":
        raise CotError(f"Expected a CoT <event>, got <{root.tag}>")
    if root.get("version") != COT_VERSION:
        raise CotError(f'Only CoT version="{COT_VERSION}" events are supported')
    points = root.findall("point")
    if len(points) != 1:
        raise CotError("A CoT event needs exactly one <point>")
    detail = root.find("detail")
    return CotEvent(
        uid=check_text(_required(root, "uid"), "uid"),
        cot_type=_code(root, "type", MAX_TYPE_LENGTH),
        how=_code(root, "how", MAX_TYPE_LENGTH),
        time=_time(root, "time"),
        start=_time(root, "start"),
        stale=_time(root, "stale"),
        point=_point(points[0]),
        **_detail(detail) if detail is not None else {},
    )


def cot_to_track(data: str | bytes, altitude: AltitudeReference | None = None) -> Track:
    return event_to_track(parse_event(data), altitude or AltitudeReference())


def event_to_track(event: CotEvent, altitude: AltitudeReference) -> Track:
    """A position report as a Track. track_id is the CoT uid; t_sec is the event time (unix s);
    alt_m is on Sortie's mission frame (height above the launch area, see AltitudeReference)."""
    kind = kind_for_type(event.cot_type)
    hae = event.point.hae_m
    if hae is None and kind is not TrackKind.DETECTION:
        raise CotError(f"{event.uid}: an air track needs a known altitude (hae)")
    return Track(
        track_id=event.uid,
        kind=kind,
        lat_deg=event.point.lat_deg,
        lon_deg=event.point.lon_deg,
        alt_m=0.0 if hae is None else altitude.from_hae(hae),  # unknown ground = on the ground
        t_sec=event.time.timestamp(),
        heading_deg=event.course_deg or 0.0,
        speed_mps=event.speed_mps or 0.0,
        battery_frac=None if event.battery_pct is None else event.battery_pct / PERCENT,
    )


def event_to_task(
    event: CotEvent, altitude: AltitudeReference, task_type: str = TYPE_INVESTIGATE_TASK
) -> Task:
    """A point of interest sent to one Sortie drone becomes an `investigate` task.

    The target's alt_m is the point's own altitude (0 when CoT says unknown). Re-planning flies
    over it at the drone's route altitude instead: the point is where the thing is, not where to
    fly. task_id is the CoT uid.
    """
    if event.cot_type != task_type:
        raise CotError(f"{event.uid}: type {event.cot_type} is not a task (expected {task_type})")
    if len(event.dest_callsigns) != 1:
        raise CotError(
            "Address the task to exactly one Sortie asset: "
            '<detail><marti><dest callsign="uas-1"/></marti></detail>'
        )
    hae = event.point.hae_m
    target = Waypoint(
        lat_deg=event.point.lat_deg,
        lon_deg=event.point.lon_deg,
        alt_m=0.0 if hae is None else altitude.from_hae(hae),
        t_sec=0.0,
    )
    params = {"remarks": event.remarks} if event.remarks else {}
    return Task(
        task_id=event.uid,
        asset_id=event.dest_callsigns[0],
        kind=INVESTIGATE,
        target=target,
        params=params,
    )


def _parse_xml(data: str | bytes) -> Element:
    size = len(data.encode("utf-8")) if isinstance(data, str) else len(data)
    if size == 0:
        raise CotError("The CoT event is empty")
    if size > MAX_EVENT_BYTES:
        raise CotError(f"The CoT event is larger than {MAX_EVENT_BYTES // 1024} KB")
    try:
        return fromstring(data, forbid_dtd=True)
    except DefusedXmlException as error:
        raise CotError("CoT events may not contain a DTD or entity declarations") from error
    except ParseError as error:
        raise CotError(f"The CoT event is not well-formed XML ({error})") from error


def _required(element: Element, name: str) -> str:
    value = element.get(name)
    if value is None:
        raise CotError(f"<{element.tag}> is missing its {name} attribute")
    return value


def _code(element: Element, name: str, max_length: int) -> str:
    value = _required(element, name)
    if len(value) > max_length or not CODE_PATTERN.fullmatch(value):
        raise CotError(f"{name}={value[:max_length]!r} is not a valid CoT code")
    return value


def _time(element: Element, name: str) -> datetime:
    raw = _required(element, name)
    try:
        when = datetime.fromisoformat(raw)
    except ValueError as error:
        raise CotError(f"{name}={raw[:40]!r} is not an ISO 8601 time") from error
    if when.tzinfo is None:
        raise CotError(f"{name} must be UTC, ending in Z")
    return when


def _number(element: Element, name: str, low: float, high: float) -> float | None:
    """The attribute as a finite number in [low, high], or None if it is absent."""
    raw = element.get(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise CotError(f"<{element.tag}> {name}={raw[:40]!r} is not a number") from error
    if not math.isfinite(value) or not low <= value <= high:
        raise CotError(f"<{element.tag}> {name}={raw[:40]} is out of range ({low:g} to {high:g})")
    return value


def _required_number(element: Element, name: str, low: float, high: float) -> float:
    value = _number(element, name, low, high)
    if value is None:
        raise CotError(f"<{element.tag}> is missing its {name} attribute")
    return value


def _unknown_or(value: float) -> float | None:
    return None if value >= UNKNOWN_VALUE else value


def _point(point: Element) -> CotPoint:
    hae = _required_number(point, "hae", MIN_HAE_M, UNKNOWN_VALUE)
    if MAX_HAE_M < hae < UNKNOWN_VALUE:
        raise CotError(f"<point> hae={hae:g} is out of range ({MIN_HAE_M:g} to {MAX_HAE_M:g})")
    return CotPoint(
        lat_deg=_required_number(point, "lat", -90.0, 90.0),
        lon_deg=_required_number(point, "lon", -180.0, 180.0),
        hae_m=_unknown_or(hae),
        ce_m=_unknown_or(_required_number(point, "ce", 0.0, UNKNOWN_VALUE)),
        le_m=_unknown_or(_required_number(point, "le", 0.0, UNKNOWN_VALUE)),
    )


def _detail(detail: Element) -> dict[str, object]:
    """The optional detail fields Sortie understands; anything else is ignored, as in TAK."""
    contact, track = detail.find("contact"), detail.find("track")
    status, remarks = detail.find("status"), detail.find("remarks")
    return {
        "callsign": _optional_text(contact, "callsign"),
        "course_deg": _optional_number(track, "course", 0.0, FULL_CIRCLE_DEG),
        "speed_mps": _optional_number(track, "speed", 0.0, MAX_SPEED_MPS),
        "battery_pct": _optional_number(status, "battery", 0.0, PERCENT),
        "remarks": _remarks(remarks),
        "dest_callsigns": _destinations(detail),
    }


def _optional_text(element: Element | None, name: str) -> str | None:
    value = None if element is None else element.get(name)
    return None if value is None else check_text(value, name)


def _optional_number(element: Element | None, name: str, low: float, high: float) -> float | None:
    return None if element is None else _number(element, name, low, high)


def _remarks(element: Element | None) -> str | None:
    text = None if element is None else (element.text or "").strip()
    return check_text(text, "remarks", MAX_REMARKS_LENGTH) if text else None


def _destinations(detail: Element) -> tuple[str, ...]:
    """Callsigns this event is addressed to. TAK may also address by uid; those are skipped."""
    dests = detail.findall("marti/dest")
    if len(dests) > MAX_DESTINATIONS:
        raise CotError(f"A CoT event may name at most {MAX_DESTINATIONS} destinations")
    callsigns = (d.get("callsign") for d in dests)
    return tuple(check_text(c, "dest callsign") for c in callsigns if c is not None)
