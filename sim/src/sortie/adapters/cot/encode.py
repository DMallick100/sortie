"""Sortie -> CoT XML. Pure functions; every value goes into the XML through ElementTree, which
escapes it, so a hostile asset id can never inject elements or attributes."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sortie.adapters.cot.event import COT_VERSION, UNKNOWN_VALUE, CotError, check_text
from sortie.adapters.cot.mapping import (
    HOW_GPS,
    HOW_HUMAN_ENTERED,
    KIND_TO_TYPE,
    TYPE_INVESTIGATE_TASK,
    AltitudeReference,
)
from sortie.domain import Track

UID_PREFIX = "sortie-"  # our uids, so receivers (and we) can tell Sortie's events apart
# Position reports go out about once a second; a marker greys out ~15 s after updates stop.
TRACK_STALE_AFTER_SEC = 15.0
TASK_STALE_AFTER_SEC = 600.0  # a task is worth acting on for 10 minutes
TASK_CALLSIGN = "Investigate"
MAX_REMARKS_LENGTH = 1000
PERCENT = 100


@dataclass(frozen=True)
class CotOptions:
    """How Sortie's own tracks are described on the wire."""

    how: str = HOW_GPS
    stale_after_sec: float = TRACK_STALE_AFTER_SEC
    altitude: AltitudeReference = field(default_factory=AltitudeReference)
    remarks: str | None = None
    uid_prefix: str = UID_PREFIX


def track_uid(track_id: str, options: CotOptions | None = None) -> str:
    return f"{(options or CotOptions()).uid_prefix}{track_id}"


def track_to_cot(track: Track, now: datetime, options: CotOptions | None = None) -> str:
    """One CoT event for one track, as an XML string. Raises CotError for unusable values."""
    opts = options or CotOptions()
    _check_position(track)
    callsign = check_text(track.track_id, "Track id")
    event = _event(
        uid=track_uid(callsign, opts),
        cot_type=KIND_TO_TYPE[track.kind],
        how=opts.how,
        now=now,
        stale_after_sec=opts.stale_after_sec,
    )
    _point(event, track.lat_deg, track.lon_deg, opts.altitude.to_hae(track.alt_m))
    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "contact", callsign=callsign)
    ET.SubElement(
        detail,
        "track",
        course=_fixed(track.heading_deg % 360, 1),
        speed=_fixed(max(track.speed_mps, 0.0), 2),
    )
    if track.battery_frac is not None:
        ET.SubElement(detail, "status", battery=str(round(track.battery_frac * PERCENT)))
    if opts.remarks:
        ET.SubElement(detail, "remarks").text = check_text(
            opts.remarks, "Remarks", MAX_REMARKS_LENGTH
        )
    return _to_string(event)


def investigate_task_to_cot(
    task_id: str,
    asset_id: str,
    lat_deg: float,
    lon_deg: float,
    now: datetime,
    remarks: str | None = None,
) -> str:
    """A point of interest addressed to one drone: what an operator's TAK client would send.

    `<marti><dest callsign=.../></marti>` is how TAK addresses an event to one contact.
    """
    event = _event(
        uid=check_text(task_id, "Task id"),
        cot_type=TYPE_INVESTIGATE_TASK,
        how=HOW_HUMAN_ENTERED,
        now=now,
        stale_after_sec=TASK_STALE_AFTER_SEC,
    )
    _point(event, lat_deg, lon_deg, None)
    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "contact", callsign=TASK_CALLSIGN)
    if remarks:
        ET.SubElement(detail, "remarks").text = check_text(remarks, "Remarks", MAX_REMARKS_LENGTH)
    marti = ET.SubElement(detail, "marti")
    ET.SubElement(marti, "dest", callsign=check_text(asset_id, "Asset id"))
    return _to_string(event)


def format_time(when: datetime) -> str:
    """ISO 8601 UTC with milliseconds and a Z, e.g. 2026-12-17T15:04:05.123Z."""
    utc = when.astimezone(UTC)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def _event(uid: str, cot_type: str, how: str, now: datetime, stale_after_sec: float) -> ET.Element:
    if now.tzinfo is None:
        raise CotError("CoT times must be timezone-aware (UTC)")
    if not stale_after_sec > 0:
        raise CotError("stale_after_sec must be positive")
    stamp = format_time(now)
    return ET.Element(
        "event",
        version=COT_VERSION,
        uid=uid,
        type=cot_type,
        how=how,
        time=stamp,
        start=stamp,
        stale=format_time(now + timedelta(seconds=stale_after_sec)),
    )


def _point(event: ET.Element, lat_deg: float, lon_deg: float, hae_m: float | None) -> None:
    unknown = _fixed(UNKNOWN_VALUE, 1)
    ET.SubElement(
        event,
        "point",
        lat=_fixed(lat_deg, 7),  # 7 decimals is about 1 cm
        lon=_fixed(lon_deg, 7),
        hae=unknown if hae_m is None else _fixed(hae_m, 1),
        # Sortie doesn't know its position error, so it says so rather than claim 0 m.
        ce=unknown,
        le=unknown,
    )


def _check_position(track: Track) -> None:
    values = (track.lat_deg, track.lon_deg, track.alt_m, track.heading_deg, track.speed_mps)
    if track.battery_frac is not None:
        values = (*values, track.battery_frac)
    if not all(math.isfinite(v) for v in values):
        raise CotError(f"{track.track_id}: position, heading, and speed must be finite numbers")
    if not (-90 <= track.lat_deg <= 90 and -180 <= track.lon_deg <= 180):
        raise CotError(f"{track.track_id}: latitude or longitude out of range")


def _fixed(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _to_string(event: ET.Element) -> str:
    return ET.tostring(event, encoding="unicode", xml_declaration=True)
