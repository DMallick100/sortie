"""Manned air traffic: OpenSky state vectors parsed into frozen Aircraft, plus dead reckoning.

OpenSky `/states/all` returns `{"time": <unix s>, "states": [[...17 fields...], ...]}`; each row is
one aircraft and almost any field can be null (docs/day-07.md has the field list). Rows we can't
use are skipped rather than failing the whole snapshot.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any, Literal

from sortie.geo import destination

TrafficSource = Literal["live", "recorded"]

# Indexes into one OpenSky state vector row.
ICAO24, CALLSIGN, TIME_POSITION, LONGITUDE, LATITUDE = 0, 1, 3, 5, 6
BARO_ALTITUDE, ON_GROUND, VELOCITY, TRUE_TRACK, VERTICAL_RATE = 7, 8, 9, 10, 11
GEO_ALTITUDE = 13
MIN_ROW_LENGTH = GEO_ALTITUDE + 1

MAX_LAT_DEG = 90.0
MAX_LON_DEG = 180.0
RECORDED_FILE = "recorded_traffic_klaf.json"
OUTSIDE_RECORDED = "Live traffic unavailable right now; recorded data only covers Lafayette, IN."
PARTLY_RECORDED = "Recorded data only covers Lafayette, IN."


@dataclass(frozen=True)
class Aircraft:
    """One aircraft's last reported state. Altitudes are meters above mean sea level."""

    icao24: str
    callsign: str | None
    lat_deg: float
    lon_deg: float
    alt_m: float | None  # barometric altitude, or geometric (GPS) if baro is missing
    ground_speed_mps: float | None
    track_deg: float | None  # clockwise from true north
    vertical_rate_mps: float | None
    on_ground: bool
    position_time_sec: float  # unix time of the last position report


@dataclass(frozen=True)
class BoundingBox:
    """A lat/lon rectangle, in degrees. Doesn't cross the 180th meridian."""

    lamin: float
    lomin: float
    lamax: float
    lomax: float

    def __post_init__(self) -> None:
        if not -MAX_LAT_DEG <= self.lamin < self.lamax <= MAX_LAT_DEG:
            raise ValueError("Latitudes must satisfy -90 <= lamin < lamax <= 90")
        if not -MAX_LON_DEG <= self.lomin < self.lomax <= MAX_LON_DEG:
            raise ValueError("Longitudes must satisfy -180 <= lomin < lomax <= 180")

    @property
    def area_sq_deg(self) -> float:
        return (self.lamax - self.lamin) * (self.lomax - self.lomin)

    def contains(self, lat: float, lon: float) -> bool:
        return self.lamin <= lat <= self.lamax and self.lomin <= lon <= self.lomax

    def contains_box(self, other: BoundingBox) -> bool:
        return (
            self.lamin <= other.lamin
            and self.lomin <= other.lomin
            and other.lamax <= self.lamax
            and other.lomax <= self.lomax
        )

    def intersects(self, other: BoundingBox) -> bool:
        return (
            self.lamin < other.lamax
            and other.lamin < self.lamax
            and self.lomin < other.lomax
            and other.lomin < self.lomax
        )

    def as_params(self) -> dict[str, float]:
        return {"lamin": self.lamin, "lomin": self.lomin, "lamax": self.lamax, "lomax": self.lomax}


@dataclass(frozen=True)
class TrafficSnapshot:
    """Aircraft around the mission at one moment, and where the data came from.

    `source` is "live" only for a fresh OpenSky answer. "recorded" means the saved snapshot in
    sortie/data, re-timed so it reads as if captured at `time_sec` (`recorded_at_sec` keeps the
    real capture time). `notice` says why we fell back, for the UI.
    """

    source: TrafficSource
    time_sec: float
    aircraft: tuple[Aircraft, ...]
    recorded_at_sec: float | None = None
    notice: str | None = None


def parse_states(data: Any) -> tuple[float, tuple[Aircraft, ...]]:
    """(snapshot time, aircraft) from an OpenSky response. Raises ValueError for a bad envelope.

    `states` is null when nothing is in the box, which is an empty list, not an error.
    """
    if not isinstance(data, dict) or not _is_number(data.get("time")):
        raise ValueError("OpenSky response has no numeric 'time'")
    rows = data.get("states") or []
    if not isinstance(rows, list):
        raise ValueError("OpenSky response 'states' is not a list")
    parsed = (parse_state(row) for row in rows)
    return float(data["time"]), tuple(a for a in parsed if a is not None)


def parse_state(row: Any) -> Aircraft | None:
    """One state vector, or None if it has no usable identity, position, or position time."""
    if not isinstance(row, list) or len(row) < MIN_ROW_LENGTH:
        return None
    icao24, lat, lon, when = row[ICAO24], row[LATITUDE], row[LONGITUDE], row[TIME_POSITION]
    if not isinstance(icao24, str) or not all(_is_number(v) for v in (lat, lon, when)):
        return None
    if abs(lat) > MAX_LAT_DEG or abs(lon) > MAX_LON_DEG:
        return None
    callsign = row[CALLSIGN].strip() if isinstance(row[CALLSIGN], str) else ""
    return Aircraft(
        icao24=icao24,
        callsign=callsign or None,
        lat_deg=float(lat),
        lon_deg=float(lon),
        alt_m=_first_number(row[BARO_ALTITUDE], row[GEO_ALTITUDE]),
        ground_speed_mps=_number_or_none(row[VELOCITY]),
        track_deg=_number_or_none(row[TRUE_TRACK]),
        vertical_rate_mps=_number_or_none(row[VERTICAL_RATE]),
        on_ground=row[ON_GROUND] is True,
        position_time_sec=float(when),
    )


def predict(aircraft: Aircraft, at_sec: float) -> tuple[float, float, float | None]:
    """Where `aircraft` will be at unix time `at_sec`: constant-velocity dead reckoning.

    It keeps flying its last reported track at its last ground speed, along a great circle,
    climbing or descending at its last vertical rate. Missing speed, track, or vertical rate
    count as zero. Real aircraft turn, level off, and land, so the error grows with
    (at_sec - position_time_sec); see docs/day-07.md.
    """
    elapsed = at_sec - aircraft.position_time_sec
    speed = aircraft.ground_speed_mps or 0.0
    lat, lon = aircraft.lat_deg, aircraft.lon_deg
    if speed > 0 and aircraft.track_deg is not None:
        lat, lon = destination(lat, lon, aircraft.track_deg, speed * elapsed)
    if aircraft.alt_m is None:
        return lat, lon, None
    return lat, lon, aircraft.alt_m + (aircraft.vertical_rate_mps or 0.0) * elapsed


def load_recorded(now_sec: float, bbox: BoundingBox, notice: str) -> TrafficSnapshot:
    """The saved snapshot, shifted to `now_sec` and cut to `bbox`. Always labeled recorded.

    It only covers Lafayette, IN (the document's own `bbox`). A box that misses that area gets
    no aircraft and a notice saying so, never Indiana's planes drawn somewhere else.
    """
    document = json.loads(resources.files("sortie").joinpath("data", RECORDED_FILE).read_text())
    coverage = BoundingBox(**document["bbox"])
    recorded_at, aircraft = parse_states(document["response"])
    shift = now_sec - recorded_at
    covered = coverage.intersects(bbox)
    return TrafficSnapshot(
        source="recorded",
        time_sec=now_sec,
        aircraft=tuple(
            replace(a, position_time_sec=a.position_time_sec + shift)
            for a in aircraft
            if covered and bbox.contains(a.lat_deg, a.lon_deg)
        ),
        recorded_at_sec=recorded_at,
        notice=_recorded_notice(notice, coverage, bbox),
    )


def _recorded_notice(reason: str, coverage: BoundingBox, bbox: BoundingBox) -> str:
    if not coverage.intersects(bbox):
        return OUTSIDE_RECORDED
    return reason if coverage.contains_box(bbox) else f"{reason} {PARTLY_RECORDED}"


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _number_or_none(value: Any) -> float | None:
    return float(value) if _is_number(value) else None


def _first_number(*values: Any) -> float | None:
    """The first real number (0 counts), or None."""
    return next((float(v) for v in values if _is_number(v)), None)
