"""Validate GET /api/traffic query params and the POST /api/deconflict body into frozen types.

This is the system boundary: nothing from the browser is trusted until it passes here. Every
error is a ProtocolError or MissionFormatError (both ValueErrors) with a readable message.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sortie.domain import Mission
from sortie.mission_io import mission_from_dict
from sortie.opensky import snap_to_grid
from sortie.protocol import ProtocolError, check_flyable
from sortie.traffic import BoundingBox

# GET /api/traffic (the map's viewport): up to 400 square degrees, about a few US states. That
# costs 3 anonymous OpenSky credits a request (sortie/credits.py); anything bigger costs 4 and
# the map asks the user to zoom in instead.
MAX_TRAFFIC_BOX_AREA_SQ_DEG = 400.0
# POST /api/deconflict: the mission's own box. Up to 25 square degrees costs 1 credit.
MAX_MISSION_BOX_AREA_SQ_DEG = 25.0
# How far past the mission's edges to look for traffic. Slow, low aircraft (the ones that can
# conflict with drones) cover ~1 degree (~100 km) in about 25 minutes.
TRAFFIC_MARGIN_DEG = 1.0
# Traffic is a snapshot of now, so predictions only make sense for launches close to now.
MAX_LAUNCH_AHEAD_SEC = 6 * 3600
MAX_LAUNCH_BEHIND_SEC = 15 * 60
MIN_GROUND_ELEVATION_M = -500.0  # shores of the Dead Sea are about -430 m
MAX_GROUND_ELEVATION_M = 6000.0
BBOX_KEYS = ("lamin", "lomin", "lamax", "lomax")


@dataclass(frozen=True)
class DeconflictRequest:
    mission: Mission
    launch_sec: float  # unix time of mission start (T+0)
    include_traffic: bool
    ground_elevation_m: float


def parse_bbox(query: Mapping[str, str]) -> BoundingBox:
    """lamin, lomin, lamax, lomax as query strings -> a validated, size-limited box.

    The box can't cross the 180th meridian (lomin must be below lomax): OpenSky can't answer
    that in one request, so the client splits or clamps it first (the web app keeps the larger
    side). The size limit applies after widening to the cache grid, which is what we'd send.
    """
    values = {}
    for key in BBOX_KEYS:
        raw = query.get(key)
        if raw is None:
            raise ProtocolError(f"Missing query parameter {key}")
        try:
            values[key] = float(raw)
        except ValueError as error:
            raise ProtocolError(f"{key} must be a number") from error
        if not math.isfinite(values[key]):
            raise ProtocolError(f"{key} must be a finite number")
    try:
        box = BoundingBox(**values)
    except ValueError as error:
        raise ProtocolError(str(error)) from error
    if snap_to_grid(box).area_sq_deg > MAX_TRAFFIC_BOX_AREA_SQ_DEG:
        raise ProtocolError(
            f"The box can be at most {MAX_TRAFFIC_BOX_AREA_SQ_DEG:g} square degrees; zoom in"
        )
    return box


def parse_deconflict_request(data: Any, now_sec: float) -> DeconflictRequest:
    if not isinstance(data, dict):
        raise ProtocolError("The request body must be a JSON object")
    mission_data = data.get("mission")
    if not isinstance(mission_data, dict):
        raise ProtocolError("The request needs a mission object")
    mission = mission_from_dict(mission_data)
    check_flyable(mission)
    include = data.get("includeTraffic", True)
    if not isinstance(include, bool):
        raise ProtocolError("includeTraffic must be true or false")
    if include and mission_bbox(mission).area_sq_deg > MAX_MISSION_BOX_AREA_SQ_DEG:
        raise ProtocolError("The mission is too spread out to fetch traffic for it in one request")
    return DeconflictRequest(
        mission=mission,
        launch_sec=_launch_time(data.get("launchTimeUtc"), now_sec),
        include_traffic=include,
        ground_elevation_m=_ground_elevation(data.get("groundElevationM", 0.0)),
    )


def mission_bbox(mission: Mission, margin_deg: float = TRAFFIC_MARGIN_DEG) -> BoundingBox:
    """Every waypoint and zone corner, plus `margin_deg` on each side (clamped to the globe)."""
    points = [(w.lat_deg, w.lon_deg) for r in mission.routes for w in r.waypoints]
    points += [p for z in mission.keep_out_zones for p in z.polygon]
    lats, lons = [p[0] for p in points], [p[1] for p in points]
    return BoundingBox(
        lamin=max(-90.0, min(lats) - margin_deg),
        lomin=max(-180.0, min(lons) - margin_deg),
        lamax=min(90.0, max(lats) + margin_deg),
        lomax=min(180.0, max(lons) + margin_deg),
    )


def _launch_time(value: Any, now_sec: float) -> float:
    """ISO 8601 with a timezone, e.g. 2026-12-18T15:00:00Z. Missing means now."""
    if value is None:
        return now_sec
    if not isinstance(value, str):
        raise ProtocolError("launchTimeUtc must be an ISO 8601 string")
    try:
        when = datetime.fromisoformat(value)
    except ValueError as error:
        raise ProtocolError(f"launchTimeUtc is not a valid ISO 8601 time: {value!r}") from error
    if when.tzinfo is None:
        raise ProtocolError("launchTimeUtc needs a timezone, e.g. 2026-12-18T15:00:00Z")
    launch = when.timestamp()
    if not now_sec - MAX_LAUNCH_BEHIND_SEC <= launch <= now_sec + MAX_LAUNCH_AHEAD_SEC:
        raise ProtocolError(
            "launchTimeUtc must be within 15 minutes before and 6 hours after now; "
            "traffic predictions are meaningless further out"
        )
    return launch


def _ground_elevation(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ProtocolError("groundElevationM must be a number")
    if not MIN_GROUND_ELEVATION_M <= value <= MAX_GROUND_ELEVATION_M:
        raise ProtocolError(
            f"groundElevationM must be between {MIN_GROUND_ELEVATION_M:g} and "
            f"{MAX_GROUND_ELEVATION_M:g} m"
        )
    return float(value)
