"""Converts the web app's mission JSON (camelCase, web/src/domain/mission.ts) to Python types."""

from __future__ import annotations

import math
from typing import Any

from sortie.domain import KeepOutZone, Mission, Route, Waypoint

MAX_LAUNCH_DELAY_SEC = 3600.0


class MissionFormatError(ValueError):
    """The JSON doesn't describe a valid mission."""


def mission_from_dict(data: dict[str, Any]) -> Mission:
    try:
        return Mission(
            name=str(data["name"]),
            routes=tuple(_route(r) for r in data["routes"]),
            keep_out_zones=tuple(_zone(z) for z in data.get("keepOutZones", [])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise MissionFormatError(f"Invalid mission JSON: {error!r}") from error


def _route(data: dict[str, Any]) -> Route:
    waypoints = tuple(
        Waypoint(
            lat_deg=float(w["latDeg"]),
            lon_deg=float(w["lonDeg"]),
            alt_m=float(w["altM"]),
            t_sec=float(w["tSec"]),
        )
        for w in data["waypoints"]
    )
    return Route(
        asset_id=str(data["assetId"]),
        waypoints=waypoints,
        launch_delay_sec=_launch_delay(data.get("launchDelaySec", 0.0)),
    )


def _launch_delay(value: Any) -> float:
    """Optional; missing means launch with the mission. bool is an int in Python, so reject it."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("launchDelaySec must be a number")
    if not 0 <= value <= MAX_LAUNCH_DELAY_SEC:
        raise ValueError(f"launchDelaySec must be between 0 and {MAX_LAUNCH_DELAY_SEC:g}")
    return float(value)


def _zone(data: dict[str, Any]) -> KeepOutZone:
    return KeepOutZone(
        zone_id=str(data["id"]),
        polygon=tuple((float(lat), float(lon)) for lat, lon in data["polygon"]),
        floor_m=float(data["floorM"]),
        ceiling_m=float(data["ceilingM"]),
    )
