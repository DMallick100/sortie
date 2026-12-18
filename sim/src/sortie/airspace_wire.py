"""Traffic and deconfliction results -> camelCase dicts for /api/traffic and /api/deconflict.

Pure: reads frozen types, returns new dicts ready for JSON. Times on the wire are unix seconds
(`...TimeSec`) or mission seconds (`...TSec`, i.e. T+).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sortie.airspace import AirspaceReport
from sortie.credits import CreditUsage
from sortie.deconflict import ClosestApproach, Conflict, Separation
from sortie.domain import Route
from sortie.resolve import Resolution
from sortie.traffic import Aircraft, BoundingBox, TrafficSnapshot

Json = dict[str, Any]


def aircraft_to_dict(aircraft: Aircraft) -> Json:
    return {
        "icao24": aircraft.icao24,
        "callsign": aircraft.callsign,
        "latDeg": aircraft.lat_deg,
        "lonDeg": aircraft.lon_deg,
        "altM": aircraft.alt_m,
        "groundSpeedMps": aircraft.ground_speed_mps,
        "trackDeg": aircraft.track_deg,
        "verticalRateMps": aircraft.vertical_rate_mps,
        "onGround": aircraft.on_ground,
        "positionTimeSec": aircraft.position_time_sec,
    }


def traffic_to_dict(snapshot: TrafficSnapshot, bbox: BoundingBox, usage: CreditUsage) -> Json:
    """GET /api/traffic response. `bbox` echoes the request so the client can drop stale ones."""
    return {
        **_source(snapshot),
        "bbox": bbox.as_params(),
        "aircraft": [aircraft_to_dict(a) for a in snapshot.aircraft],
        "credits": {
            "usedTodayEstimate": usage.used_today_estimate,
            "remaining": usage.remaining,
            "dailyLimit": usage.daily_limit,
        },
    }


def report_to_dict(report: AirspaceReport) -> Json:
    """POST /api/deconflict response."""
    traffic = report.traffic
    return {
        "launchTimeUtc": datetime.fromtimestamp(report.launch_sec, UTC).isoformat(),
        "traffic": {**_source(traffic), "aircraftCount": len(traffic.aircraft)}
        if traffic
        else None,
        "separation": {
            "aircraft": _separation(report.config.aircraft),
            "drone": _separation(report.config.drone),
        },
        "groundElevationM": report.config.ground_elevation_m,
        "conflicts": [conflict_to_dict(c) for c in report.conflicts],
        "resolutions": [resolution_to_dict(r) for r in report.resolutions],
        "unresolved": list(report.unresolved),
    }


def conflict_to_dict(conflict: Conflict) -> Json:
    return {
        "id": f"{conflict.kind}|{conflict.asset_id}|{conflict.other}|{conflict.start_t_sec:g}",
        "kind": str(conflict.kind),
        "assetId": conflict.asset_id,
        "other": conflict.other,
        "startTSec": conflict.start_t_sec,
        "endTSec": conflict.end_t_sec,
        "closest": _closest(conflict.closest),
        "predictionAgeSec": conflict.prediction_age_sec,
    }


def resolution_to_dict(resolution: Resolution) -> Json:
    return {
        "assetId": resolution.asset_id,
        "kinds": list(resolution.kinds),
        "description": resolution.description,
        "route": route_to_dict(resolution.route),
        "addedDelaySec": resolution.added_delay_sec,
        "altitudeOffsetM": resolution.altitude_offset_m,
        "addedDistanceM": resolution.added_distance_m,
    }


def route_to_dict(route: Route) -> Json:
    """Same shape as Route in web/src/domain/mission.ts."""
    return {
        "assetId": route.asset_id,
        "waypoints": [
            {"latDeg": w.lat_deg, "lonDeg": w.lon_deg, "altM": w.alt_m, "tSec": w.t_sec}
            for w in route.waypoints
        ],
        "launchDelaySec": route.launch_delay_sec,
    }


def _source(snapshot: TrafficSnapshot) -> Json:
    return {
        "source": snapshot.source,
        "snapshotTimeSec": snapshot.time_sec,
        "recordedAtSec": snapshot.recorded_at_sec,
        "notice": snapshot.notice,
    }


def _separation(separation: Separation) -> Json:
    return {"horizontalM": separation.horizontal_m, "verticalM": separation.vertical_m}


def _closest(closest: ClosestApproach) -> Json:
    return {
        "tSec": closest.t_sec,
        "horizontalM": closest.horizontal_m,
        "verticalM": closest.vertical_m,
        "latDeg": closest.lat_deg,
        "lonDeg": closest.lon_deg,
        "altM": closest.alt_m,
    }
