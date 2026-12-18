"""CoT results -> camelCase dicts for the /api/cot/* and /api/task responses. Pure."""

from __future__ import annotations

from typing import Any

from sortie.adapters.cot import CotEvent
from sortie.adapters.cot.encode import format_time
from sortie.airspace_wire import route_to_dict
from sortie.cot_publisher import CotConfig, RehearsalPublisher
from sortie.domain import Task, Track
from sortie.replan import Replan
from sortie.replan_check import Feasibility

Json = dict[str, Any]


def status_to_dict(config: CotConfig, publisher: RehearsalPublisher | None) -> Json:
    """GET /api/cot/status: is rehearsal output going anywhere, and is it working?"""
    endpoint = config.endpoint if publisher is not None else None
    return {
        "enabled": endpoint is not None,
        "transport": endpoint.scheme if endpoint else None,
        "host": endpoint.host if endpoint else None,
        "port": endpoint.port if endpoint else None,
        "multicast": endpoint.is_multicast if endpoint else False,
        "maxRateHz": 1.0 / publisher.interval_sec if publisher else None,
        "sentCount": publisher.sent_count if publisher else 0,
        "lastError": publisher.last_error if publisher else None,
        "configError": config.error,
    }


def event_to_dict(event: CotEvent) -> Json:
    return {
        "uid": event.uid,
        "type": event.cot_type,
        "how": event.how,
        "time": format_time(event.time),
        "stale": format_time(event.stale),
        "callsign": event.callsign,
    }


def track_to_dict(track: Track) -> Json:
    return {
        "trackId": track.track_id,
        "kind": str(track.kind),
        "latDeg": track.lat_deg,
        "lonDeg": track.lon_deg,
        "altM": track.alt_m,
        "timeSec": track.t_sec,
        "headingDeg": track.heading_deg,
        "speedMps": track.speed_mps,
        "batteryFrac": track.battery_frac,
    }


def task_to_dict(task: Task) -> Json:
    target = task.target
    return {
        "taskId": task.task_id,
        "assetId": task.asset_id,
        "kind": task.kind,
        "target": {"latDeg": target.lat_deg, "lonDeg": target.lon_deg} if target else None,
        "remarks": task.params.get("remarks"),
    }


def replan_to_dict(replan: Replan, feasibility: Feasibility) -> Json:
    return {
        "assetId": replan.asset_id,
        "insertedIndex": replan.inserted_index,
        "addedDistanceM": replan.added_distance_m,
        "addedTimeSec": replan.added_time_sec,
        "route": route_to_dict(replan.route),
        "feasible": feasibility.feasible,
        "outcome": feasibility.outcome,
        "finishTSec": feasibility.finish_t_sec,
        "batteryFrac": feasibility.battery_frac,
        "reason": feasibility.reason,
    }
