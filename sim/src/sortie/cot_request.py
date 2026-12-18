"""Validate the /api/cot/* and /api/task request bodies into frozen types.

System boundary: nothing from the browser is trusted until it passes here. Every error is a
ProtocolError or MissionFormatError (both ValueErrors) with a readable message.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sortie.adapters.cot.decode import MAX_EVENT_BYTES
from sortie.adapters.cot.event import CotError, check_text
from sortie.domain import Mission, Task, Track, TrackKind, Waypoint
from sortie.mission_io import mission_from_dict
from sortie.protocol import ProtocolError, check_flyable
from sortie.replan import INVESTIGATE

MAX_MISSION_T_SEC = 2 * 3600 + 3600  # longest sim (2 h) plus the longest launch delay (1 h)
MIN_ALT_M, MAX_ALT_M = -500.0, 10_000.0
MAX_SPEED_MPS = 1000.0


@dataclass(frozen=True)
class PreviewRequest:
    track: Track
    simulated: bool


@dataclass(frozen=True)
class IngestRequest:
    xml: str
    mission: Mission | None
    mission_t_sec: float


@dataclass(frozen=True)
class TaskRequest:
    task: Task
    mission: Mission
    mission_t_sec: float


def parse_preview_request(data: Any) -> PreviewRequest:
    """{"vehicle": {assetId, latDeg, lonDeg, altM, headingDeg?, speedMps?, batteryFrac?},
    "simulated": true}: a drone as the rehearsal frame shows it."""
    body = _object(data, "The request body")
    vehicle = _object(body.get("vehicle"), "vehicle")
    battery = vehicle.get("batteryFrac")
    track = Track(
        track_id=_id(vehicle.get("assetId"), "assetId"),
        kind=TrackKind.FRIENDLY_UAS,
        lat_deg=_number(vehicle.get("latDeg"), "latDeg", -90.0, 90.0),
        lon_deg=_number(vehicle.get("lonDeg"), "lonDeg", -180.0, 180.0),
        alt_m=_number(vehicle.get("altM"), "altM", MIN_ALT_M, MAX_ALT_M),
        t_sec=0.0,
        heading_deg=_number(vehicle.get("headingDeg", 0.0), "headingDeg", -360.0, 360.0),
        speed_mps=_number(vehicle.get("speedMps", 0.0), "speedMps", 0.0, MAX_SPEED_MPS),
        battery_frac=None if battery is None else _number(battery, "batteryFrac", 0.0, 1.0),
    )
    return PreviewRequest(track=track, simulated=_bool(body.get("simulated", True), "simulated"))


def parse_ingest_request(data: Any) -> IngestRequest:
    """{"xml": "<event ...>", "mission"?: {...}, "missionTSec"?: 0}."""
    body = _object(data, "The request body")
    xml = body.get("xml")
    if not isinstance(xml, str) or not xml.strip():
        raise ProtocolError("The request needs the CoT event as an xml string")
    if len(xml.encode("utf-8")) > MAX_EVENT_BYTES:
        raise ProtocolError(f"The CoT event is larger than {MAX_EVENT_BYTES // 1024} KB")
    mission = _mission(body["mission"]) if body.get("mission") is not None else None
    return IngestRequest(xml=xml, mission=mission, mission_t_sec=_mission_time(body))


def parse_task_request(data: Any) -> TaskRequest:
    """{"task": {taskId, assetId, kind: "investigate", target: {latDeg, lonDeg}},
    "mission": {...}, "missionTSec"?: 0}: the vendor-neutral (JSON) way to send a task."""
    body = _object(data, "The request body")
    task = _object(body.get("task"), "task")
    if task.get("kind") != INVESTIGATE:
        raise ProtocolError(f'task.kind must be "{INVESTIGATE}"')
    target = _object(task.get("target"), "task.target")
    parsed = Task(
        task_id=_id(task.get("taskId"), "taskId"),
        asset_id=_id(task.get("assetId"), "assetId"),
        kind=INVESTIGATE,
        target=Waypoint(
            lat_deg=_number(target.get("latDeg"), "latDeg", -90.0, 90.0),
            lon_deg=_number(target.get("lonDeg"), "lonDeg", -180.0, 180.0),
            alt_m=0.0,
            t_sec=0.0,
        ),
    )
    if body.get("mission") is None:
        raise ProtocolError("The request needs a mission object")
    mission = _mission(body["mission"])
    return TaskRequest(task=parsed, mission=mission, mission_t_sec=_mission_time(body))


def _object(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{what} must be a JSON object")
    return value


def _mission(value: Any) -> Mission:
    mission = mission_from_dict(_object(value, "mission"))
    check_flyable(mission)
    return mission


def _mission_time(body: dict[str, Any]) -> float:
    return _number(body.get("missionTSec", 0.0), "missionTSec", 0.0, MAX_MISSION_T_SEC)


def _id(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{name} must be a string")
    try:
        return check_text(value, name)
    except CotError as error:
        raise ProtocolError(str(error)) from error


def _number(value: Any, name: str, low: float, high: float) -> float:
    # bool is a subclass of int in Python, so rule it out explicitly.
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ProtocolError(f"{name} must be a number")
    if not low <= value <= high:
        raise ProtocolError(f"{name} must be between {low:g} and {high:g}")
    return float(value)


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolError(f"{name} must be true or false")
    return value
