"""Client -> server messages: parse and validate raw WebSocket text into frozen types.

This is the system boundary, so nothing from the browser is trusted until it passes here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sortie.domain import Mission
from sortie.mission_io import mission_from_dict

DEFAULT_SPEED = 10.0
MIN_SPEED = 0.1
MAX_SPEED = 1000.0
MIN_WAYPOINTS_TO_FLY = 2


class ProtocolError(ValueError):
    """A client message is malformed or asks for something impossible."""


class CommandKind(StrEnum):
    PAUSE = "pause"
    RESUME = "resume"
    SPEED = "speed"
    STOP = "stop"
    DISCONNECT = "disconnect"  # never sent by a client; the server queues it when the socket drops
    INVALID = "invalid"  # never sent by a client; a bad control message becomes one of these


@dataclass(frozen=True)
class StartRequest:
    mission: Mission
    speed: float


@dataclass(frozen=True)
class Command:
    """A control message received while frames are streaming."""

    kind: CommandKind
    speed: float | None = None
    message: str | None = None


def parse_start(raw: str) -> StartRequest:
    """Parse the first message. Raises ProtocolError or MissionFormatError (both ValueErrors)."""
    data = _parse_object(raw)
    if data.get("type") != "start":
        raise ProtocolError('The first message must be {"type": "start", ...}')
    mission_data = data.get("mission")
    if not isinstance(mission_data, dict):
        raise ProtocolError("The start message needs a mission object")
    mission = mission_from_dict(mission_data)
    check_flyable(mission)
    return StartRequest(mission=mission, speed=parse_speed(data.get("speed", DEFAULT_SPEED)))


def parse_command(raw: str) -> Command:
    """Parse a control message sent during playback. Raises ProtocolError."""
    data = _parse_object(raw)
    kind = data.get("type")
    simple = {"pause": CommandKind.PAUSE, "resume": CommandKind.RESUME, "stop": CommandKind.STOP}
    if kind in simple:
        return Command(simple[kind])
    if kind == "speed":
        return Command(CommandKind.SPEED, speed=parse_speed(data.get("speed")))
    raise ProtocolError(f"Unknown control message type: {kind!r}")


def parse_speed(value: Any) -> float:
    # bool is a subclass of int in Python, so rule it out explicitly.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ProtocolError("Speed must be a number")
    # Written so NaN fails too: every comparison with NaN is False.
    if not MIN_SPEED <= value <= MAX_SPEED:
        raise ProtocolError(f"Speed must be between {MIN_SPEED:g}x and {MAX_SPEED:g}x")
    return float(value)


def _parse_object(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProtocolError("Message is not valid JSON") from error
    if not isinstance(data, dict):
        raise ProtocolError("Message must be a JSON object")
    return data


def check_flyable(mission: Mission) -> None:
    """Raises ProtocolError unless every route can be flown and asset ids are unique."""
    if not mission.routes:
        raise ProtocolError("The mission has no routes to fly")
    ids = [r.asset_id for r in mission.routes]
    if len(set(ids)) != len(ids):
        raise ProtocolError("Each route needs a unique asset id")
    for route in mission.routes:
        if len(route.waypoints) < MIN_WAYPOINTS_TO_FLY:
            raise ProtocolError(f"{route.asset_id}: needs at least 2 waypoints to fly")
