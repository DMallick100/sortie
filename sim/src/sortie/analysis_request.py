"""POST /api/analyze request body: parse and validate it into a frozen AnalyzeRequest.

Body: {"mission": {...Mission JSON...}, "preset": "contested", "runs": 100, "seed": 1}
Only `mission` is required. Raises ProtocolError or MissionFormatError (both ValueErrors).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sortie.domain import Mission
from sortie.failures import PRESETS
from sortie.mission_io import mission_from_dict
from sortie.protocol import ProtocolError, check_flyable

DEFAULT_PRESET = "nominal"
DEFAULT_RUNS = 100
MIN_RUNS = 1
MAX_RUNS = 1000
DEFAULT_SEED = 1
MAX_SEED = 2**53 - 1  # largest integer a browser's JSON numbers carry exactly


@dataclass(frozen=True)
class AnalyzeRequest:
    mission: Mission
    preset: str
    runs: int
    seed: int


def parse_analyze_request(data: Any) -> AnalyzeRequest:
    if not isinstance(data, dict):
        raise ProtocolError("The request body must be a JSON object")
    mission_data = data.get("mission")
    if not isinstance(mission_data, dict):
        raise ProtocolError("The request needs a mission object")
    mission = mission_from_dict(mission_data)
    check_flyable(mission)
    return AnalyzeRequest(
        mission=mission,
        preset=_preset(data.get("preset", DEFAULT_PRESET)),
        runs=_whole_number(data.get("runs", DEFAULT_RUNS), "runs", MIN_RUNS, MAX_RUNS),
        seed=_whole_number(data.get("seed", DEFAULT_SEED), "seed", 0, MAX_SEED),
    )


def _preset(value: Any) -> str:
    if not isinstance(value, str) or value not in PRESETS:
        known = ", ".join(PRESETS)
        raise ProtocolError(f"Unknown preset {value!r}; choose one of: {known}")
    return value


def _whole_number(value: Any, name: str, low: int, high: int) -> int:
    # bool is a subclass of int in Python, so rule it out explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{name} must be a whole number")
    if not low <= value <= high:
        raise ProtocolError(f"{name} must be between {low} and {high}")
    return value
