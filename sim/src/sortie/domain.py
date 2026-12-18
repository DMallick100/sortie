"""Core mission types shared by the simulator and every adapter.

Mirrors web/src/domain/mission.ts; keep the two in sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class Waypoint:
    lat_deg: float
    lon_deg: float
    alt_m: float
    t_sec: float


@dataclass(frozen=True)
class Route:
    """One drone's flight plan. Waypoint times count from this route's own launch, which is
    `launch_delay_sec` after mission start (0 = launch with the mission)."""

    asset_id: str
    waypoints: tuple[Waypoint, ...]
    launch_delay_sec: float = 0.0


@dataclass(frozen=True)
class KeepOutZone:
    zone_id: str
    polygon: tuple[tuple[float, float], ...]  # (lat, lon) pairs
    floor_m: float
    ceiling_m: float


@dataclass(frozen=True)
class Mission:
    name: str
    routes: tuple[Route, ...]
    keep_out_zones: tuple[KeepOutZone, ...] = ()


class TrackKind(StrEnum):
    FRIENDLY_UAS = "friendly_uas"
    AIRCRAFT = "aircraft"
    DETECTION = "detection"


@dataclass(frozen=True)
class Track:
    """Anything with a position that an adapter publishes or ingests."""

    track_id: str
    kind: TrackKind
    lat_deg: float
    lon_deg: float
    alt_m: float
    t_sec: float
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    battery_frac: float | None = None


@dataclass(frozen=True)
class Task:
    """A command received from an external C2 system, e.g. a Lattice task."""

    task_id: str
    asset_id: str
    kind: str
    target: Waypoint | None = None
    params: dict[str, str] = field(default_factory=dict)
