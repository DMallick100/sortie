"""One airspace check: fetch traffic (optional), find 4D conflicts, suggest verified fixes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sortie.airspace_request import DeconflictRequest, mission_bbox
from sortie.credits import CreditUsage
from sortie.deconflict import Conflict, DeconflictConfig, find_conflicts
from sortie.resolve import Resolution, suggest_resolutions
from sortie.traffic import BoundingBox, TrafficSnapshot


class TrafficProvider(Protocol):
    def fetch(self, bbox: BoundingBox) -> TrafficSnapshot: ...

    def credit_usage(self) -> CreditUsage: ...


@dataclass(frozen=True)
class AirspaceReport:
    launch_sec: float
    config: DeconflictConfig
    traffic: TrafficSnapshot | None  # None when traffic wasn't requested
    conflicts: tuple[Conflict, ...]
    resolutions: tuple[Resolution, ...]
    unresolved: tuple[str, ...]  # conflicted drones with no verified fix


def check_airspace(request: DeconflictRequest, provider: TrafficProvider) -> AirspaceReport:
    """CPU-bound (and may wait on OpenSky): the server runs this in a worker thread."""
    traffic = provider.fetch(mission_bbox(request.mission)) if request.include_traffic else None
    aircraft = traffic.aircraft if traffic else ()
    config = DeconflictConfig(ground_elevation_m=request.ground_elevation_m)
    conflicts = find_conflicts(request.mission, aircraft, request.launch_sec, config)
    resolutions = suggest_resolutions(
        request.mission, conflicts, aircraft, request.launch_sec, config
    )
    fixed = {r.asset_id for r in resolutions}
    unresolved = tuple(
        r.asset_id
        for r in request.mission.routes
        if r.asset_id not in fixed and any(c.involves(r.asset_id) for c in conflicts)
    )
    return AirspaceReport(
        launch_sec=request.launch_sec,
        config=config,
        traffic=traffic,
        conflicts=conflicts,
        resolutions=resolutions,
        unresolved=unresolved,
    )
