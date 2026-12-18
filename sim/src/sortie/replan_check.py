"""Is a re-planned route flyable? Never assumed: the new mission is simulated (calm air, from
T+0) and the drone must finish its route without entering a keep-out zone it didn't already."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sortie.domain import Mission
from sortie.engine import Frame, simulate
from sortie.replan import Replan
from sortie.vehicle import ACTIVE_STATUSES, Status
from sortie.zones import find_violations


@dataclass(frozen=True)
class Feasibility:
    feasible: bool
    outcome: str  # the drone's final sim status, e.g. "complete", "battery_depleted"
    finish_t_sec: float  # mission time when the drone stopped (or the sim ended)
    battery_frac: float  # left at the end
    reason: str | None  # why not feasible; None when feasible


def check_replan(original: Mission, replan: Replan) -> Feasibility:
    asset_id = replan.asset_id
    frames = simulate(replan.mission).frames
    final = next(v for v in frames[-1].vehicles if v.asset_id == asset_id)
    new_zones = _zones_entered(replan.mission, frames, asset_id) - _zones_entered(
        original, simulate(original).frames, asset_id
    )
    reason = None
    if final.status is not Status.COMPLETE:
        reason = f"{asset_id} can't finish the new route: it ends {final.status.value}"
    elif new_zones:
        reason = f"{asset_id} would enter keep-out zone {', '.join(sorted(new_zones))}"
    return Feasibility(
        feasible=reason is None,
        outcome=final.status.value,
        finish_t_sec=_finish_time(frames, asset_id),
        battery_frac=final.battery_frac,
        reason=reason,
    )


def _zones_entered(mission: Mission, frames: Sequence[Frame], asset_id: str) -> set[str]:
    violations = find_violations(frames, mission.keep_out_zones)
    return {v.zone_id for v in violations if v.asset_id == asset_id}


def _finish_time(frames: Sequence[Frame], asset_id: str) -> float:
    """First frame where the drone is done (no longer waiting, flying, or returning)."""
    for frame in frames:
        vehicle = next(v for v in frame.vehicles if v.asset_id == asset_id)
        if vehicle.status not in ACTIVE_STATUSES:
            return frame.t_sec
    return frames[-1].t_sec
