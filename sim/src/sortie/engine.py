"""Runs every drone in a mission forward in time as fast as the CPU allows (no real-time waits)."""

from __future__ import annotations

from dataclasses import dataclass

from sortie.domain import Mission
from sortie.vehicle import Status, VehicleParams, VehicleState, initial_state, step

DEFAULT_DT_SEC = 0.5
DEFAULT_MAX_DURATION_SEC = 2 * 3600


@dataclass(frozen=True)
class Frame:
    """A snapshot of every drone at one moment, for playback."""

    t_sec: float
    vehicles: tuple[VehicleState, ...]


@dataclass(frozen=True)
class SimResult:
    frames: tuple[Frame, ...]
    dt_sec: float

    @property
    def final(self) -> Frame:
        return self.frames[-1]

    @property
    def all_complete(self) -> bool:
        return all(v.status is Status.COMPLETE for v in self.final.vehicles)


def simulate(
    mission: Mission,
    params: VehicleParams | None = None,
    dt_sec: float = DEFAULT_DT_SEC,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
) -> SimResult:
    """Fixed-time-step simulation. Stops when every drone is done or max_duration_sec passes."""
    if dt_sec <= 0:
        raise ValueError("dt_sec must be positive")
    params = params or VehicleParams()
    routes = {r.asset_id: r for r in mission.routes}
    states = tuple(initial_state(r, params) for r in mission.routes)
    frames = [Frame(0.0, states)]

    step_count = 0
    while _any_flying(states) and step_count * dt_sec < max_duration_sec:
        step_count += 1
        states = tuple(step(s, routes[s.asset_id], params, dt_sec) for s in states)
        frames.append(Frame(step_count * dt_sec, states))

    return SimResult(frames=tuple(frames), dt_sec=dt_sec)


def _any_flying(states: tuple[VehicleState, ...]) -> bool:
    return any(s.status is Status.FLYING for s in states)
