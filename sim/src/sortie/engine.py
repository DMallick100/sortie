"""Runs every drone in a mission forward in time as fast as the CPU allows (no real-time waits)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from sortie.disturbance import CALM, Disturbance, StepEnv
from sortie.domain import Mission
from sortie.vehicle import (
    ACTIVE_STATUSES,
    Status,
    VehicleParams,
    VehicleState,
    initial_state,
    launch_if_due,
    step,
)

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
    disturbance: Disturbance | None = None,
) -> SimResult:
    """Fixed-time-step simulation. Stops when every drone is done or max_duration_sec passes.

    A route with a launch delay waits on the ground (status `waiting`) until then.
    `disturbance` (wind, GPS outages, lost links, losses) is optional; without it every drone
    flies in calm air with working GPS and comms, exactly as before failure injection existed.
    """
    if dt_sec <= 0:
        raise ValueError("dt_sec must be positive")
    params = params or VehicleParams()
    routes = {r.asset_id: r for r in mission.routes}
    states = tuple(initial_state(r, params) for r in mission.routes)
    frames = [Frame(0.0, states)]
    env_for = _environment(disturbance, dt_sec)

    step_count = 0
    while _any_flying(states) and step_count * dt_sec < max_duration_sec:
        t_start = step_count * dt_sec
        step_count += 1
        states = tuple(
            step(
                launch_if_due(s, routes[s.asset_id], t_start),
                routes[s.asset_id],
                params,
                dt_sec,
                env_for(s.asset_id, t_start),
            )
            for s in states
        )
        frames.append(Frame(step_count * dt_sec, states))

    return SimResult(frames=tuple(frames), dt_sec=dt_sec)


EnvSource = Callable[[str, float], StepEnv]


def _environment(disturbance: Disturbance | None, dt_sec: float) -> EnvSource:
    """Returns env_for(asset_id, t_sec) -> StepEnv for this run.

    The heading-noise random walk needs fresh random numbers every step; they come from one
    private `random.Random` seeded by the disturbance, never the global RNG, so a run replays
    exactly. Each step's noise is Gaussian with standard deviation drift * sqrt(dt).
    """
    if disturbance is None:
        return lambda _asset_id, _t_sec: CALM
    rng = random.Random(disturbance.noise_seed)
    failures = dict(disturbance.drones)
    sigma_deg = disturbance.heading_walk_deg * math.sqrt(dt_sec)

    def env_for(asset_id: str, t_sec: float) -> StepEnv:
        drone = failures.get(asset_id)
        if drone is None:
            return StepEnv(wind=disturbance.wind)
        noise = rng.gauss(0.0, sigma_deg) if drone.gps_lost_at(t_sec) else 0.0
        return drone.env_at(t_sec, disturbance.wind, noise)

    return env_for


def _any_flying(states: tuple[VehicleState, ...]) -> bool:
    return any(s.status in ACTIVE_STATUSES for s in states)
