"""Monte Carlo: fly the same mission many times under random failures and report how often it works.

Success definition (per run): EVERY drone finishes its route with status `complete`, without
missing a waypoint (a waypoint it believed it reached while dead reckoning, but was really more
than MISSED_WAYPOINT_M away from), AND no drone ever enters a keep-out zone's polygon inside
that zone's altitude band. Anything else is a failed run.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from sortie.domain import Mission
from sortie.engine import Frame, SimResult, simulate
from sortie.failures import FailureConfig, sample_disturbance
from sortie.stats import wilson_interval
from sortie.vehicle import Status, VehicleParams, VehicleState
from sortie.zones import find_violations

DEFAULT_RUNS = 100
RUN_SEED_BITS = 64


class FailureCause(StrEnum):
    LOST = "lost"  # attrition
    RETURNED = "returned"  # lost link, flew home
    BATTERY = "battery"  # ran out of battery in the air
    ZONE_VIOLATION = "zone_violation"  # entered a keep-out zone
    INCOMPLETE = "incomplete"  # missed a waypoint, or still flying when the sim timed out


@dataclass(frozen=True)
class FailurePoint:
    """Where and when one drone failed in one run, for the map."""

    cause: FailureCause
    asset_id: str
    lat_deg: float
    lon_deg: float
    t_sec: float


@dataclass(frozen=True)
class RunOutcome:
    success: bool
    completed: frozenset[str]  # asset ids that finished their whole route
    failures: tuple[FailurePoint, ...]
    flight_time_sec: float


@dataclass(frozen=True)
class DroneRate:
    asset_id: str
    completed_runs: int
    completion_rate: float


@dataclass(frozen=True)
class BatchReport:
    """Results of `runs` rehearsals. Same mission, config, and seed always give an equal report.

    `cause_counts` counts drone-runs: a drone that failed in a run counts once per cause (one
    zone_violation however many zones it entered). `failure_points` has one point per failure,
    one per zone entered. `runtime_sec` is wall-clock time and is left out of equality checks.
    """

    runs: int
    seed: int
    successes: int
    success_rate: float
    ci_low: float
    ci_high: float
    per_drone: tuple[DroneRate, ...]
    cause_counts: tuple[tuple[FailureCause, int], ...]
    failure_points: tuple[FailurePoint, ...]
    mean_flight_time_sec: float
    runtime_sec: float = field(default=0.0, compare=False)


def run_batch(
    mission: Mission,
    config: FailureConfig,
    runs: int = DEFAULT_RUNS,
    seed: int = 0,
    params: VehicleParams | None = None,
) -> BatchReport:
    """Rehearse `mission` `runs` times, each with its own randomly drawn failures.

    One master RNG seeded with `seed` hands each run its own seed, so run i is reproducible
    on its own and the global `random` module is never touched.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    params = params or VehicleParams()
    started = time.perf_counter()
    master = random.Random(seed)
    outcomes = tuple(
        rehearse_once(mission, config, params, random.Random(master.getrandbits(RUN_SEED_BITS)))
        for _ in range(runs)
    )
    return summarize(mission, outcomes, seed, runtime_sec=time.perf_counter() - started)


def rehearse_once(
    mission: Mission, config: FailureConfig, params: VehicleParams, rng: random.Random
) -> RunOutcome:
    disturbance = sample_disturbance(mission, config, params, rng)
    result = simulate(mission, params, disturbance=disturbance)
    return judge_run(mission, result)


def judge_run(mission: Mission, result: SimResult) -> RunOutcome:
    """Apply the success definition to one finished simulation."""
    drone_failures = tuple(
        failure
        for index, vehicle in enumerate(result.final.vehicles)
        if (failure := _drone_failure(result.frames, index, vehicle)) is not None
    )
    zone_failures = tuple(
        FailurePoint(FailureCause.ZONE_VIOLATION, v.asset_id, v.lat_deg, v.lon_deg, v.t_sec)
        for v in find_violations(result.frames, mission.keep_out_zones)
    )
    failed_ids = {f.asset_id for f in drone_failures}
    completed = frozenset(v.asset_id for v in result.final.vehicles) - failed_ids
    failures = drone_failures + zone_failures
    return RunOutcome(
        success=not failures,
        completed=completed,
        failures=failures,
        flight_time_sec=result.final.t_sec,
    )


def _drone_failure(
    frames: tuple[Frame, ...], index: int, final: VehicleState
) -> FailurePoint | None:
    """Why this drone didn't finish, located where it went wrong; None if it finished cleanly."""
    if final.status is Status.COMPLETE and final.missed_waypoints == 0:
        return None
    if final.status is Status.LOST:
        return _point(FailureCause.LOST, final, frames[-1].t_sec)
    if final.status is Status.BATTERY_DEPLETED:
        return _point(FailureCause.BATTERY, final, frames[-1].t_sec)
    if final.status in (Status.RETURNED, Status.RETURNING):
        # Where the link was lost: the first frame it stopped flying its route.
        return _first(frames, index, FailureCause.RETURNED, _heading_home)
    if final.missed_waypoints > 0:
        return _first(frames, index, FailureCause.INCOMPLETE, lambda v: v.missed_waypoints > 0)
    return _point(FailureCause.INCOMPLETE, final, frames[-1].t_sec)  # timed out mid-route


def _heading_home(vehicle: VehicleState) -> bool:
    # Not "not FLYING": a delayed drone is WAITING before launch, which isn't a lost link.
    return vehicle.status in (Status.RETURNING, Status.RETURNED)


def _point(cause: FailureCause, vehicle: VehicleState, t_sec: float) -> FailurePoint:
    return FailurePoint(cause, vehicle.asset_id, vehicle.lat_deg, vehicle.lon_deg, t_sec)


def _first(
    frames: tuple[Frame, ...],
    index: int,
    cause: FailureCause,
    happened: Callable[[VehicleState], bool],
) -> FailurePoint:
    """Locate the first frame where `happened` became true for drone `index`.

    Callers pass a condition the final frame satisfies, so a match always exists.
    """
    frame = next(f for f in frames if happened(f.vehicles[index]))
    return _point(cause, frame.vehicles[index], frame.t_sec)


def summarize(
    mission: Mission, outcomes: tuple[RunOutcome, ...], seed: int, runtime_sec: float = 0.0
) -> BatchReport:
    runs = len(outcomes)
    successes = sum(o.success for o in outcomes)
    ci_low, ci_high = wilson_interval(successes, runs)
    return BatchReport(
        runs=runs,
        seed=seed,
        successes=successes,
        success_rate=successes / runs,
        ci_low=ci_low,
        ci_high=ci_high,
        per_drone=_per_drone(mission, outcomes),
        cause_counts=_cause_counts(outcomes),
        failure_points=tuple(p for o in outcomes for p in o.failures),
        mean_flight_time_sec=sum(o.flight_time_sec for o in outcomes) / runs,
        runtime_sec=runtime_sec,
    )


def _per_drone(mission: Mission, outcomes: tuple[RunOutcome, ...]) -> tuple[DroneRate, ...]:
    runs = len(outcomes)
    done = {r.asset_id: sum(r.asset_id in o.completed for o in outcomes) for r in mission.routes}
    return tuple(DroneRate(asset_id, count, count / runs) for asset_id, count in done.items())


def _cause_counts(outcomes: tuple[RunOutcome, ...]) -> tuple[tuple[FailureCause, int], ...]:
    """Drone-runs per cause, every cause listed (zero included) in a fixed order."""
    counts = Counter(
        cause for o in outcomes for cause, _asset in {(f.cause, f.asset_id) for f in o.failures}
    )
    return tuple((cause, counts[cause]) for cause in FailureCause)
