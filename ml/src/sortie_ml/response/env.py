"""Gymnasium environment: one drone, one route, one (possible) attacker, one decision a second.

Each `step` applies the chosen action for one second (10 closed-loop ticks), runs the
detector on the new channel rows, and returns an observation built only from what the drone
knows (obs.py), a reward computed from the truth (reward.py), and an `info` dict that DOES
carry truth for evaluation, plots and the oracle baseline. Policies must not read `info`
(the oracle is the labelled exception).

Seeding: `reset(seed=s)` seeds the env's generator, which then draws training episode seeds
below TRAIN_SEED_LIMIT. `reset(options={"episode_seed": n})` flies exactly episode n; the
evaluation uses numbers from EVAL_SEED_BASE up, which training can never draw.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import gymnasium as gym
import numpy as np
from sortie.closedloop.episode import TRAIN, ResponseConfig, sample_episode
from sortie.closedloop.guidance import Maneuver
from sortie.closedloop.world import TICKS_PER_SECOND, Episode, WorldState, start, tick
from sortie.sensors.attacks import JAM_LABEL_DB
from sortie.sensors.scenario import NORMAL
from sortie.vehicle import AIRBORNE_STATUSES, Status

from sortie_ml.response.actions import CONTINUE_GNSS, N_ACTIONS, RETURN_DR, command_for
from sortie_ml.response.detector import RULE_DETECTOR, DetectorSpec, StreamDetector
from sortie_ml.response.geometry import (
    MissionGeometry,
    build_geometry,
    distance_to_route_m,
    remaining_m,
)
from sortie_ml.response.obs import OBS_LIMIT, OBS_SIZE, Knowledge, build_observation
from sortie_ml.response.reward import StepFacts, reward_components

TRAIN_SEED_LIMIT = 1_000_000_000
EVAL_SEED_BASE = 2_000_000_000
LOST_DISTANCE_M = 1500.0
DIVERGENCE_WINDOW_SEC = 30
RESAMPLE_TRIES = 5
RESAMPLE_STRIDE = 7919
STATUS_OUTCOMES = {Status.RETURNED: "returned", Status.BATTERY_DEPLETED: "battery"}

DetectorFactory = Callable[[], DetectorSpec]


class ResponseEnv(gym.Env):
    """See the module docstring. Observation: Box[OBS_SIZE]; action: Discrete(6)."""

    metadata = {"render_modes": []}

    def __init__(
        self, config: ResponseConfig = TRAIN, detector: DetectorSpec = RULE_DETECTOR
    ) -> None:
        super().__init__()
        self.config = config
        self.observation_space = gym.spaces.Box(-OBS_LIMIT, OBS_LIMIT, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self._detector = StreamDetector(detector)
        self._episode: Episode | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        chosen = (options or {}).get("episode_seed")
        if chosen is None:
            chosen = int(self.np_random.integers(0, TRAIN_SEED_LIMIT))
        self._episode = _sample(int(chosen), self.config)
        self._plan, self._state = start(self._episode)
        self._geometry = build_geometry(self._episode)
        self._detector.reset()
        self._last_action = CONTINUE_GNSS
        self._alarm_at: float | None = None
        self._gaps: deque = deque(maxlen=DIVERGENCE_WINDOW_SEC + 1)
        self._remaining = remaining_m(self._geometry, (0.0, 0.0), 1)
        obs = build_observation(self._knowledge(self._detector.idle()), self._geometry)
        return obs, {"episode_seed": int(chosen), "scenario": self._episode.scenario}

    def step(self, action: int):
        if self._episode is None:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        was_returning = self._state.vehicle.status is Status.RETURNING
        command = command_for(action)
        rows, entered = [], False
        for _ in range(TICKS_PER_SECOND):
            self._state, row = tick(self._episode, self._plan, self._state, command)
            rows.append(row.values)
            entered = entered or self._state.in_zone
            if entered or self._state.vehicle.status not in AIRBORNE_STATUSES:
                break
        detection = self._detector.update(np.asarray(rows, dtype=np.float32))
        if detection.alarm != NORMAL:
            self._alarm_at = self._elapsed()
        effective = RETURN_DR if (was_returning or action == RETURN_DR) else action
        facts = self._facts(effective, command.maneuver, was_returning, entered)
        self._last_action = effective
        obs = build_observation(self._knowledge(detection), self._geometry)
        parts = reward_components(facts)
        terminated = facts.outcome not in ("flying", "timeout")
        truncated = facts.outcome == "timeout"
        info = self._info(facts, detection, parts)
        return obs, float(sum(parts.values())), terminated, truncated, info

    def _elapsed(self) -> float:
        return self._state.k / TICKS_PER_SECOND

    def _true_position(self) -> tuple[float, float]:
        return self._state.true.north_m, self._state.true.east_m

    def _facts(
        self, action: int, maneuver: Maneuver, was_returning: bool, entered: bool
    ) -> StepFacts:
        state, geometry = self._state, self._geometry
        position = self._true_position()
        remaining = remaining_m(geometry, position, state.vehicle.next_wp)
        progress = (self._remaining - remaining) / max(geometry.route_length_m, 1.0)
        self._remaining = remaining
        off_route = distance_to_route_m(geometry, position)
        outcome = _outcome(self._episode, state, entered, off_route)
        returning = was_returning or action == RETURN_DR
        return StepFacts(
            progress_frac=progress,
            cross_track_m=off_route,
            on_route=maneuver is Maneuver.ROUTE and not returning,
            holding=maneuver in (Maneuver.HOLD, Maneuver.RETREAT) and not returning,
            switched=action != self._last_action,
            return_started=action == RETURN_DR and not was_returning,
            outcome=outcome,
            final_error_m=_final_error(geometry, position, outcome),
        )

    def _knowledge(self, detection) -> Knowledge:
        state, episode = self._state, self._episode
        fix, nav = state.fix, state.nav
        gnss = (fix.pos_n, fix.pos_e) if state.gnss_valid else None
        gap = None
        if gnss is not None:
            gap = (gnss[0] - nav.air_path_n, gnss[1] - nav.air_path_e)
        self._gaps.append(gap)
        oldest = self._gaps[0]
        full = len(self._gaps) == self._gaps.maxlen and gap is not None and oldest is not None
        divergence = math.hypot(gap[0] - oldest[0], gap[1] - oldest[1]) if full else 0.0
        endurance = episode.params.battery_wh / episode.params.power_w * 3600.0
        return Knowledge(
            gnss_valid=state.gnss_valid,
            detection=detection,
            sec_since_alarm=None if self._alarm_at is None else self._elapsed() - self._alarm_at,
            coast_ticks=nav.coast_ticks,
            estimate=(nav.north_m, nav.east_m),
            gnss_position=gnss,
            divergence_30s_m=divergence,
            compass_deg=state.air.mag_heading_deg,
            next_wp=state.vehicle.next_wp,
            battery_frac=state.vehicle.battery_frac,
            elapsed_sec=self._elapsed(),
            nominal_duration_sec=episode.nominal_duration_sec,
            endurance_sec=endurance,
            cruise_speed_mps=episode.params.cruise_speed_mps,
            returning=state.vehicle.status in (Status.RETURNING, Status.RETURNED),
            last_action=self._last_action,
        )

    def _info(self, facts: StepFacts, detection, parts: dict[str, float]) -> dict:
        state = self._state
        truth = state.gnss_truth
        return {
            "scenario": self._episode.scenario,
            "outcome": facts.outcome,
            "t_sec": self._elapsed(),
            "alarm": int(detection.alarm),
            "true_position": self._true_position(),
            "estimate": (state.nav.north_m, state.nav.east_m),
            "true_off_route_m": facts.cross_track_m,
            "final_error_m": facts.final_error_m,
            "missed_waypoints": state.vehicle.missed_waypoints,
            "battery_frac": state.vehicle.battery_frac,
            "spoof_pull_m": truth.spoof_pull_m,
            "jam_degradation_db": truth.jam_degradation_db,
            "attack_active": truth.spoof_weight > 0 or truth.jam_degradation_db >= JAM_LABEL_DB,
            "reward_parts": parts,
        }


def _sample(seed: int, config: ResponseConfig) -> Episode:
    """Episode `seed`; a route whose undisturbed flight cannot finish is redrawn."""
    error: ValueError | None = None
    for attempt in range(RESAMPLE_TRIES):
        try:
            return sample_episode(seed + attempt * RESAMPLE_STRIDE, config)
        except ValueError as exc:  # raised by nominal_track for an unflyable draw
            error = exc
    raise RuntimeError(f"no flyable episode near seed {seed}") from error


def _outcome(episode: Episode, state: WorldState, entered: bool, off_route_m: float) -> str:
    status = state.vehicle.status
    if entered:
        return "zone"
    if status is Status.COMPLETE:
        return "success" if state.vehicle.missed_waypoints == 0 else "complete_missed"
    if status in STATUS_OUTCOMES:
        return STATUS_OUTCOMES[status]
    if off_route_m > LOST_DISTANCE_M:
        return "lost"
    return "timeout" if state.k >= episode.max_ticks else "flying"


def _final_error(geometry: MissionGeometry, position: tuple[float, float], outcome: str) -> float:
    """How far the drone truly is from where it believes the flight ended."""
    if outcome in ("success", "complete_missed"):
        goal = geometry.waypoints[-1]
    elif outcome == "returned":
        goal = geometry.waypoints[0]
    else:
        return 0.0
    return math.hypot(position[0] - goal[0], position[1] - goal[1])
