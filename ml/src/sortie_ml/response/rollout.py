"""Fly episodes with a policy and record what truly happened (for evaluation and plots)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from sortie_ml.response.env import ResponseEnv
from sortie_ml.response.policies import Policy


@dataclass(frozen=True)
class EpisodeResult:
    episode_seed: int
    scenario: str
    outcome: str
    total_reward: float
    duration_sec: float
    final_error_m: float  # true distance from where the drone believes the flight ended
    max_off_route_m: float
    missed_waypoints: int
    alarm_seconds: int
    attack_seconds: int

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, eq=False)
class Trace:
    """Second-by-second record of one episode, for plots."""

    t_sec: np.ndarray
    true_ne: np.ndarray  # [T, 2]
    estimate_ne: np.ndarray  # [T, 2]
    action: np.ndarray
    alarm: np.ndarray
    attack_active: np.ndarray
    result: EpisodeResult


def run_episode(
    env: ResponseEnv, policy: Policy, episode_seed: int, keep_trace: bool = False
) -> EpisodeResult | Trace:
    """One episode, deterministic in (env config, detector, policy, episode_seed)."""
    obs, info = env.reset(options={"episode_seed": episode_seed})
    policy.reset()
    scenario = info["scenario"]
    total, steps, done = 0.0, [], False
    while not done:
        action = int(policy.act(obs, info))
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
        steps.append((info, action))
    infos = [s[0] for s in steps]
    result = EpisodeResult(
        episode_seed=episode_seed,
        scenario=scenario,
        outcome=infos[-1]["outcome"],
        total_reward=total,
        duration_sec=infos[-1]["t_sec"],
        final_error_m=infos[-1]["final_error_m"],
        max_off_route_m=max(i["true_off_route_m"] for i in infos),
        missed_waypoints=infos[-1]["missed_waypoints"],
        alarm_seconds=sum(1 for i in infos if i["alarm"] != 0),
        attack_seconds=sum(1 for i in infos if i["attack_active"]),
    )
    if not keep_trace:
        return result
    return Trace(
        t_sec=np.array([i["t_sec"] for i in infos]),
        true_ne=np.array([i["true_position"] for i in infos]),
        estimate_ne=np.array([i["estimate"] for i in infos]),
        action=np.array([s[1] for s in steps]),
        alarm=np.array([i["alarm"] for i in infos]),
        attack_active=np.array([i["attack_active"] for i in infos]),
        result=result,
    )
