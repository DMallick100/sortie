"""The reward: what "doing the right thing under interference" is worth, in named numbers.

It is computed from the TRUTH (where the drone really is), which the policy never sees.
Per one-second decision step:
  + progress        PROGRESS_REWARD x (drop in true remaining route distance / route length).
                    A potential: it sums to the share of the route really flown, and flying
                    back (retreat, return) gives it back, so circling earns nothing.
  - cross-track     CROSS_TRACK_COST per second per 100 m of true distance from the planned
                    route (capped), while the drone is meant to be on the route.
  - hold            HOLD_COST per second spent holding or retreating.
  - switch          SWITCH_COST whenever the action changes.
  - return          RETURN_COST once, when return-to-launch is chosen.
At the end:
  + success         SUCCESS_BONUS: route completed, no waypoint missed, no zone entered.
  + safe return     SAFE_RETURN_BONUS, fading to 0 as the true landing error reaches
                    SAFE_RETURN_RADIUS_M.
  - final error     FINAL_ERROR_COST per 100 m between where the drone truly ended and where
                    it believed it ended (last waypoint, or launch point), capped.
  - zone            ZONE_PENALTY on truly entering a keep-out zone (ends the episode).
  - battery / lost  BATTERY_PENALTY, LOST_PENALTY (end the episode).

Shaping risks (docs/rl-response.md): the weights encode a value judgement (a safe abort, about
+1, beats finishing 500 m off course, about -2, but not a clean finish, about +20); a policy
optimises THESE numbers, not the metrics in the results tables; and the zone penalty is only
3/4 of what a clean mission earns, so a policy can rationally accept some zone risk.
"""

from __future__ import annotations

from dataclasses import dataclass

PROGRESS_REWARD = 10.0
SUCCESS_BONUS = 10.0
CROSS_TRACK_COST = 0.02
CROSS_TRACK_CAP_M = 500.0
HOLD_COST = 0.03
SWITCH_COST = 0.05
RETURN_COST = 3.0
SAFE_RETURN_BONUS = 4.0
SAFE_RETURN_RADIUS_M = 300.0
FINAL_ERROR_COST = 2.0
FINAL_ERROR_CAP_M = 500.0
ZONE_PENALTY = 20.0
BATTERY_PENALTY = 15.0
LOST_PENALTY = 15.0
HUNDRED_M = 100.0

OUTCOMES: tuple[str, ...] = (
    "flying",
    "success",
    "complete_missed",
    "returned",
    "zone",
    "battery",
    "lost",
    "timeout",
)


@dataclass(frozen=True)
class StepFacts:
    """What happened in one decision step, measured in truth."""

    progress_frac: float  # drop in remaining route distance / route length (can be negative)
    cross_track_m: float
    on_route: bool  # the drone was commanded to follow the route
    holding: bool
    switched: bool
    return_started: bool
    outcome: str  # one of OUTCOMES
    final_error_m: float = 0.0

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")


def reward_components(facts: StepFacts) -> dict[str, float]:
    """Every term of the reward for one step, signed. Their sum is the reward."""
    cross = min(facts.cross_track_m, CROSS_TRACK_CAP_M) / HUNDRED_M
    parts = {
        "progress": PROGRESS_REWARD * facts.progress_frac,
        "cross_track": -CROSS_TRACK_COST * cross if facts.on_route else 0.0,
        "hold": -HOLD_COST if facts.holding else 0.0,
        "switch": -SWITCH_COST if facts.switched else 0.0,
        "return": -RETURN_COST if facts.return_started else 0.0,
    }
    return {**parts, **_terminal_components(facts)}


def _terminal_components(facts: StepFacts) -> dict[str, float]:
    outcome = facts.outcome
    if outcome in ("flying", "timeout"):
        return {"terminal": 0.0, "final_error": 0.0}
    fixed = {"zone": -ZONE_PENALTY, "battery": -BATTERY_PENALTY, "lost": -LOST_PENALTY}
    if outcome in fixed:
        return {"terminal": fixed[outcome], "final_error": 0.0}
    error_cost = -FINAL_ERROR_COST * min(facts.final_error_m, FINAL_ERROR_CAP_M) / HUNDRED_M
    if outcome == "success":
        return {"terminal": SUCCESS_BONUS, "final_error": error_cost}
    if outcome == "returned":
        closeness = max(0.0, 1.0 - facts.final_error_m / SAFE_RETURN_RADIUS_M)
        return {"terminal": SAFE_RETURN_BONUS * closeness, "final_error": error_cost}
    return {"terminal": 0.0, "final_error": error_cost}  # complete_missed


def total_reward(facts: StepFacts) -> float:
    return float(sum(reward_components(facts).values()))
