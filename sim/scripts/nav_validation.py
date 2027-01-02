"""Normal-flight dead reckoning diagnostics using paired sensor counterfactuals."""

import argparse
import json
import math
from dataclasses import replace

import numpy as np

from sortie.closedloop.air_tick import air_sample
from sortie.closedloop.episode import NO_ATTACK, Episode, sample_episode
from sortie.closedloop.guidance import Command
from sortie.closedloop.navigator import NavMode
from sortie.closedloop.plan import SensorPlan
from sortie.closedloop.world import TICKS_PER_SECOND, start, tick
from sortie.sensors.truth import SENSOR_DT_SEC
from sortie.vehicle import AIRBORNE_STATUSES

FULL = "full"
FORECAST = "known_forecast_wind"
ALL_IDEAL = "ideal_horizontal_air_and_known_forecast_wind"
NAMES = (
    FULL,
    FORECAST,
    "no_sensor_wind_field",
    "no_compass_error",
    "no_airspeed_error",
    "no_trim_or_skid",
    ALL_IDEAL,
)
DR = Command(NavMode.DEAD_RECKONING)
GNSS = Command(NavMode.GNSS)


def normal_episode(seed: int) -> tuple[Episode, int]:
    # Mirror ResponseEnv._sample without importing the ML stack into a sim diagnostic.
    for attempt in range(5):
        drawn_seed = seed + attempt * 7919
        try:
            return sample_episode(drawn_seed, NO_ATTACK), drawn_seed
        except ValueError as exc:
            if "the undisturbed flight does not complete" not in str(exc):
                raise
    raise ValueError(f"no flyable normal episode near {seed}")


def without_each_error(plan: SensorPlan) -> dict[str, SensorPlan]:
    return {
        "no_sensor_wind_field": replace(
            plan, wind_slow=np.zeros_like(plan.wind_slow), gust=np.zeros_like(plan.gust)
        ),
        "no_compass_error": replace(plan, heading_err=np.zeros_like(plan.heading_err)),
        "no_airspeed_error": replace(
            plan,
            airspeed_noise=np.zeros_like(plan.airspeed_noise),
            airspeed_scale=1,
            airspeed_offset=0,
            aoa_trim_rad=0,
        ),
        "no_trim_or_skid": replace(plan, trim_sideslip_deg=0, skid_gain_sec=0),
    }


def north_east(speed_mps: float, heading_deg: float) -> tuple[float, float]:
    angle = math.radians(heading_deg)
    return speed_mps * math.cos(angle), speed_mps * math.sin(angle)


def trace_cold(episode: Episode, duration_sec: int) -> dict:
    plan, state = start(episode)
    variants = without_each_error(plan)
    wind = np.array((episode.wind.north_mps, episode.wind.east_mps))
    positions = np.zeros((len(NAMES), 2))
    horizon = duration_sec * TICKS_PER_SECOND
    horizon_errors = None
    while state.k < min(horizon, episode.max_ticks) and state.vehicle.status in AIRBORNE_STATUSES:
        state, _ = tick(episode, plan, state, DR)
        true = state.true
        full = north_east(state.air.airspeed_mps, state.air.mag_heading_deg)
        ideal = north_east(true.airspeed_mps, true.heading_deg)
        changed = [air_sample(state.k, true, variants[name]) for name in NAMES[2:-1]]
        velocities = np.array(
            [full, np.add(full, wind)]
            + [north_east(a.airspeed_mps, a.mag_heading_deg) for a in changed]
            + [np.add(ideal, wind)]
        )
        positions += velocities * SENSOR_DT_SEC
        if state.k == horizon:
            baseline = (state.nav.north_m, state.nav.east_m)
            np.testing.assert_allclose(positions[0], baseline, rtol=0, atol=1e-9)
            np.testing.assert_allclose(
                positions[1] - positions[0], wind * duration_sec, rtol=0, atol=1e-9
            )
            errors = positions - (true.north_m, true.east_m)
            horizon_errors = dict(zip(NAMES, (v.tolist() for v in errors), strict=True))
        # Match the environment's stopping rule for a zone entry. The caller checks
        # other response-environment stops by separately replaying archived scores.
        if state.in_zone:
            break
    return {
        "elapsed_sec": state.k / TICKS_PER_SECOND,
        "stop": "zone" if state.in_zone else state.vehicle.status,
        "errors_ne_m": horizon_errors,
    }


def trace_after_warmup(episode: Episode, warmup_sec: int, duration_sec: int) -> dict:
    plan, state = start(episode)
    switch = warmup_sec * TICKS_PER_SECOND
    end = switch + duration_sec * TICKS_PER_SECOND
    at_switch = None
    while state.k < min(end, episode.max_ticks) and state.vehicle.status in AIRBORNE_STATUSES:
        state, _ = tick(episode, plan, state, GNSS if state.k < switch else DR)
        if state.k == switch:
            at_switch = {
                "wind_started": state.nav.wind_started,
                "coast_ticks": state.nav.coast_ticks,
                "offset_m": math.hypot(
                    state.nav.north_m - state.true.north_m, state.nav.east_m - state.true.east_m
                ),
            }
        if state.in_zone:
            break
    return {
        "elapsed_sec": state.k / TICKS_PER_SECOND,
        "stop": "zone" if state.in_zone else state.vehicle.status,
        "switch": at_switch,
        "offset_m": math.hypot(
            state.nav.north_m - state.true.north_m, state.nav.east_m - state.true.east_m
        )
        if state.k == end
        else None,
    }


def summarize(rows: list[dict]) -> dict:
    eligible = [row["cold"]["errors_ne_m"] for row in rows if row["cold"]["errors_ne_m"]]
    if not eligible:
        return {"paired_n": 0}
    full = np.array([math.hypot(*row[FULL]) for row in eligible])
    result = {}
    for name in NAMES:
        distances = np.array([math.hypot(*row[name]) for row in eligible])
        effect = full - distances
        result[name] = {
            "median_m": float(np.median(distances)),
            "median_paired_reduction_m": float(np.median(effect)),
            "improved_n": int(np.count_nonzero(effect > 0)),
        }
    return {"paired_n": len(eligible), "variants": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--warmup-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.first_seed < 0 or min(args.count, args.seconds, args.warmup_seconds) < 1:
        parser.error("use nonnegative seeds, positive time intervals and a positive count")
    rows = []
    for seed in range(args.first_seed, args.first_seed + args.count):
        episode, drawn_seed = normal_episode(seed)
        cold = trace_cold(episode, args.seconds)
        warm = trace_after_warmup(episode, args.warmup_seconds, args.seconds)
        rows.append({"seed": seed, "drawn_seed": drawn_seed, "cold": cold, "warm": warm})
    print(
        json.dumps(
            {"parameters": vars(args), "summary": summarize(rows), "rows": rows},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
