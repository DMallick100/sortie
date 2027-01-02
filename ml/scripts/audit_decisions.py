"""Replay archived sensor-choice policies and record what they did each second. Offline only.

replay DATA OUT   fly GNSS-first and the control/silu models on the 300 archived cases and
                  write OUT/<arm>/<seed>/flights.jsonl. OUT must not exist. DATA is only read.
summarize OUT     print aggregate statistics of a finished replay as JSON.

Only pass a DATA folder you trust: it holds a pickled detector and PPO archives.
"""

# ruff: noqa: E402 -- thread limits must be set before numpy and torch are imported
import argparse
import hashlib
import json
import os
import statistics
from contextlib import contextmanager
from pathlib import Path

for _name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR"):
    os.environ[f"{_name}_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import torch
from sortie.closedloop.episode import NO_ATTACK, SHIFTED, TRAIN
from sortie.closedloop.navigator import NavMode
from sortie.closedloop.world import TICKS_PER_SECOND
from stable_baselines3 import PPO

from sortie_ml.response import env as env_module
from sortie_ml.response.detector import load_gbm_px4
from sortie_ml.response.policies import AlwaysGnss
from sortie_ml.response.rollout import run_episode
from sortie_ml.response.run import Learned, SensorChoice, evaluation_seeds

BASELINE = ("gnss_first", 11)
RUNS = [BASELINE, *((arm, seed) for arm in ("control", "silu") for seed in (11, 22, 33))]
SPLITS = (("mixed", TRAIN), ("shifted", SHIFTED), ("normal", NO_ATTACK))
TICK_KEYS = (
    "gnss_used_ticks",
    "auto_fallback_ticks",
    "dr_chosen_valid_ticks",
    "dr_chosen_invalid_ticks",
)
SUMMED_KEYS = (
    "decisions",
    "dr_chosen_decisions",
    "alarm_decisions",
    "dr_chosen_alarm_decisions",
    "attack_decisions",
    "dr_chosen_attack_decisions",
    "action_switches",
    "nav_source_switches",
)


@contextmanager
def recorded_ticks():
    """Observe (dead reckoning chosen, GNSS valid) per tick without changing the simulation."""
    original, flown = env_module.tick, []

    def observe(episode, plan, state, command):
        new_state, row = original(episode, plan, state, command)
        flown.append((command.nav_mode is NavMode.DEAD_RECKONING, bool(row.valid)))
        return new_state, row

    env_module.tick = observe
    try:
        yield flown
    finally:
        env_module.tick = original


def _changes(sequence):
    """Number of value changes, counting from the initial GNSS state (0 / False)."""
    return sum(a != b for a, b in zip([0, *sequence], sequence, strict=False))


def flight_stats(actions, alarms, attack, flown):
    """Statistics of one flight.

    actions: 0 = GNSS, 1 = dead reckoning, one per second. alarms/attack: the state reported
    AFTER each second. flown: (dead reckoning chosen, GNSS valid) per 0.1 s tick.
    """
    seen = [0, *alarms[:-1]]  # what the policy observed when it decided
    chose = [int(a) == 1 for a in actions]
    return {
        "decisions": len(chose),
        "dr_chosen_decisions": sum(chose),
        "first_dr_decision": chose.index(True) if any(chose) else None,
        "action_switches": _changes([int(a) for a in actions]),
        "alarm_decisions": sum(a != 0 for a in seen),
        "dr_chosen_alarm_decisions": sum(c and a != 0 for c, a in zip(chose, seen, strict=True)),
        "attack_decisions": sum(bool(a) for a in attack),
        "dr_chosen_attack_decisions": sum(
            c and bool(a) for c, a in zip(chose, attack, strict=True)
        ),
        "ticks": len(flown),
        "gnss_used_ticks": sum(not dr and valid for dr, valid in flown),
        "auto_fallback_ticks": sum(not dr and not valid for dr, valid in flown),
        "dr_chosen_valid_ticks": sum(dr and valid for dr, valid in flown),
        "dr_chosen_invalid_ticks": sum(dr and not valid for dr, valid in flown),
        "nav_source_switches": _changes([dr or not valid for dr, valid in flown]),
    }


def mismatches(replayed, archived):
    """Names of replayed result fields that are not exactly what the archive holds."""
    return [key for key, value in replayed.items() if archived.get(key) != value]


def audit_flight(env, policy, episode_seed):
    with recorded_ticks() as flown:
        trace = run_episode(env, policy, episode_seed, keep_trace=True)
    stats = flight_stats(
        trace.action.tolist(), trace.alarm.tolist(), trace.attack_active.tolist(), flown
    )
    return trace.result.as_dict(), stats


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_dir(data, arm, seed):
    folder = "baseline" if arm == BASELINE[0] else arm
    return data / "response_today" / folder / str(seed)


def _archive(run_dir, policy_name):
    rows = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
    return {(r["split"], r["episode_seed"]): r for r in rows if r["policy"] == policy_name}


def _check_detector(run_dir, detector_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    for name, digest in manifest["detector"].items():
        if _sha256(detector_dir / name) != digest:
            raise RuntimeError(f"{name} differs from the detector recorded in {run_dir}")


def _replay_run(run_dir, target, detector, arm, seed):
    is_baseline = arm == BASELINE[0]
    model_path = run_dir / "final.zip"
    inputs = [run_dir / "episodes.jsonl"] + ([] if is_baseline else [model_path])
    before = {p.name: _sha256(p) for p in inputs}
    policy = AlwaysGnss() if is_baseline else Learned(PPO.load(model_path, device="cpu"))
    archived = _archive(run_dir, policy.name)
    target.mkdir(parents=True)
    flights = bad = 0
    with (target / "flights.jsonl").open("x") as stream:
        for index, (split, config) in enumerate(SPLITS):
            env = SensorChoice(config=config, detector=detector)
            for episode_seed in evaluation_seeds(index):
                result, stats = audit_flight(env, policy, episode_seed)
                differs = mismatches(result, archived[(split, episode_seed)])
                row = dict(result, split=split, arm=arm, seed=seed, mismatched=differs, **stats)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                flights, bad = flights + 1, bad + bool(differs)
    if {p.name: _sha256(p) for p in inputs} != before or flights != len(archived):
        raise RuntimeError(f"{arm} {seed}: inputs changed or case count differs from the archive")
    done = dict(arm=arm, seed=seed, flights=flights, mismatched=bad, sha256=before)
    print(json.dumps(done), flush=True)


def replay(data, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    detector_dir = data / "defensive_today" / "results" / "seed_4"
    for arm, seed in RUNS:  # check every manifest before anything is unpickled
        _check_detector(_run_dir(data, arm, seed), detector_dir)
    detector = load_gbm_px4(detector_dir)
    for arm, seed in RUNS:
        _replay_run(_run_dir(data, arm, seed), out / arm / str(seed), detector, arm, seed)


def _load(out, arm, seed):
    lines = (out / arm / str(seed) / "flights.jsonl").read_text().splitlines()
    return {(r["split"], r["episode_seed"]): r for r in map(json.loads, lines)}


def _totals(rows):
    """Seconds and decision counts over a set of flights."""
    seconds = {
        key.removesuffix("_ticks") + "_sec": sum(r[key] for r in rows) / TICKS_PER_SECOND
        for key in TICK_KEYS
    }
    switches = [r["action_switches"] for r in rows]
    return dict(
        {key: sum(r[key] for r in rows) for key in SUMMED_KEYS},
        **seconds,
        flights=len(rows),
        successes=sum(r["outcome"] == "success" for r in rows),
        zone_entries=sum(r["outcome"] == "zone" for r in rows),
        flights_choosing_dr=sum(r["dr_chosen_decisions"] > 0 for r in rows),
        action_switches_median=statistics.median(switches),
        action_switches_max=max(switches),
    )


def _versus(rows, base):
    """Paired against the GNSS-first replay of the same cases."""
    keys = sorted(rows)
    won = {k for k in keys if rows[k]["outcome"] == "success"}
    base_won = {k for k in keys if base[k]["outcome"] == "success"}
    same_nav = [k for k in keys if rows[k]["dr_chosen_valid_ticks"] == 0]
    flown = ("outcome", "duration_sec", "final_error_m", "max_off_route_m", "ticks")
    detail = ("outcome", "dr_chosen_valid_ticks", "dr_chosen_invalid_ticks", "action_switches")
    changed = [
        dict(
            split=k[0],
            episode_seed=k[1],
            scenario=rows[k]["scenario"],
            gnss_first=base[k]["outcome"],
            **{name: rows[k][name] for name in detail},
        )
        for k in keys
        if rows[k]["outcome"] != base[k]["outcome"]
    ]
    return dict(
        gained=len(won - base_won),
        lost=len(base_won - won),
        flights_never_choosing_dr_on_valid_gnss=len(same_nav),
        of_those_not_identical_to_gnss_first=sum(
            any(rows[k][f] != base[k][f] for f in flown) for k in same_nav
        ),
        changed_outcomes=changed,
    )


def summarize(out):
    base = _load(out, *BASELINE)
    report = {}
    for arm, seed in RUNS:
        rows = _load(out, arm, seed)
        if rows.keys() != base.keys():
            raise RuntimeError(f"{arm} {seed} does not cover the same cases as GNSS-first")
        report[f"{arm}-{seed}"] = dict(
            mismatched_flights=sum(bool(r["mismatched"]) for r in rows.values()),
            all=_totals(list(rows.values())),
            splits={s: _totals([r for k, r in rows.items() if k[0] == s]) for s, _ in SPLITS},
            vs_gnss_first=_versus(rows, base),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("replay")
    one.add_argument("data", type=Path)
    one.add_argument("out", type=Path)
    sub.add_parser("summarize").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.data, args.out)
    else:
        print(json.dumps(summarize(args.out), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
