"""Check saved response-pilot scores and optionally replay normal flights offline."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

SPLITS = ("mixed", "shifted", "normal")
BASELINES = ("always_gnss", "always_dr", "dr_while_alarm_10s")
OUTCOMES = {"success", "complete_missed", "zone", "battery", "lost", "timeout"}
Scores = dict[tuple[str, int, str], dict]


def read_scores(path: Path, policies: tuple[str, ...]) -> tuple[Scores, str]:
    scores = {}
    payload = path.read_bytes()
    for line in payload.splitlines():
        row = json.loads(line)
        key = row["split"], row["episode_seed"], row["policy"]
        if key in scores:
            raise ValueError(f"{path}: duplicate {key}")
        if row["outcome"] not in OUTCOMES or not math.isfinite(row["total_reward"]):
            raise ValueError(f"{path}: invalid outcome or reward for {key}")
        if row["outcome"] == "success" and row["missed_waypoints"]:
            raise ValueError(f"{path}: successful flight with missed waypoints for {key}")
        scores[key] = row
    expected = {
        (split, seed, policy)
        for i, split in enumerate(SPLITS)
        for seed in range(2_000_000_000 + i * 1_000_000, 2_000_000_100 + i * 1_000_000)
        for policy in policies
    }
    if scores.keys() != expected:
        raise ValueError(
            f"{path}: {len(expected - scores.keys())} missing keys and "
            f"{len(scores.keys() - expected)} extra keys"
        )
    return scores, hashlib.sha256(payload).hexdigest()


def compare(candidate: Scores, baseline: Scores, policy: str) -> dict:
    output = {}
    for split in SPLITS:
        pairs = [
            (row, baseline[split, seed, "always_gnss"])
            for (name, seed, label), row in candidate.items()
            if name == split and label == policy
        ]
        if any(a["scenario"] != b["scenario"] for a, b in pairs):
            raise ValueError(f"{split}: {policy} paired with mismatching scenario labels")
        if split == "normal" and any(a["scenario"] != "normal" for a, _ in pairs):
            raise ValueError(f"{split}: non-normal labels")
        wins = Counter((a["outcome"] == "success", b["outcome"] == "success") for a, b in pairs)
        output[split] = {
            "outcomes": dict(Counter(a["outcome"] for a, _ in pairs)),
            "success_only_candidate": wins[True, False],
            "success_only_always_gnss": wins[False, True],
            "success_both": wins[True, True],
            "mean_paired_reward_delta": mean(
                a["total_reward"] - b["total_reward"] for a, b in pairs
            ),
        }
    return output


def replay_normal(root: Path, baseline: Scores, n: int) -> dict:
    from sortie_ml.response.detector import load_gbm_px4
    from sortie_ml.response.policies import AlwaysDeadReckoning, AlwaysGnss
    from sortie_ml.response.rollout import run_episode
    from sortie_ml.response.run import SensorChoice, evaluation_seeds

    from sortie.closedloop.episode import NO_ATTACK

    detector = load_gbm_px4(root / "results_v2/seed_0")
    env = SensorChoice(config=NO_ATTACK, detector=detector)
    differences = []
    minute_offsets = []
    for seed in list(evaluation_seeds(2))[:n]:
        for policy in (AlwaysGnss(), AlwaysDeadReckoning()):
            trace = run_episode(env, policy, seed, keep_trace=True)
            stored = baseline["normal", seed, policy.name]
            for key, value in trace.result.as_dict().items():
                if isinstance(value, float):
                    identical = math.isclose(value, stored[key], rel_tol=0, abs_tol=1e-6)
                else:
                    identical = value == stored[key]
                if not identical:
                    differences.append(
                        {
                            "seed": seed,
                            "policy": policy.name,
                            "field": key,
                            "replay": value,
                            "saved": stored[key],
                        }
                    )
            if isinstance(policy, AlwaysDeadReckoning):
                for t, estimate, truth in zip(
                    trace.t_sec, trace.estimate_ne, trace.true_ne, strict=True
                ):
                    if t == 60.0:
                        minute_offsets.append(math.dist(estimate, truth))
                        break
    return {
        "rows": 2 * n,
        "differences": differences,
        "minute_n": len(minute_offsets),
        "minute_median_m": median(minute_offsets) if minute_offsets else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--normal-replay", type=int, default=0, choices=range(101), metavar="N")
    parser.add_argument("--ppo-job", action="append", default=[])
    args = parser.parse_args()
    directory = args.data_root / "response_pilot"
    baseline, checksum = read_scores(directory / "baseline/episodes.jsonl", BASELINES)
    summary = {"baseline_sha256": checksum}
    for policy in BASELINES:
        summary[policy] = compare(baseline, baseline, policy)
    for job in args.ppo_job:
        candidate, checksum = read_scores(directory / job / "episodes.jsonl", ("ppo",))
        summary[f"ppo_{job}"] = {"sha256": checksum, **compare(candidate, baseline, "ppo")}
    if args.normal_replay:
        summary["normal_replay"] = replay_normal(args.data_root, baseline, args.normal_replay)
    print(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
