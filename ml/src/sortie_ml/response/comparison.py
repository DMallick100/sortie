"""Paired offline comparisons. Only pass trusted, locally trained detector artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from torch import nn

from sortie_ml.response.detector import load_gbm_px4
from sortie_ml.response.policies import AlwaysDeadReckoning, AlwaysGnss, DeadReckonWhileAlarm
from sortie_ml.response.run import Learned, SensorChoice, evaluate

ARMS = {
    "control": nn.Tanh,
    "no_switch_cost": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}
REPLICATION_SEEDS = (41, 53, 67, 79, 97)
SEEDS = (11, 22, 33, *REPLICATION_SEEDS)
STEPS = 131072


class NoSwitchCost(SensorChoice):
    """Remove one training penalty; evaluation always uses the original reward."""

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        parts = info["reward_parts"]
        updated = {**info, "reward_parts": {**parts, "switch": 0.0}}
        return obs, reward - parts["switch"], done, truncated, updated


def training_env(arm, detector):
    env = NoSwitchCost if arm == "no_switch_cost" else SensorChoice
    return env(detector=detector)


def build_model(arm, seed, detector):
    return PPO(
        "MlpPolicy",
        training_env(arm, detector),
        seed=seed,
        device="cpu",
        n_steps=1024,
        policy_kwargs={"activation_fn": ARMS[arm]},
        verbose=1,
    )


def evaluation_base(seed: int) -> int:
    """Keep the two published cohorts paired within, never across, experiments."""
    return 2_100_000_000 if seed in REPLICATION_SEEDS else 2_000_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=[*ARMS, "baseline"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    detector = load_gbm_px4(args.detector)
    out = args.output / args.arm / str(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {
        name: hashlib.sha256((args.detector / name).read_bytes()).hexdigest()
        for name in ("baselines_px4.pkl", "metrics.json")
    }
    manifest = dict(
        evaluation_seed_base=evaluation_base(args.seed),
        arm=args.arm,
        seed=args.seed,
        detector=hashes,
        threshold=detector.threshold,
        training_steps=0 if args.arm == "baseline" else STEPS,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    if args.arm == "baseline":
        policies = [AlwaysGnss(), AlwaysDeadReckoning(), DeadReckonWhileAlarm()]
    else:
        model = build_model(args.arm, args.seed, detector)
        model.learn(STEPS, callback=CheckpointCallback(16384, str(out)))
        model.save(out / "final")
        policies = [Learned(model)]
    evaluate(detector, policies, out / "episodes.jsonl", evaluation_base(args.seed))


if __name__ == "__main__":
    main()
