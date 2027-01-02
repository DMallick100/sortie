"""Offline sensor-selection experiment; never connects to a vehicle."""

import json
import sys
from pathlib import Path

import torch
from gymnasium.spaces import Discrete
from sortie.closedloop.episode import NO_ATTACK, SHIFTED, TRAIN
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from sortie_ml.response.detector import load_gbm_px4
from sortie_ml.response.env import ResponseEnv
from sortie_ml.response.policies import AlwaysDeadReckoning, AlwaysGnss, DeadReckonWhileAlarm
from sortie_ml.response.rollout import run_episode


class SensorChoice(ResponseEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_space = Discrete(2)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("choose GNSS or dead reckoning")
        return super().step(action)


class Learned:
    name = "ppo"

    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def act(self, obs, info):
        return int(self.model.predict(obs, deterministic=True)[0])


def evaluation_seeds(index, base=2_000_000_000):
    start = base + 1_000_000 * index
    return range(start, start + 100)


def evaluate(detector, policies, output, base=2_000_000_000):
    with output.open("x") as stream:
        for index, (split, config) in enumerate(
            [("mixed", TRAIN), ("shifted", SHIFTED), ("normal", NO_ATTACK)]
        ):
            env = SensorChoice(config=config, detector=detector)
            for seed in evaluation_seeds(index, base):
                for policy in policies:
                    result = run_episode(env, policy, seed)
                    row = dict(result.as_dict(), split=split, policy=policy.name)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def main(root, job):
    torch.set_num_threads(1)
    detector = load_gbm_px4(root / "results_v2/seed_0")
    out = root / "response_pilot" / job
    out.mkdir(parents=True, exist_ok=False)
    if job == "baseline":
        policies = [AlwaysGnss(), AlwaysDeadReckoning(), DeadReckonWhileAlarm()]
    else:
        model = PPO(
            "MlpPolicy",
            SensorChoice(detector=detector),
            seed=int(job),
            device="cpu",
            n_steps=1024,
            verbose=1,
        )
        model.learn(131072, callback=CheckpointCallback(16384, str(out)))
        model.save(out / "final")
        policies = [Learned(model)]
    evaluate(detector, policies, out / "episodes.jsonl")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
