import numpy as np
from stable_baselines3.common.env_checker import check_env

from sortie_ml.response.env import TRAIN_SEED_LIMIT
from sortie_ml.response.run import Learned, SensorChoice, evaluation_seeds


def test_sensor_only():
    env = SensorChoice()
    check_env(env)
    assert env.action_space.n == 2
    a, _ = env.reset(seed=15)
    b, _ = env.reset(seed=15)
    np.testing.assert_array_equal(a, b)


def test_split():
    sets = [set(evaluation_seeds(i)) for i in range(3)]
    assert min(sets[0]) > TRAIN_SEED_LIMIT + 1000000
    assert len(set.union(*sets)) == 3 * 100


def test_policy_uses_only_observation():
    class Stub:
        def predict(self, obs, deterministic):
            assert deterministic
            return obs[0], None

    assert Learned(Stub()).act(np.array([1]), {"attack_active": False}) == 1
