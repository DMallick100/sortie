import pytest
from torch import nn

from sortie_ml.response.comparison import ARMS, build_model, training_env
from sortie_ml.response.detector import RULE_DETECTOR


def test_arms():
    assert set(ARMS) == {"control", "no_switch_cost", "relu", "gelu", "silu"}
    for arm, activation in zip(
        ("control", "no_switch_cost", "relu", "gelu", "silu"),
        (nn.Tanh, nn.Tanh, nn.ReLU, nn.GELU, nn.SiLU),
        strict=True,
    ):
        model = build_model(arm, 11, RULE_DETECTOR)
        assert model.policy.activation_fn is activation
        assert model.n_steps == 1024 and model.action_space.n == 2
    with pytest.raises(KeyError):
        build_model("other", 11, RULE_DETECTOR)


def test_only_switch_cost_removed():
    a, b = [training_env(k, RULE_DETECTOR) for k in ("control", "no_switch_cost")]
    a.reset(seed=77)
    b.reset(seed=77)
    for action in (0, 1, 1, 0):
        x, r, *_, info = a.step(action)
        y, s, *_, new = b.step(action)
        assert (x == y).all()
        assert info["true_position"] == new["true_position"]
        assert s == pytest.approx(r - info["reward_parts"]["switch"])


def test_replication_selects_distinct_cases_by_training_seed():
    from sortie_ml.response.comparison import evaluation_base
    from sortie_ml.response.run import evaluation_seeds

    assert evaluation_base(11) == 2_000_000_000
    for seed in (41, 53, 67, 79, 97):
        assert evaluation_base(seed) == 2_100_000_000
        for split in range(3):
            cases = evaluation_seeds(split, evaluation_base(seed))
            assert cases.start == 2_100_000_000 + split * 1_000_000
            assert len(cases) == 100
            assert set(cases).isdisjoint(evaluation_seeds(split))
