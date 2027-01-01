"""Noise processes: right spread, right correlation, reproducible, read-only arrays."""

import math

import numpy as np
import pytest

from sortie.sensors.noise import (
    delayed,
    frozen_array,
    gauss_markov,
    gauss_markov_multi,
    moving_average,
    ramped_steps,
    random_walk,
    white,
)

N = 200_000


def test_white_noise_has_requested_sigma():
    samples = white(np.random.default_rng(1), 2.0, N)
    assert samples.std() == pytest.approx(2.0, rel=0.02)
    assert abs(samples.mean()) < 0.02


def test_white_noise_zero_sigma_is_zeros_and_negative_is_rejected():
    assert not white(np.random.default_rng(0), 0.0, 5).any()
    with pytest.raises(ValueError):
        white(np.random.default_rng(0), -1.0, 5)


def test_random_walk_spread_grows_with_sqrt_time():
    rng = np.random.default_rng(2)
    ends = np.array([random_walk(rng, 0.0, 0.5, 0.1, 1001)[-1] for _ in range(4000)])
    assert ends.std() == pytest.approx(0.5 * math.sqrt(100.0), rel=0.05)


def test_random_walk_starts_at_its_start_value():
    assert random_walk(np.random.default_rng(0), 3.0, 1.0, 0.1, 10)[0] == 3.0


def test_gauss_markov_is_stationary_with_its_correlation_time():
    x = gauss_markov(np.random.default_rng(3), 1.5, 2.0, 0.1, N)
    assert x.std() == pytest.approx(1.5, rel=0.05)
    lag = 20  # one correlation time: autocorrelation should be exp(-1)
    corr = np.corrcoef(x[:-lag], x[lag:])[0, 1]
    assert corr == pytest.approx(math.exp(-1), abs=0.05)


def test_gauss_markov_rejects_bad_time_constants():
    with pytest.raises(ValueError):
        gauss_markov(np.random.default_rng(0), 1.0, 0.0, 0.1, 10)


def test_same_seed_same_noise():
    a = gauss_markov(np.random.default_rng(9), 1.0, 3.0, 0.1, 50)
    b = gauss_markov(np.random.default_rng(9), 1.0, 3.0, 0.1, 50)
    assert np.array_equal(a, b)


def test_frozen_array_is_a_read_only_copy():
    source = np.array([1.0, 2.0])
    frozen = frozen_array(source)
    source[0] = 99.0
    assert frozen[0] == 1.0
    with pytest.raises(ValueError):
        frozen[0] = 5.0


def test_multi_gauss_markov_columns_are_independent_with_the_right_sigma():
    out = gauss_markov_multi(np.random.default_rng(3), 1.5, 5.0, 0.1, 50_000, 4)
    assert out.shape == (50_000, 4)
    assert out.std(axis=0) == pytest.approx(np.full(4, 1.5), rel=0.1)
    assert abs(np.corrcoef(out[:, 0], out[:, 1])[0, 1]) < 0.1
    assert gauss_markov_multi(np.random.default_rng(3), 0.0, 5.0, 0.1, 10, 4).shape == (10, 4)
    with pytest.raises(ValueError):
        gauss_markov_multi(np.random.default_rng(3), -1.0, 5.0, 0.1, 10, 4)


def test_ramped_steps_ease_in_and_validate():
    t = np.arange(0.0, 1000.0, 0.1)
    steps = ramped_steps(np.random.default_rng(4), t, 1 / 100, (2.0, 2.0), (10.0, 10.0))
    assert steps[0] == pytest.approx(0.0, abs=2.0) and np.abs(np.diff(steps)).max() <= 0.02 * 10
    assert not ramped_steps(np.random.default_rng(4), t, 0.0, (2.0, 2.0), (10.0, 10.0)).any()
    with pytest.raises(ValueError):
        ramped_steps(np.random.default_rng(4), t, 1.0, (2.0, 1.0), (10.0, 10.0))


def test_moving_average_keeps_the_mean_and_removes_jitter():
    rng = np.random.default_rng(5)
    noisy = 3.0 + rng.normal(0.0, 1.0, 5000)
    smooth = moving_average(noisy, 20)
    assert smooth.mean() == pytest.approx(3.0, abs=0.05) and smooth.std() < 0.35
    assert moving_average(np.full(7, 2.0), 20) == pytest.approx(np.full(7, 2.0))
    with pytest.raises(ValueError):
        moving_average(noisy, 0)


def test_delayed_shifts_a_signal_in_time_and_holds_the_start():
    t = np.arange(0.0, 10.0, 0.1)
    ramp = 2.0 * t
    late = delayed(ramp, t, 0.5)
    assert late[20:] == pytest.approx(ramp[20:] - 1.0) and late[0] == ramp[0]
    assert np.array_equal(delayed(ramp, t, 0.0), ramp)
    with pytest.raises(ValueError):
        delayed(ramp, t, -1.0)
