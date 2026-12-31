"""Noise processes: right spread, right correlation, reproducible, read-only arrays."""

import math

import numpy as np
import pytest

from sortie.sensors.noise import frozen_array, gauss_markov, random_walk, white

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
