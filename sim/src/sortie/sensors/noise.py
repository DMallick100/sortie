"""Seeded noise processes shared by the sensor models. All take a numpy Generator."""

from __future__ import annotations

import math

import numpy as np


def frozen_array(values: np.ndarray | list[float], dtype: type = np.float64) -> np.ndarray:
    """A read-only copy, so frozen dataclasses holding arrays really are immutable."""
    array = np.array(values, dtype=dtype, copy=True)
    array.flags.writeable = False
    return array


def white(rng: np.random.Generator, sigma: float, n: int) -> np.ndarray:
    """Independent Gaussian samples with standard deviation `sigma`."""
    if sigma < 0:
        raise ValueError("sigma can't be negative")
    return rng.normal(0.0, sigma, n) if sigma > 0 else np.zeros(n)


def random_walk(
    rng: np.random.Generator, start: float, sigma_per_sqrt_sec: float, dt_sec: float, n: int
) -> np.ndarray:
    """Brownian motion: after T seconds the spread is sigma_per_sqrt_sec * sqrt(T)."""
    steps = white(rng, sigma_per_sqrt_sec * math.sqrt(dt_sec), n)
    steps[0] = 0.0
    return start + np.cumsum(steps)


def gauss_markov(
    rng: np.random.Generator, sigma: float, tau_sec: float, dt_sec: float, n: int
) -> np.ndarray:
    """Stationary first-order Gauss-Markov (exponentially correlated) noise.

    x[k] = phi * x[k-1] + sigma * sqrt(1 - phi^2) * w[k], phi = exp(-dt / tau). Its standard
    deviation is `sigma` at every step and its correlation time is `tau_sec`.
    """
    if tau_sec <= 0 or dt_sec <= 0:
        raise ValueError("tau_sec and dt_sec must be positive")
    phi = math.exp(-dt_sec / tau_sec)
    drive = white(rng, sigma * math.sqrt(1 - phi * phi), n)
    out = np.empty(n)
    state = rng.normal(0.0, sigma) if sigma > 0 else 0.0
    for k in range(n):
        state = phi * state + drive[k]
        out[k] = state
    return out
