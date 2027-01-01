"""Seeded noise processes shared by the sensor models. All take a numpy Generator."""

from __future__ import annotations

import math

import numpy as np

# Receivers smooth their position (carrier smoothing, a navigation filter): the correlated
# error has no sample-to-sample jitter. The development PX4 logs show ~3 cm between 10 Hz
# samples, which a 2 s moving average of the correlated error reproduces.
POS_ERROR_SMOOTH_SAMPLES = 20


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
    return gauss_markov_multi(rng, sigma, tau_sec, dt_sec, n, 1)[:, 0]


def gauss_markov_multi(
    rng: np.random.Generator, sigma: float, tau_sec: float, dt_sec: float, n: int, k: int
) -> np.ndarray:
    """[n, k]: k independent Gauss-Markov processes stepped together (one loop over time)."""
    if tau_sec <= 0 or dt_sec <= 0:
        raise ValueError("tau_sec and dt_sec must be positive")
    if sigma < 0 or k < 0:
        raise ValueError("sigma and k can't be negative")
    if sigma == 0 or k == 0:
        return np.zeros((n, k))
    phi = math.exp(-dt_sec / tau_sec)
    drive = rng.normal(0.0, sigma * math.sqrt(1 - phi * phi), (n, k))
    out = np.empty((n, k))
    state = rng.normal(0.0, sigma, k)
    for i in range(n):
        state = phi * state + drive[i]
        out[i] = state
    return out


def ramped_steps(
    rng: np.random.Generator,
    t_sec: np.ndarray,
    rate_per_sec: float,
    size: tuple[float, float],
    ramp_sec: tuple[float, float],
) -> np.ndarray:
    """Sum of Poisson-timed steps, each of a random signed size, eased in over its own ramp."""
    if rate_per_sec < 0 or size[0] > size[1] or ramp_sec[0] <= 0 or ramp_sec[0] > ramp_sec[1]:
        raise ValueError("need rate >= 0, ordered size range and positive ordered ramp range")
    t = np.asarray(t_sec, dtype=float)
    total = np.zeros(len(t))
    for _ in range(int(rng.poisson(rate_per_sec * float(t[-1] - t[0])))):
        start = rng.uniform(t[0], t[-1])
        step = rng.uniform(*size) * (1.0 if rng.random() < 0.5 else -1.0)
        total += step * np.clip((t - start) / rng.uniform(*ramp_sec), 0.0, 1.0)
    return total


def moving_average(values: np.ndarray, samples: int) -> np.ndarray:
    """Centred moving average; near the ends it averages the samples that exist."""
    if samples < 1:
        raise ValueError("samples must be >= 1")
    kernel = np.ones(min(samples, max(len(values), 1)))
    weight = np.convolve(np.ones(len(values)), kernel, mode="same")
    return np.convolve(values, kernel, mode="same") / weight


def delayed(values: np.ndarray, t_sec: np.ndarray, latency_sec: float) -> np.ndarray:
    """`values` as seen `latency_sec` late: out(t) = values(t - latency); the start is held."""
    if latency_sec < 0:
        raise ValueError("latency_sec can't be negative")
    if latency_sec == 0:
        return np.asarray(values, dtype=float)
    t = np.asarray(t_sec, dtype=float)
    return np.interp(t - latency_sec, t, values)
