"""Uncertainty for the detector metrics: spread across training seeds and bootstrap over flights.

Two different questions:
- "How much does the number move if I retrain?" -> mean and standard deviation across seeds.
- "How much does it move if I had drawn other flights?" -> a bootstrap 95 % confidence interval:
  resample the test FLIGHTS with replacement (flights, not windows: windows of one flight are
  far from independent), recompute the metric, and take the 2.5th and 97.5th percentiles.
With several seeds the per-flight outcomes are averaged over seeds first, so the interval is
for the seed-averaged metric.
"""

from __future__ import annotations

import numpy as np

N_BOOTSTRAP = 2000
CI_PERCENTILES = (2.5, 97.5)
BOOTSTRAP_SEED = 20_261_231


def mean_std(values: list[float]) -> dict[str, float | int | None]:
    """Mean and sample standard deviation of per-seed values (None entries are dropped)."""
    kept = np.array([v for v in values if v is not None], dtype=float)
    if len(kept) == 0:
        return {"mean": None, "std": None, "n": 0}
    std = float(kept.std(ddof=1)) if len(kept) > 1 else 0.0
    return {"mean": float(kept.mean()), "std": std, "n": int(len(kept))}


def _resamples(n: int, n_boot: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("need at least one flight to bootstrap")
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (n_boot, n))


def rate_ci(
    counts: np.ndarray, hours: np.ndarray, n_boot: int = N_BOOTSTRAP
) -> dict[str, float | int]:
    """Events per hour = sum(counts) / sum(hours), with a bootstrap CI over flights.

    `counts` may be [flights] or [seeds, flights]; seeds are averaged per flight.
    """
    per_flight = np.atleast_2d(np.asarray(counts, dtype=float)).mean(axis=0)
    hours = np.asarray(hours, dtype=float)
    if per_flight.shape != hours.shape or hours.sum() <= 0:
        raise ValueError("counts and hours must describe the same flights, with hours > 0")
    picks = _resamples(len(hours), n_boot)
    rates = per_flight[picks].sum(axis=1) / hours[picks].sum(axis=1)
    low, high = np.percentile(rates, CI_PERCENTILES)
    return {
        "value": float(per_flight.sum() / hours.sum()),
        "ci_low": float(low),
        "ci_high": float(high),
        "flights": int(len(hours)),
        "hours": float(hours.sum()),
    }


def fraction_ci(hits: np.ndarray, n_boot: int = N_BOOTSTRAP) -> dict[str, float | int]:
    """Mean of a per-flight 0/1 outcome ([flights] or [seeds, flights]) with a bootstrap CI."""
    per_flight = np.atleast_2d(np.asarray(hits, dtype=float)).mean(axis=0)
    picks = _resamples(len(per_flight), n_boot)
    low, high = np.percentile(per_flight[picks].mean(axis=1), CI_PERCENTILES)
    return {
        "value": float(per_flight.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "flights": int(len(per_flight)),
    }
