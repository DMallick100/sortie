"""Small statistics helpers for Monte Carlo reports."""

from __future__ import annotations

import math

Z_95 = 1.959963984540054  # standard-normal quantile for a two-sided 95% interval


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score confidence interval for a success rate (95% by default).

    The plain "p ± 1.96·sqrt(p(1-p)/n)" interval breaks at the edges: 100/100 successes gives
    [1, 1], claiming certainty. Wilson's interval pulls the centre slightly toward 50% and stays
    inside [0, 1], so 100/100 gives about [0.963, 1]. For 50/100 it gives about [0.404, 0.596].
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    centre = (p + z2 / (2 * trials)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / denominator
    # At 0 or all successes the bound is exactly 0 or 1; skip the floating-point residue.
    low = 0.0 if successes == 0 else max(0.0, centre - half_width)
    high = 1.0 if successes == trials else min(1.0, centre + half_width)
    return low, high
