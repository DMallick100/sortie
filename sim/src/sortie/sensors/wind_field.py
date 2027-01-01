"""Time-varying wind along one flight: what the air really does around a constant forecast.

Sortie's engine flies through a constant wind. Real air adds three things on top, and each is
one term here (all horizontal, north/east, m/s):

- slow drift: the mean wind wanders over minutes (first-order Gauss-Markov, tau 1-5 min);
- gust fronts: now and then the wind steps by a few m/s within seconds (thermals, shear
  lines, terrain), modelled as Poisson-timed ramped steps;
- turbulence: continuous gusts. A first-order ("Dryden-like") coloured noise whose correlation
  time is L / V, a turbulence length L (MIL-HDBK-1797 gives L ~ 200-500 m at low altitude)
  divided by the airspeed V. The real Dryden lateral spectrum is second order; this keeps the
  intensity and the correlation time and drops the exact spectral shape.

Intensities (MIL-HDBK-1797 low-altitude model, sigma ~ 0.1 * wind at 20 ft): light turbulence
is about 0.8 m/s RMS and moderate about 1.5 m/s.

Simplification: the true ground track is not changed (Sortie's autopilot holds the route), so
every wind change shows up as a change of the air-relative velocity: the airspeed and the
sideslip move, the GNSS track does not. That is the part a GNSS-vs-air-data check sees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sortie.sensors.noise import frozen_array, gauss_markov, ramped_steps
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack

MIN_AIRSPEED_FOR_TAU_MPS = 5.0


@dataclass(frozen=True)
class WindFieldSpec:
    slow_sigma_mps: float = 0.8
    slow_tau_sec: float = 150.0
    front_rate_per_sec: float = 1.0 / 400.0
    front_step_mps: tuple[float, float] = (1.0, 4.0)
    front_ramp_sec: tuple[float, float] = (3.0, 15.0)
    turbulence_sigma_mps: float = 0.8
    turbulence_length_m: float = 300.0

    def __post_init__(self) -> None:
        if min(self.slow_sigma_mps, self.turbulence_sigma_mps, self.front_rate_per_sec) < 0:
            raise ValueError("wind intensities and the front rate can't be negative")
        if self.slow_tau_sec <= 0 or self.turbulence_length_m <= 0:
            raise ValueError("slow_tau_sec and turbulence_length_m must be positive")


@dataclass(frozen=True, eq=False)
class WindField:
    """Departures from the flight's constant wind, per sample. Read-only arrays."""

    slow_n: np.ndarray  # slow drift + gust fronts: the aircraft has time to weathervane
    slow_e: np.ndarray
    gust_n: np.ndarray  # turbulence: too fast for the nose to follow, so it becomes sideslip
    gust_e: np.ndarray


CALM_FIELD_SPEC = WindFieldSpec(slow_sigma_mps=0.0, front_rate_per_sec=0.0, turbulence_sigma_mps=0)


def simulate_wind_field(
    truth: TruthTrack, spec: WindFieldSpec, rng: np.random.Generator
) -> WindField:
    n = truth.n
    mean_airspeed = max(float(truth.airspeed_mps.mean()), MIN_AIRSPEED_FOR_TAU_MPS)
    turbulence_tau = spec.turbulence_length_m / mean_airspeed

    def slow() -> np.ndarray:
        drift = gauss_markov(rng, spec.slow_sigma_mps, spec.slow_tau_sec, SENSOR_DT_SEC, n)
        fronts = ramped_steps(
            rng, truth.t_sec, spec.front_rate_per_sec, spec.front_step_mps, spec.front_ramp_sec
        )
        return frozen_array(drift + fronts)

    def gust() -> np.ndarray:
        return frozen_array(
            gauss_markov(rng, spec.turbulence_sigma_mps, turbulence_tau, SENSOR_DT_SEC, n)
        )

    return WindField(slow_n=slow(), slow_e=slow(), gust_n=gust(), gust_e=gust())
