"""Shared truths for the sensor tests: a straight, level eastbound flight in calm air."""

import numpy as np

from sortie.disturbance import CALM_AIR, Wind
from sortie.sensors.truth import SENSOR_DT_SEC, TruthTrack, track_from_samples

SPEED_MPS = 15.0
ALT_M = 100.0


def straight_truth(seconds: float = 300.0, wind: Wind = CALM_AIR) -> TruthTrack:
    """Due east along 40 N at SPEED_MPS, sampled at the sensor rate."""
    t = np.arange(0.0, seconds, SENSOR_DT_SEC)
    metres_per_deg_lon = 111_195.0 * np.cos(np.radians(40.0))
    return track_from_samples(
        t_sec=t,
        lat_deg=np.full_like(t, 40.0),
        lon_deg=-87.0 + SPEED_MPS * t / metres_per_deg_lon,
        alt_m=np.full_like(t, ALT_M),
        heading_deg=np.full_like(t, 90.0),
        airspeed_mps=np.full_like(t, SPEED_MPS),
        wind=wind,
    )


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)
