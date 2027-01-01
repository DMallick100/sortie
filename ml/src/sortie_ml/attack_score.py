"""Score one spoofer against a trained detector: the function an adversary would optimise.

  spoofer parameters -> flight.render(truth, suite, seed, spoofer=...) -> 10 s windows
                     -> CNN class probabilities -> alarm / latency / achieved position error

Everything is deterministic in (truth, suite, seed, spoofer), and the IMU, air-data and wind
noise do not depend on the spoofer (flight.render uses one random stream per sensor), so two
spoofers can be compared on the same flight under the same noise. One call renders one flight
(~0.1 s) and scores ~300 windows; there is no gradient through the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sortie.sensors.attacks import Spoofer
from sortie.sensors.flight import render
from sortie.sensors.sampling import SensorSuite
from sortie.sensors.scenario import CLASS_NAMES, SPOOFED
from sortie.sensors.truth import SENSOR_RATE_HZ, TruthTrack

from sortie_ml.aggregate import PERSISTENCE
from sortie_ml.cnn import WindowCNN, predict_proba
from sortie_ml.data import CHANNEL_SETS, channel_columns, sliding_windows
from sortie_ml.evaluation import ARGMAX, decide
from sortie_ml.metrics import STREAM_STRIDE, alarm_track, flight_latency

WINDOW = 100


@dataclass(frozen=True)
class AttackScore:
    detected: bool  # a "spoofed" alarm was raised after the capture
    latency_sec: float | None  # capture -> first spoofed alarm
    max_p_spoofed: float  # highest P(spoofed) of any window after the capture
    position_error_m: float  # how far the reported position was dragged by the end


def load_cnn(weights: Path, set_name: str) -> WindowCNN:
    """A CNN saved by sortie_ml.experiment (its normalization is inside the weights)."""
    if set_name not in CHANNEL_SETS:
        raise ValueError(f"set_name must be one of {sorted(CHANNEL_SETS)}")
    n = len(CHANNEL_SETS[set_name])
    model = WindowCNN(n, len(CLASS_NAMES), np.zeros(n), np.ones(n))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def window_probabilities(
    model: WindowCNN, series: np.ndarray, set_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """(window end indices [K], class probabilities [K, 3]) for one flight's channel matrix."""
    ends, windows = sliding_windows(series, WINDOW, STREAM_STRIDE)
    columns = channel_columns(CHANNEL_SETS[set_name])
    return ends, predict_proba(model, windows[:, :, columns])


def score_spoofer(
    model: WindowCNN,
    set_name: str,
    truth: TruthTrack,
    suite: SensorSuite,
    spoofer: Spoofer,
    seed: int,
    threshold: float = ARGMAX,
) -> AttackScore:
    """`threshold` is the detector's alarm threshold (see evaluation.Detector)."""
    rendered = render(truth, suite, seed, spoofer=spoofer)
    ends, probs = window_probabilities(model, rendered.series, set_name)
    if len(ends) == 0:
        raise ValueError("flight is shorter than one detector window")
    alarms = alarm_track(decide(probs, threshold), PERSISTENCE)
    latency = flight_latency(ends, alarms, SPOOFED, spoofer.on_sec, SENSOR_RATE_HZ)
    after = ends / SENSOR_RATE_HZ >= spoofer.on_sec
    dragged = np.hypot(rendered.gnss.pos_n - truth.north_m, rendered.gnss.pos_e - truth.east_m)
    return AttackScore(
        detected=latency is not None,
        latency_sec=latency,
        max_p_spoofed=float(probs[after, SPOOFED].max()) if after.any() else 0.0,
        position_error_m=float(np.median(dragged[-WINDOW:])),
    )
