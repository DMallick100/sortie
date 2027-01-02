"""The Round-2 detector, run live: every second on the last 10 s of channels.

`StreamDetector` keeps a rolling [100, channels] window, computes the hand features once a
second and asks a model for class probabilities. The decision rule is Round 2's: an attack
call needs probability >= the calibrated threshold, and an ALARM needs the same attack call
PERSISTENCE times in a row.

`load_gbm_px4` reads a Round-2 seed folder (our own pickle, written by sortie_ml.experiment;
never unpickle files from anywhere else). `residual_rule_model` is a crude stand-in with two
hand thresholds, used by the tests and CI where the trained model file is not available. It
is NOT the detector behind any reported result.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sortie.sensors.channels import CHANNELS
from sortie.sensors.features import FEATURE_NAMES, hand_features
from sortie.sensors.scenario import CLASS_NAMES, JAMMED, NORMAL, SPOOFED

WINDOW_TICKS = 100
PERSISTENCE = 3
MODEL_NAME = "gbm_px4"
FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}
RULE_SPOOF_RESID_MPS = 2.5
RULE_JAM_VALID_FRAC = 0.5
RULE_CONFIDENCE = 0.99
# What the checks read on a healthy flight; reported until the first 10 s window is full.
NEUTRAL_FEATURES: dict[str, float] = {
    "valid_frac": 1.0,
    "sats_ratio_avg": 1.0,
    "sats_ratio_min": 1.0,
    "hdop_ratio_avg": 1.0,
    "hdop_ratio_max": 1.0,
}

# hand features [F] -> class probabilities [3]
ProbaModel = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DetectorSpec:
    """A probability model and its decision rule."""

    name: str
    proba: ProbaModel
    threshold: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be a probability")


@dataclass(frozen=True)
class Detection:
    """One second's output. `alarm` is NORMAL (0) unless the persistence rule fired."""

    probs: np.ndarray  # [3] normal / jammed / spoofed
    call: int
    alarm: int
    features: np.ndarray  # [len(FEATURE_NAMES)] hand features of the window


def load_gbm_px4(seed_dir: Path) -> DetectorSpec:
    """The Round-2 `gbm_px4` model of one training seed with its calibrated threshold."""
    model_path, metrics_path = seed_dir / "baselines_px4.pkl", seed_dir / "metrics.json"
    if not model_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"{seed_dir} has no Round-2 baselines_px4.pkl + metrics.json")
    threshold = json.loads(metrics_path.read_text())["thresholds"][MODEL_NAME]["threshold"]
    gbm, _logreg = pickle.loads(model_path.read_bytes())  # our own artifact, see docstring
    columns = list(gbm.feature_columns)
    classes = np.asarray(gbm.model.classes_, dtype=int)

    def proba(features: np.ndarray) -> np.ndarray:
        out = np.zeros(len(CLASS_NAMES))
        out[classes] = gbm.model.predict_proba(features[None, columns])[0]
        return out

    return DetectorSpec(MODEL_NAME, proba, float(threshold))


def residual_rule_model(features: np.ndarray) -> np.ndarray:
    """Test stand-in: low GNSS validity -> jammed, large GNSS-vs-air residual -> spoofed."""
    if features[FEATURE_INDEX["valid_frac"]] < RULE_JAM_VALID_FRAC:
        call = JAMMED
    elif features[FEATURE_INDEX["vel_resid_avg"]] > RULE_SPOOF_RESID_MPS:
        call = SPOOFED
    else:
        call = NORMAL
    probs = np.full(len(CLASS_NAMES), (1.0 - RULE_CONFIDENCE) / (len(CLASS_NAMES) - 1))
    probs[call] = RULE_CONFIDENCE
    return probs


RULE_DETECTOR = DetectorSpec("residual_rule", residual_rule_model, 0.9)


class StreamDetector:
    """Rolling window + persistence counter for ONE episode (call `reset` between episodes).

    The window and the run counter are this object's private working memory; everything it
    returns is a fresh `Detection`.
    """

    def __init__(self, spec: DetectorSpec) -> None:
        self._spec = spec
        self._window = np.zeros((WINDOW_TICKS, len(CHANNELS)), dtype=np.float32)
        self._filled = 0
        self._run = 0
        self._last_call = NORMAL

    @property
    def name(self) -> str:
        return self._spec.name

    def reset(self) -> None:
        self._window = np.zeros((WINDOW_TICKS, len(CHANNELS)), dtype=np.float32)
        self._filled, self._run, self._last_call = 0, 0, NORMAL

    def idle(self) -> Detection:
        """No opinion: what the detector reports before it has 10 s of data."""
        features = np.zeros(len(FEATURE_NAMES))
        for name, value in NEUTRAL_FEATURES.items():
            features[FEATURE_INDEX[name]] = value
        return Detection(np.array([1.0, 0.0, 0.0]), NORMAL, NORMAL, features)

    def update(self, rows: np.ndarray) -> Detection:
        """Push this second's rows [T, channels] and evaluate the window that ends now."""
        rows = np.asarray(rows, dtype=np.float32)[-WINDOW_TICKS:]
        if rows.ndim != 2 or rows.shape[1] != len(CHANNELS):
            raise ValueError(f"expected rows [T, {len(CHANNELS)}], got {rows.shape}")
        self._window = np.concatenate((self._window[len(rows) :], rows))
        self._filled = min(self._filled + len(rows), WINDOW_TICKS)
        if self._filled < WINDOW_TICKS:
            return self.idle()
        features = hand_features(self._window[None])[0].astype(np.float64)
        probs = np.asarray(self._spec.proba(features), dtype=float)
        call = int(probs.argmax())
        if call != NORMAL and probs[call] < self._spec.threshold:
            call = NORMAL
        self._run = 0 if call == NORMAL else (self._run + 1 if call == self._last_call else 1)
        self._last_call = call
        alarm = call if self._run >= PERSISTENCE else NORMAL
        return Detection(probs, call, alarm, features)
