"""Classic baselines on hand features: gradient boosting and logistic regression.

Both see the same 20 (or 15 without C/N0) features from sortie.sensors.features, with
classes weighted so the rarer attack classes count as much as normal flight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sortie.sensors.channels import CHANNELS
from sortie.sensors.features import CN0_FEATURES, FEATURE_NAMES, hand_features

GBM_MAX_ITER = 300
GBM_LEARNING_RATE = 0.1
LOGREG_MAX_ITER = 2000


@dataclass(frozen=True)
class FeatureModel:
    """A fitted scikit-learn model plus the feature columns it uses."""

    name: str
    model: HistGradientBoostingClassifier | Pipeline
    feature_columns: tuple[int, ...]

    def predict_proba(self, windows_full: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(features_for(windows_full, self.feature_columns))


def feature_columns(use_cn0: bool) -> tuple[int, ...]:
    return tuple(i for i, n in enumerate(FEATURE_NAMES) if use_cn0 or n not in CN0_FEATURES)


def features_for(windows_full: np.ndarray, columns: tuple[int, ...]) -> np.ndarray:
    """Hand features from FULL-channel windows (missing C/N0 is simply not used)."""
    if windows_full.shape[-1] != len(CHANNELS):
        raise ValueError("hand features need windows with every channel")
    return hand_features(windows_full)[:, list(columns)]


def fit_gbm(features: np.ndarray, labels: np.ndarray, seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=GBM_MAX_ITER,
        learning_rate=GBM_LEARNING_RATE,
        early_stopping=True,
        random_state=seed,
    )
    return model.fit(features, labels, sample_weight=compute_sample_weight("balanced", labels))


def fit_logreg(features: np.ndarray, labels: np.ndarray) -> Pipeline:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=LOGREG_MAX_ITER, class_weight="balanced"),
    )
    return model.fit(features, labels)


def train_baselines(
    windows_full: np.ndarray, labels: np.ndarray, use_cn0: bool, seed: int
) -> tuple[FeatureModel, FeatureModel]:
    columns = feature_columns(use_cn0)
    features = features_for(windows_full, columns)
    return (
        FeatureModel("gbm", fit_gbm(features, labels, seed), columns),
        FeatureModel("logreg", fit_logreg(features, labels), columns),
    )
