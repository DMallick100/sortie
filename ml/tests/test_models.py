"""Baselines and the CNN train on a tiny dataset; the CNN stays under 100k parameters."""

import numpy as np
import torch
from sortie.sensors.channels import CHANNELS
from sortie.sensors.features import CN0_FEATURES

from sortie_ml.baseline import feature_columns, train_baselines
from sortie_ml.cnn import TrainConfig, WindowCNN, build_model, parameter_count, predict_proba, train
from sortie_ml.data import gather, load_dataset, select_windows
from sortie_ml.metrics import macro_f1


def _tiny(tiny_dirs):
    data = load_dataset(tiny_dirs[0])
    ids = select_windows(data, np.arange(data.n_flights), max_windows=600, seed=0)
    return gather(data, ids, CHANNELS), data.win_label[ids].astype(np.int64)


def test_cnn_is_small_and_outputs_class_probabilities():
    model = WindowCNN(22, 3, np.zeros(22), np.ones(22))
    assert parameter_count(model) < 100_000
    probs = predict_proba(
        model, np.random.default_rng(0).normal(size=(4, 100, 22)).astype(np.float32)
    )
    assert probs.shape == (4, 3) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_smoke_train_improves_on_training_data(tiny_dirs):
    x, y = _tiny(tiny_dirs)
    model = build_model(x, 3)
    before = macro_f1(y, predict_proba(model, x).argmax(axis=1))
    model, history = train(
        model, (x, y), (x, y), TrainConfig(epochs=3, batch_size=64), macro_f1, log=lambda _m: None
    )
    after = macro_f1(y, predict_proba(model, x).argmax(axis=1))
    assert len(history) >= 1 and after >= before
    twin_a, twin_b = build_model(x, 3, seed=5), build_model(x, 3, seed=5)
    other = build_model(x, 3, seed=6)
    weights = lambda m: m.head.weight.detach().numpy()  # noqa: E731
    assert np.array_equal(weights(twin_a), weights(twin_b))
    assert not np.array_equal(weights(twin_a), weights(other))
    assert torch.get_num_threads() <= 4


def test_baselines_fit_and_respect_the_cn0_switch(tiny_dirs):
    x, y = _tiny(tiny_dirs)
    gbm, logreg = train_baselines(x, y, use_cn0=False, seed=0)
    assert len(gbm.feature_columns) == len(feature_columns(True)) - len(CN0_FEATURES)
    probs = gbm.predict_proba(x)
    assert probs.shape == (len(x), len(np.unique(y)))
    assert (logreg.predict_proba(x).argmax(axis=1) == y).mean() > 0.5
