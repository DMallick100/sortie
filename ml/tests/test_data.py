"""Loading, mission split (no leakage), window selection and gathering."""

import json

import numpy as np
import pytest

from sortie_ml.data import (
    CHANNEL_SETS,
    MIN_ATTACK_FRAC,
    channel_columns,
    clean_window_mask,
    gather,
    load_dataset,
    select_windows,
    sliding_windows,
    split_missions,
)


def test_split_is_by_mission_with_no_leakage():
    missions = np.repeat(np.arange(40), 3)
    splits = split_missions(missions, seed=0)
    seen = [set(missions[idx]) for idx in splits.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(seen) for b in seen[i + 1 :])
    assert sum(len(idx) for idx in splits.values()) == len(missions)
    assert len(splits["train"]) > len(splits["test"]) > 0


def test_split_is_deterministic_by_seed():
    missions = np.repeat(np.arange(20), 3)
    a, b = split_missions(missions, 4), split_missions(missions, 4)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_clean_mask_drops_transition_windows():
    labels = np.array([0, 0, 1, 1, 2])
    frac = np.array([0.0, 0.1, MIN_ATTACK_FRAC - 0.01, 0.5, 1.0], dtype=np.float32)
    assert clean_window_mask(labels, frac).tolist() == [True, False, False, True, True]


def test_gather_matches_the_flight_series(tiny_dirs):
    data = load_dataset(tiny_dirs[0])
    ids = select_windows(data, np.arange(data.n_flights), max_windows=5, seed=1)
    windows = gather(data, ids, tuple(data.meta["channels"]))
    series, labels = data.flight(int(data.win_flight[ids[0]]))
    end = int(data.win_end[ids[0]])
    assert np.array_equal(windows[0], series[end - 99 : end + 1])
    assert labels[end] == data.win_label[ids[0]]
    px4 = gather(data, ids, CHANNEL_SETS["px4"])
    assert px4.shape[-1] == len(CHANNEL_SETS["full"]) - 4


def test_model_inputs_exclude_absolute_satellite_count_hdop_and_px4_has_no_cn0():
    for channels in CHANNEL_SETS.values():
        assert "gnss_num_sats" not in channels and "gnss_hdop" not in channels
        assert {"gnss_valid", "gnss_sats_ratio", "gnss_hdop_ratio"} <= set(channels)
    assert not any("cn0" in c for c in CHANNEL_SETS["px4"])
    assert "gnss_cn0_gap" in CHANNEL_SETS["full"]


def test_load_rejects_missing_or_mismatched_data(tmp_path, tiny_dirs):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path)
    meta = json.loads((tiny_dirs[0] / "meta.json").read_text())
    (tmp_path / "meta.json").write_text(json.dumps({**meta, "channels": ["x"]}))
    with pytest.raises(ValueError, match="regenerate"):
        load_dataset(tmp_path)


def test_channel_columns_and_sliding_windows():
    with pytest.raises(ValueError):
        channel_columns(("nope",))
    series = np.arange(250, dtype=np.float32)[:, None]
    ends, windows = sliding_windows(series, 100, 10)
    assert ends[0] == 99 and windows[0, -1, 0] == 99 and windows[-1, -1, 0] == ends[-1]
    empty_ends, empty = sliding_windows(series[:50], 100, 10)
    assert len(empty_ends) == 0 and empty.shape == (0, 100, 1)
