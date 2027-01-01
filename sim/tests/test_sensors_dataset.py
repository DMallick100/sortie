"""Dataset generator: shapes, labels, determinism, mission grouping, CLI."""

import json

import numpy as np
import pytest

from sortie.sensors.channels import CHANNELS
from sortie.sensors.dataset import (
    FLIGHTS_PER_MISSION,
    flight_tasks,
    generate,
    main,
    window_index,
)


def test_window_index_ends_labels_and_attack_fraction():
    labels = np.array([0] * 150 + [2] * 50, dtype=np.int8)
    ends, window_labels, frac = window_index(labels, window=100, stride=50)
    assert list(ends) == [99, 149, 199]
    assert list(window_labels) == [0, 0, 2]
    assert frac.tolist() == pytest.approx([0.0, 0.0, 0.5])


def test_undetermined_samples_count_as_attacker_present_but_keep_their_own_label():
    labels = np.array([0] * 100 + [-1] * 50 + [2] * 50, dtype=np.int8)
    ends, window_labels, frac = window_index(labels, window=100, stride=50)
    assert list(window_labels) == [0, -1, 2]
    assert frac.tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_window_index_validates():
    with pytest.raises(ValueError):
        window_index(np.zeros(10, dtype=np.int8), window=0)


def test_flights_are_grouped_into_missions():
    tasks = flight_tasks(7)
    assert [m for m, _ in tasks] == [0, 0, 0, 1, 1, 1, 2]
    assert FLIGHTS_PER_MISSION == 3
    with pytest.raises(ValueError):
        flight_tasks(0)


def test_generation_is_deterministic_and_independent_of_worker_count():
    serial = generate(4, seed=5, workers=1)
    pooled = generate(4, seed=5, workers=2)
    for a, b in zip(serial, pooled, strict=True):
        assert np.array_equal(a.series, b.series) and repr(a.meta) == repr(b.meta)  # NaN-safe


def test_same_mission_flies_the_same_route():
    a, b, c, d = generate(4, seed=2)
    first_pos = lambda r: r.series[:50, CHANNELS.index("mag_heading_sin")].mean()  # noqa: E731
    assert a.meta.mission_id == b.meta.mission_id == c.meta.mission_id != d.meta.mission_id
    assert abs(first_pos(a) - first_pos(b)) < 0.2  # same first leg heading


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="preset"):
        generate(1, seed=0, preset="nope")


def test_cli_writes_consistent_files(tmp_path, capsys):
    assert main(["--runs", "4", "--out", str(tmp_path), "--seed", "3"]) == 0
    flights = np.load(tmp_path / "flights.npz")
    windows = np.load(tmp_path / "windows.npz")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert flights["series"].shape == (flights["offsets"][-1], len(CHANNELS))
    assert len(flights["labels"]) == flights["offsets"][-1]
    assert meta["flights"] == 4 and meta["missions"] == 2 and meta["channels"] == list(CHANNELS)
    for f, end, label in zip(windows["flight"], windows["end"], windows["label"], strict=True):
        start = flights["offsets"][f]
        assert end < flights["offsets"][f + 1] - start
        assert flights["labels"][start + end] == label
    assert sum(meta["windows_per_class"]) + meta["undetermined_windows"] == len(windows["label"])
    assert '"flights": 4' in capsys.readouterr().out


def test_cli_rejects_non_positive_runs(tmp_path):
    with pytest.raises(SystemExit):
        main(["--runs", "0", "--out", str(tmp_path)])
