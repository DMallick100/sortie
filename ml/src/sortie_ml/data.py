"""Load a generated dataset, split it by mission, and cut windows out of the flights.

Splitting is by mission_id: every mission (route) is flown several times, so splitting by
flight or by window would put the same route in train and test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sortie.sensors.channels import CHANNELS, CN0_CHANNELS, DIAGNOSTIC_CHANNELS

SPLIT_FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}
# Training/scoring skip windows that straddle a transition: an attack label with under 20 % of
# the window under attack, a normal label with any attack sample in it, or an undetermined
# label (a spoofer present that has not yet pulled the position past the alert limit).
MIN_ATTACK_FRAC = 0.2
# Model inputs never include the absolute satellite count or HDOP (DIAGNOSTIC_CHANNELS): those
# identify the receiver class, and the ratio channels carry what matters about them.
MODEL_CHANNELS: tuple[str, ...] = tuple(c for c in CHANNELS if c not in DIAGNOSTIC_CHANNELS)
CHANNEL_SETS: dict[str, tuple[str, ...]] = {
    "full": MODEL_CHANNELS,
    # what a stock PX4 log has: no per-satellite C/N0
    "px4": tuple(c for c in MODEL_CHANNELS if c not in CN0_CHANNELS),
}


@dataclass(frozen=True, eq=False)
class Dataset:
    series: np.ndarray  # [S, C] float32
    labels: np.ndarray  # [S] int8
    offsets: np.ndarray  # [F + 1]
    flight_meta: dict[str, np.ndarray]  # FlightMeta columns, [F] each
    win_flight: np.ndarray  # [W]
    win_end: np.ndarray  # [W] index inside the flight
    win_label: np.ndarray  # [W]
    win_attack_frac: np.ndarray  # [W]
    meta: dict

    @property
    def n_flights(self) -> int:
        return len(self.offsets) - 1

    @property
    def window(self) -> int:
        return int(self.meta["window_samples"])

    def flight(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        start, stop = self.offsets[f], self.offsets[f + 1]
        return self.series[start:stop], self.labels[start:stop]


def load_dataset(directory: Path) -> Dataset:
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{directory} has no meta.json; generate it with sortie.sensors")
    meta = json.loads(meta_path.read_text())
    if tuple(meta["channels"]) != CHANNELS:
        raise ValueError("dataset channels don't match this code version; regenerate it")
    flights = np.load(directory / "flights.npz")
    windows = np.load(directory / "windows.npz")
    reserved = {"series", "labels", "offsets"}
    return Dataset(
        series=flights["series"],
        labels=flights["labels"],
        offsets=flights["offsets"],
        flight_meta={k: flights[k] for k in flights.files if k not in reserved},
        win_flight=windows["flight"],
        win_end=windows["end"],
        win_label=windows["label"],
        win_attack_frac=windows["attack_frac"],
        meta=meta,
    )


def split_missions(mission_ids: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Flight indices per split; every flight of a mission lands in the same split."""
    missions = np.unique(mission_ids)
    order = np.random.default_rng(seed).permutation(missions)
    n_train = int(round(len(order) * SPLIT_FRACTIONS["train"]))
    n_val = int(round(len(order) * SPLIT_FRACTIONS["val"]))
    groups = {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }
    return {name: np.flatnonzero(np.isin(mission_ids, ids)) for name, ids in groups.items()}


def clean_window_mask(labels: np.ndarray, attack_frac: np.ndarray) -> np.ndarray:
    """True for windows that are clearly one class (see MIN_ATTACK_FRAC)."""
    attack_ok = (labels > 0) & (attack_frac >= MIN_ATTACK_FRAC)
    normal_ok = (labels == 0) & (attack_frac == 0)
    return attack_ok | normal_ok


def select_windows(
    data: Dataset,
    flights: np.ndarray,
    max_windows: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Indices of clean windows belonging to `flights`, optionally a random subset."""
    chosen = np.isin(data.win_flight, flights) & clean_window_mask(
        data.win_label, data.win_attack_frac
    )
    picked = np.flatnonzero(chosen)
    if max_windows is not None and len(picked) > max_windows:
        rng = np.random.default_rng(seed)
        picked = np.sort(rng.choice(picked, max_windows, replace=False))
    return picked


def gather(data: Dataset, window_ids: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
    """[W, T, len(channels)] float32 windows for the given window indices."""
    columns = channel_columns(channels)
    starts = data.offsets[data.win_flight[window_ids]] + data.win_end[window_ids] - data.window + 1
    rows = starts[:, None] + np.arange(data.window)[None, :]
    return data.series[rows][:, :, columns]


def channel_columns(channels: tuple[str, ...]) -> np.ndarray:
    unknown = set(channels) - set(CHANNELS)
    if unknown:
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    return np.array([CHANNELS.index(c) for c in channels])


def sliding_windows(series: np.ndarray, window: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """(ends, [K, window, C] windows) for streaming evaluation of one flight."""
    if len(series) < window:
        return np.zeros(0, dtype=int), np.zeros((0, window, series.shape[1]), np.float32)
    ends = np.arange(window - 1, len(series), stride)
    rows = ends[:, None] - window + 1 + np.arange(window)[None, :]
    return ends, series[rows]
