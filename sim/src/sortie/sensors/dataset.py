"""Labelled dataset generator: `python -m sortie.sensors.dataset --runs N --out DIR --seed S`.

Each mission (a random route) is flown FLIGHTS_PER_MISSION times with different speed, wind,
sensors and attack, so a train/test split must group by mission_id or the same route leaks
across splits. Output in DIR (all deterministic in --seed and --preset; --workers only
changes speed):

  flights.npz  series [S, C] float32 (all flights back to back), labels [S] int8,
               offsets [F+1] (flight f is series[offsets[f]:offsets[f+1]]), and one array per
               FlightMeta field ([F] each)
  windows.npz  flight [W], end [W] (index of the window's last sample inside its flight),
               label [W] (label at the window end; -1 = undetermined, see scenario.py),
               attack_frac [W] (share of samples with an attacker present)
  meta.json    channels, class names, window settings, preset, seed, counts, timing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from sortie.sensors.channels import CHANNELS
from sortie.sensors.flight import FlightMeta, FlightRecord, simulate_flight
from sortie.sensors.scenario import CLASS_NAMES, PRESETS, ScenarioConfig, sample_route
from sortie.sensors.truth import SENSOR_RATE_HZ

FLIGHTS_PER_MISSION = 3
WINDOW_SAMPLES = 100  # 10 s at 10 Hz
WINDOW_STRIDE = 20  # a new window every 2 s
FORMAT_VERSION = 2


def flight_tasks(runs: int) -> list[tuple[int, int]]:
    """(mission_id, flight_id) for every flight, FLIGHTS_PER_MISSION per mission."""
    if runs <= 0:
        raise ValueError("runs must be positive")
    return [(i // FLIGHTS_PER_MISSION, i) for i in range(runs)]


def generate_one(
    task: tuple[int, int, str, int], transform: Callable | None = None
) -> FlightRecord:
    """Top-level (picklable) so a process pool can run it."""
    mission_id, flight_id, preset, seed = task
    config = PRESETS[preset]
    route_rng = np.random.default_rng(np.random.SeedSequence([seed, mission_id, 0xA11]))
    route = sample_route(route_rng, config, f"m{mission_id}")
    return simulate_flight(route, mission_id, flight_id, config, seed, transform)


def generate(runs: int, seed: int, preset: str = "in", workers: int = 1) -> list[FlightRecord]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    tasks = [(m, f, preset, seed) for m, f in flight_tasks(runs)]
    if workers <= 1:
        return [generate_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(generate_one, tasks, chunksize=16))


def window_index(
    labels: np.ndarray, window: int = WINDOW_SAMPLES, stride: int = WINDOW_STRIDE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(end, label, attack_frac) for every full window of one flight."""
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    ends = np.arange(window - 1, len(labels), stride)
    attack = np.concatenate(([0], np.cumsum(labels != 0)))
    frac = (attack[ends + 1] - attack[ends + 1 - window]) / window
    return ends, labels[ends].astype(np.int8), frac.astype(np.float32)


def save(records: list[FlightRecord], out_dir: Path, info: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r.labels) for r in records])
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    meta_columns = {
        f.name: np.array([getattr(r.meta, f.name) for r in records]) for f in fields(FlightMeta)
    }
    np.savez_compressed(
        out_dir / "flights.npz",
        series=np.concatenate([r.series for r in records]),
        labels=np.concatenate([r.labels for r in records]),
        offsets=offsets,
        **meta_columns,
    )
    windows = [window_index(r.labels) for r in records]
    np.savez_compressed(
        out_dir / "windows.npz",
        flight=np.concatenate([np.full(len(w[0]), i) for i, w in enumerate(windows)]),
        end=np.concatenate([w[0] for w in windows]),
        label=np.concatenate([w[1] for w in windows]),
        attack_frac=np.concatenate([w[2] for w in windows]),
    )
    window_labels = np.concatenate([w[1] for w in windows])
    summary = {
        **info,
        "format_version": FORMAT_VERSION,
        "channels": list(CHANNELS),
        "class_names": list(CLASS_NAMES),
        "rate_hz": SENSOR_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "window_stride": WINDOW_STRIDE,
        "flights": len(records),
        "missions": len(set(meta_columns["mission_id"].tolist())),
        "samples": int(offsets[-1]),
        "flight_hours": float(offsets[-1] / SENSOR_RATE_HZ / 3600),
        "windows_per_class": np.bincount(window_labels[window_labels >= 0], minlength=3).tolist(),
        "undetermined_windows": int((window_labels < 0).sum()),
        "flights_per_attack_class": np.bincount(meta_columns["attack_class"], minlength=3).tolist(),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2))
    return summary


def config_dict(config: ScenarioConfig) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(config).items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, required=True, help="number of flights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="in")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.runs <= 0 or args.workers <= 0:
        parser.error("--runs and --workers must be positive")
    started = time.perf_counter()
    records = generate(args.runs, args.seed, args.preset, args.workers)
    elapsed = time.perf_counter() - started
    info = {
        "preset": args.preset,
        "seed": args.seed,
        "scenario": config_dict(PRESETS[args.preset]),
        "generation_sec": round(elapsed, 1),
    }
    summary = save(records, args.out, info)
    print(json.dumps({k: v for k, v in summary.items() if k != "scenario"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
