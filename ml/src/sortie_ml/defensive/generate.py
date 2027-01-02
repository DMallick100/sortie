"""Generate the datasets of the defensive run, in the existing dataset format.

  python -m sortie_ml.defensive.generate train   --base IN_DIR --out DATA_DIR
  python -m sortie_ml.defensive.generate heldout --out DATA_DIR

`train` re-flies the TRAIN and VALIDATION missions of the frozen detector's dataset (same
routes, attacks and clean sensor draws) with the "combined" benign faults. It first proves it
can rebuild that dataset: sampled flights re-flown without faults must match bit for bit.
`heldout` flies missions from seeds nothing was trained or calibrated on, once per fault
profile, with the unchanged simulator scenarios.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sortie.sensors.dataset import config_dict, flight_tasks, generate_one, save
from sortie.sensors.flight import FlightRecord
from sortie.sensors.scenario import PRESETS

from sortie_ml.data import Dataset, load_dataset, split_missions
from sortie_ml.defensive.faults import PROFILES, fault_transform

SPLIT_SEED = 0  # the frozen detector's mission split
TRAIN_FAULT_SEED = 1001
HELDOUT_FAULT_SEED = 2002
TRAIN_PROFILE = "combined"
MAX_WORKERS = 3
REBUILD_CHECK_FLIGHTS = 24
FRESH = {
    # name: (preset, simulator seed, flights, fault profiles)
    "fresh_in": ("in", 20270101, 1800, tuple(PROFILES)),
    "fresh_ood": ("ood", 20270102, 900, ("clean", "combined", "severe")),
}


def fly(job: tuple[int, int, str, int, str, int]) -> FlightRecord:
    """(mission, flight, preset, seed, profile, fault seed); top-level so a pool can run it."""
    mission, flight, preset, seed, profile, fault_seed = job
    transform = fault_transform(PROFILES[profile], fault_seed, mission, flight)
    return generate_one((mission, flight, preset, seed), transform=transform)


def build(jobs: list, out: Path, info: dict, workers: int) -> None:
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(fly, jobs, chunksize=16))
    info = {**info, "generation_sec": round(time.perf_counter() - started, 1)}
    summary = save(records, out, info)
    print(
        f"{out.name}: {summary['flights']} flights, {summary['flight_hours']:.1f} h, "
        f"windows {summary['windows_per_class']}, {info['generation_sec']} s",
        flush=True,
    )


def check_rebuild(base: Dataset) -> int:
    """Re-fly sampled flights of `base` without faults and require identical channels."""
    preset, seed = base.meta["preset"], int(base.meta["seed"])
    picks = np.linspace(0, base.n_flights - 1, min(REBUILD_CHECK_FLIGHTS, base.n_flights))
    for f in picks.astype(int):
        mission = int(base.flight_meta["mission_id"][f])
        flight = int(base.flight_meta["flight_id"][f])
        record = fly((mission, flight, preset, seed, "clean", 0))
        series, labels = base.flight(int(f))
        if not (np.array_equal(record.series, series) and np.array_equal(record.labels, labels)):
            raise RuntimeError(f"flight {flight} does not rebuild bit for bit; stop")
    return len(picks)


def info_for(preset: str, seed: int, profile: str, fault_seed: int) -> dict:
    return {
        "preset": preset,
        "seed": seed,
        "scenario": config_dict(PRESETS[preset]),
        "fault_profile": profile,
        "fault_seed": fault_seed,
    }


def generate_train(base_dir: Path, out: Path, workers: int) -> None:
    base = load_dataset(base_dir)
    print(f"rebuild check: {check_rebuild(base)} flights identical", flush=True)
    missions = base.flight_meta["mission_id"]
    splits = split_missions(missions, SPLIT_SEED)
    wanted = set(missions[np.concatenate((splits["train"], splits["val"]))].tolist())
    preset, seed = base.meta["preset"], int(base.meta["seed"])
    jobs = [
        (int(m), int(f), preset, seed, TRAIN_PROFILE, TRAIN_FAULT_SEED)
        for m, f in zip(missions, base.flight_meta["flight_id"], strict=True)
        if int(m) in wanted
    ]
    info = info_for(preset, seed, TRAIN_PROFILE, TRAIN_FAULT_SEED)
    build(jobs, out / "train_faulted", info, workers)


def generate_heldout(out: Path, workers: int, flights: dict[str, int] | None = None) -> None:
    for name, (preset, seed, runs, profiles) in FRESH.items():
        for profile in profiles:
            runs_here = (flights or {}).get(name, runs)
            jobs = [
                (m, f, preset, seed, profile, HELDOUT_FAULT_SEED)
                for m, f in flight_tasks(runs_here)
            ]
            info = info_for(preset, seed, profile, HELDOUT_FAULT_SEED)
            build(jobs, out / f"{name}_{profile}", info, workers)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Datasets for the defensive detector run")
    parser.add_argument("stage", choices=("train", "heldout"))
    parser.add_argument("--base", type=Path, help="the frozen detector's dataset (train stage)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)
    if not 0 < args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be 1..{MAX_WORKERS}")
    if args.stage == "heldout":
        generate_heldout(args.out, args.workers)
    elif args.base is None:
        parser.error("the train stage needs --base")
    else:
        generate_train(args.base, args.out, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
