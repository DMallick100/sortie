"""Sim-vs-real statistic matching: the same per-flight statistics on real logs and sim sets.

  python -m sortie_ml.px4.realism --logs LOG_DIR --sim v1=IN_V1 v2=IN_V2 --out realism.json

Real side: every cruise segment of every log in LOG_DIR. Sim side: the NORMAL flights of each
named dataset (up to MAX_SIM_FLIGHTS). Output: per-segment statistics and, for each source,
the median and 10th-90th percentile across flights (sortie.sensors.realism).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sortie.sensors.channels import CHANNELS, build_channels
from sortie.sensors.realism import MIN_SAMPLES, flight_stats, summarize
from sortie.sensors.scenario import NORMAL

from sortie_ml.px4.real_eval import LOG_ERRORS
from sortie_ml.px4.ulog_map import load_segments

MAX_SIM_FLIGHTS = 400


def real_stats(log_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(log_dir.glob("*.ulg")):
        try:
            segments = load_segments(str(path))
        except LOG_ERRORS:
            continue  # real_eval reports why a log is unusable; here it just has no statistics
        for i, raw in enumerate(segments):
            try:
                stats = flight_stats(build_channels(raw), CHANNELS)
            except ValueError:
                continue  # too short or no valid GNSS: nothing to compare
            rows.append({"log": path.stem, "segment": i, **stats})
    return rows


def sim_stats(directory: Path) -> list[dict]:
    """Statistics of the normal flights of a generated dataset (any format version)."""
    meta = json.loads((directory / "meta.json").read_text())
    flights = np.load(directory / "flights.npz")
    offsets, channels = flights["offsets"], tuple(meta["channels"])
    normal = np.flatnonzero(flights["attack_class"] == NORMAL)[:MAX_SIM_FLIGHTS]
    series = flights["series"]
    rows = []
    for f in normal:
        chunk = series[offsets[f] : offsets[f + 1]]
        if len(chunk) >= MIN_SAMPLES:
            rows.append(flight_stats(chunk, channels))
    return rows


def run(log_dir: Path, sims: dict[str, Path]) -> dict:
    real = real_stats(log_dir)
    if not real:
        raise ValueError(f"no usable cruise segments in {log_dir}")
    strip = ("log", "segment")
    result = {
        "real_segments": real,
        "real": summarize([{k: v for k, v in r.items() if k not in strip} for r in real]),
    }
    for name, directory in sims.items():
        result[f"sim_{name}"] = summarize(sim_stats(directory))
    return result


def parse_sims(pairs: list[str]) -> dict[str, Path]:
    sims = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        if not name or not path:
            raise ValueError(f"--sim expects NAME=DIR, got {pair!r}")
        sims[name] = Path(path)
    return sims


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sim-vs-real statistic matching")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--sim", nargs="*", default=[], help="NAME=DATASET_DIR ...")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.logs, parse_sims(args.sim))
    except ValueError as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(result, indent=2))
    for source in (k for k in result if k != "real_segments"):
        medians = {k: round(v["median"], 2) for k, v in result[source].items()}
        print(source, json.dumps(medians))
    return 0


if __name__ == "__main__":
    sys.exit(main())
