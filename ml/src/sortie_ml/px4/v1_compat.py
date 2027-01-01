"""Re-summarize a milestone-1 real-log result file with round 2's uncertainty.

  python -m sortie_ml.px4.v1_compat --v1 real_px4.json --out summary.json

The milestone-1 detectors need the milestone-1 channel layout, so they are run with the
milestone-1 code (git tag / commit of `main` before round 2). That code writes per-segment
alarm counts; this turns them into false alarms per flight-hour with a bootstrap 95 % CI over
logs, the same statistic round 2 reports. One seed only: milestone 1 trained one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sortie_ml.aggregate import PERSISTENCE, false_alarm_summary

V1_MODELS: tuple[str, ...] = ("gbm_px4", "logreg_px4", "cnn_px4")
SECONDS_PER_HOUR = 3600.0


def summarize_v1(result: dict) -> dict:
    flown = [entry for entry in result.get("logs", []) if entry.get("segments")]
    if not flown:
        raise ValueError("the milestone-1 result has no scored log")
    hours = np.array(
        [sum(s["evaluated_sec"] for s in e["segments"]) / SECONDS_PER_HOUR for e in flown]
    )
    keep = hours > 0
    summary = {"logs": int(keep.sum()), "flight_hours": float(hours.sum()), "seeds": 1}
    for name in V1_MODELS:
        alarms = np.array(
            [sum(s[name][f"alarms_p{PERSISTENCE}"] for s in e["segments"]) for e in flown]
        )
        summary[name] = false_alarm_summary(alarms[keep][None, :], hours[keep])
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap CIs for a milestone-1 real-log file")
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        summary = summarize_v1(json.loads(args.v1.read_text()))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"can't summarize {args.v1}: {exc}")
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
