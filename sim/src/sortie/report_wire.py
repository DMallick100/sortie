"""BatchReport -> camelCase dict for POST /api/analyze.

Pure: reads frozen types, returns new dicts ready for JSON.
"""

from __future__ import annotations

from typing import Any

from sortie.montecarlo import BatchReport, DroneRate, FailurePoint

Json = dict[str, Any]


def report_to_dict(report: BatchReport, preset: str) -> Json:
    return {
        "preset": preset,
        "runs": report.runs,
        "seed": report.seed,
        "successes": report.successes,
        "successRate": report.success_rate,
        "ci95": {"low": report.ci_low, "high": report.ci_high},
        "perDrone": [_drone_rate(d) for d in report.per_drone],
        "causeCounts": [{"cause": str(cause), "count": n} for cause, n in report.cause_counts],
        "failurePoints": [_failure_point(p) for p in report.failure_points],
        "meanFlightTimeSec": report.mean_flight_time_sec,
        "runtimeSec": report.runtime_sec,
    }


def _drone_rate(rate: DroneRate) -> Json:
    return {
        "assetId": rate.asset_id,
        "completedRuns": rate.completed_runs,
        "completionRate": rate.completion_rate,
    }


def _failure_point(point: FailurePoint) -> Json:
    return {
        "cause": str(point.cause),
        "assetId": point.asset_id,
        "latDeg": point.lat_deg,
        "lonDeg": point.lon_deg,
        "tSec": point.t_sec,
    }
