"""The observation: only things a real drone could know.

Sensor-derived checks (the detector's own hand features over the last 10 s), the detector's
probabilities and alarm, the navigator's estimate relative to the KNOWN mission plan (route
and keep-out zones), battery, time, and what the drone is currently doing. Nothing here
reads the true position or the attacker's state: `build_observation` is not given them.
C/N0 is left out on purpose, to match `gbm_px4` (stock PX4 logs carry no per-satellite C/N0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sortie.closedloop.world import TICKS_PER_SECOND
from sortie.sensors.scenario import JAMMED, SPOOFED

from sortie_ml.response.actions import ACTION_NAMES, N_ACTIONS
from sortie_ml.response.detector import FEATURE_INDEX, Detection
from sortie_ml.response.geometry import MissionGeometry, leg_offsets, nearest_zone, remaining_m

OBS_LIMIT = 10.0
# (hand feature, divisor) pairs copied from the detector's feature vector
FEATURE_SCALES: tuple[tuple[str, float], ...] = (
    ("valid_frac", 1.0),
    ("sats_ratio_avg", 1.0),
    ("sats_ratio_min", 1.0),
    ("hdop_ratio_avg", 8.0),
    ("vel_resid_avg", 5.0),
    ("vel_resid_max", 5.0),
    ("vel_resid_end", 5.0),
    ("imu_accel_resid", 2.0),
    ("imu_vel_resid_window", 5.0),
    ("pos_vel_resid", 2.0),
    ("wind_est_change", 5.0),
    ("alt_vs_baro", 10.0),
)
ALARM_MEMORY_SEC = 60.0
COAST_SCALE_SEC = 120.0
GNSS_GAP_SCALE_M = 100.0
DIVERGENCE_SCALE_M = 50.0
CROSS_TRACK_SCALE_M = 100.0
LEG_SCALE_M = 1000.0
ZONE_SCALE_M = 500.0
NO_ZONE_CLEARANCE = 2.0
OBS_NAMES: tuple[str, ...] = (
    "gnss_valid_now",
    *(name for name, _ in FEATURE_SCALES),
    "p_jammed",
    "p_spoofed",
    "alarm_jammed",
    "alarm_spoofed",
    "since_alarm",
    "coast_time",
    "gnss_vs_estimate",
    "gnss_vs_air_30s",
    "est_cross_track",
    "est_to_waypoint",
    "est_route_done",
    "est_zone_clearance",
    "zone_bearing_sin",
    "zone_bearing_cos",
    "battery",
    "battery_margin",
    "elapsed",
    "returning",
    *(f"doing_{name}" for name in ACTION_NAMES),
)
OBS_SIZE = len(OBS_NAMES)


@dataclass(frozen=True)
class Knowledge:
    """Everything the drone knows at one decision step (no truth)."""

    gnss_valid: bool
    detection: Detection
    sec_since_alarm: float | None  # None: no alarm yet this flight
    coast_ticks: int
    estimate: tuple[float, float]  # navigator position, local metres
    gnss_position: tuple[float, float] | None  # None while GNSS is not valid
    divergence_30s_m: float
    compass_deg: float
    next_wp: int
    battery_frac: float
    elapsed_sec: float
    nominal_duration_sec: float
    endurance_sec: float
    cruise_speed_mps: float
    returning: bool
    last_action: int


def build_observation(know: Knowledge, geometry: MissionGeometry) -> np.ndarray:
    features = know.detection.features
    cross, to_go = leg_offsets(geometry, know.estimate, know.next_wp)
    remaining = remaining_m(geometry, know.estimate, know.next_wp)
    needed = remaining / max(know.cruise_speed_mps, 1.0) / max(know.endurance_sec, 1.0)
    alarm = know.detection.alarm
    since = ALARM_MEMORY_SEC if know.sec_since_alarm is None else know.sec_since_alarm
    gap = 0.0
    if know.gnss_position is not None:
        gap = math.hypot(
            know.gnss_position[0] - know.estimate[0], know.gnss_position[1] - know.estimate[1]
        )
    values = [
        1.0 if know.gnss_valid else 0.0,
        *(float(features[FEATURE_INDEX[name]]) / scale for name, scale in FEATURE_SCALES),
        float(know.detection.probs[JAMMED]),
        float(know.detection.probs[SPOOFED]),
        1.0 if alarm == JAMMED else 0.0,
        1.0 if alarm == SPOOFED else 0.0,
        min(since, ALARM_MEMORY_SEC) / ALARM_MEMORY_SEC,
        know.coast_ticks / TICKS_PER_SECOND / COAST_SCALE_SEC,
        gap / GNSS_GAP_SCALE_M,
        know.divergence_30s_m / DIVERGENCE_SCALE_M,
        cross / CROSS_TRACK_SCALE_M,
        to_go / LEG_SCALE_M,
        1.0 - remaining / max(geometry.route_length_m, 1.0),
        *_zone_terms(know, geometry),
        know.battery_frac,
        know.battery_frac - needed,
        know.elapsed_sec / max(know.nominal_duration_sec, 1.0),
        1.0 if know.returning else 0.0,
        *(1.0 if know.last_action == a else 0.0 for a in range(N_ACTIONS)),
    ]
    return np.clip(np.asarray(values, dtype=np.float32), -OBS_LIMIT, OBS_LIMIT)


def _zone_terms(know: Knowledge, geometry: MissionGeometry) -> tuple[float, float, float]:
    """Estimated clearance to the nearest zone and where it lies relative to the nose."""
    zone = nearest_zone(geometry, know.estimate)
    if zone is None:
        return NO_ZONE_CLEARANCE, 0.0, 0.0
    clearance, bearing = zone
    relative = math.radians(bearing - know.compass_deg)
    return clearance / ZONE_SCALE_M, math.sin(relative), math.cos(relative)
