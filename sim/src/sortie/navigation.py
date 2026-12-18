"""Where a drone really goes (wind) and where it THINKS it is (GPS fix or dead reckoning)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from sortie.disturbance import StepEnv, Wind
from sortie.geo import destination


@dataclass(frozen=True)
class DeadReckoning:
    """The drone's own position estimate while GPS is out.

    It starts at the last GPS fix and moves at airspeed along the heading the drone believes
    it has. Two things make it drift from the truth: the wind (the drone can't measure it
    without GPS) and a heading error that grows as a random walk (gyro/compass drift).
    """

    lat_deg: float
    lon_deg: float
    heading_error_deg: float = 0.0


def update_fix(
    nav: DeadReckoning | None, env: StepEnv, lat_deg: float, lon_deg: float
) -> DeadReckoning | None:
    """GPS ok: no estimate needed (None). GPS out: start or continue dead reckoning."""
    if env.gps_ok:
        return None
    current = nav or DeadReckoning(lat_deg, lon_deg)
    return replace(current, heading_error_deg=current.heading_error_deg + env.heading_noise_deg)


def advance_estimate(
    nav: DeadReckoning, heading_deg: float, air_distance_m: float
) -> DeadReckoning:
    """Move the estimate the way the drone believes it flew: airspeed, believed heading, no wind."""
    lat, lon = destination(nav.lat_deg, nav.lon_deg, heading_deg, air_distance_m)
    return replace(nav, lat_deg=lat, lon_deg=lon)


def fly_over_ground(
    lat_deg: float,
    lon_deg: float,
    heading_deg: float,
    air_distance_m: float,
    wind: Wind,
    dt_sec: float,
) -> tuple[float, float, float]:
    """Ground track = air velocity + wind. Returns (lat, lon, ground distance covered).

    A headwind shortens the ground distance per step, so a leg takes longer and burns more
    battery per kilometre; a tailwind does the opposite. Calm air takes the exact old path.
    """
    if wind.is_calm:
        lat, lon = destination(lat_deg, lon_deg, heading_deg, air_distance_m)
        return lat, lon, air_distance_m
    heading = math.radians(heading_deg)
    north = air_distance_m * math.cos(heading) + wind.north_mps * dt_sec
    east = air_distance_m * math.sin(heading) + wind.east_mps * dt_sec
    ground_m = math.hypot(north, east)
    course_deg = math.degrees(math.atan2(east, north)) % 360
    lat, lon = destination(lat_deg, lon_deg, course_deg, ground_m)
    return lat, lon, ground_m
