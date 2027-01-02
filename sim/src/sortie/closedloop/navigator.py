"""The drone's own position estimate: GNSS when trusted, dead reckoning otherwise.

GNSS mode: the estimate IS the reported GNSS position (so a spoofer moves it), and the wind
is learned as a running average (NAV_WIND_TAU_SEC) of GNSS velocity minus air velocity.
Whenever GNSS is not valid (jammed, glitching) the navigator coasts on dead reckoning by
itself, as any autopilot does.

Dead-reckoning mode: GNSS is ignored. The estimate moves with airspeed along the compass
heading plus the last wind estimate, which is frozen. It drifts, and with Round 2's air-data
errors it drifts fast (a few m/s): the "wind" average also hides the pitot scale error and
the compass bias, which point a different way after every turn; the real wind shifts; the
compass wanders. It starts from wherever the estimate was when the mode was chosen, so
switching late keeps the offset (and the false "wind") a spoofer had already put in.

Deliberately simple: no pitot/compass calibration states and no inertial mechanisation. A
better navigator would make dead reckoning a stronger response than it is here.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import NamedTuple

from sortie.closedloop.air_tick import AirSample
from sortie.closedloop.gnss_tick import GnssFix
from sortie.sensors.truth import SENSOR_DT_SEC

NAV_WIND_TAU_SEC = 20.0
NAV_WIND_ALPHA = min(1.0, SENSOR_DT_SEC / NAV_WIND_TAU_SEC)


class NavMode(StrEnum):
    GNSS = "gnss"
    DEAD_RECKONING = "dead_reckoning"


class NavState(NamedTuple):
    north_m: float
    east_m: float
    wind_n: float = 0.0
    wind_e: float = 0.0
    wind_started: bool = False
    coast_ticks: int = 0  # ticks since the estimate last came from GNSS
    air_path_n: float = 0.0  # all-flight integral of air velocity + wind estimate
    air_path_e: float = 0.0


def advance_nav(
    nav: NavState, mode: NavMode, gnss_valid: bool, fix: GnssFix, air: AirSample
) -> NavState:
    """One tick of the navigator. Returns a NEW estimate."""
    heading = math.radians(air.mag_heading_deg)
    air_n = air.airspeed_mps * math.cos(heading)
    air_e = air.airspeed_mps * math.sin(heading)
    step_n = (air_n + nav.wind_n) * SENSOR_DT_SEC
    step_e = (air_e + nav.wind_e) * SENSOR_DT_SEC
    path_n, path_e = nav.air_path_n + step_n, nav.air_path_e + step_e
    if mode is not NavMode.GNSS or not gnss_valid:
        return nav._replace(
            north_m=nav.north_m + step_n,
            east_m=nav.east_m + step_e,
            coast_ticks=nav.coast_ticks + 1,
            air_path_n=path_n,
            air_path_e=path_e,
        )
    obs_n, obs_e = fix.vel_n - air_n, fix.vel_e - air_e
    wind_n, wind_e = (nav.wind_n, nav.wind_e) if nav.wind_started else (obs_n, obs_e)
    return NavState(
        north_m=fix.pos_n,
        east_m=fix.pos_e,
        wind_n=wind_n + NAV_WIND_ALPHA * (obs_n - wind_n),
        wind_e=wind_e + NAV_WIND_ALPHA * (obs_e - wind_e),
        wind_started=True,
        coast_ticks=0,
        air_path_n=path_n,
        air_path_e=path_e,
    )
