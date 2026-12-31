"""The true flight at the sensor rate, in a flat local north/east/up frame around the launch point.

Built from `sortie.engine.simulate` run at the sensor time step, so the drone's real kinematics
(turn-rate limit, climb rate, wind drift) are exactly the ones the rest of Sortie uses. Velocity
and acceleration come from finite differences of the simulated positions.

Assumption: a flat-Earth (equirectangular) projection around the launch point. Sortie's routes
span a few kilometres, where the projection error is centimetres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sortie.disturbance import Disturbance, Wind
from sortie.domain import Mission, Route
from sortie.engine import simulate
from sortie.geo import EARTH_RADIUS_M
from sortie.sensors.noise import frozen_array
from sortie.vehicle import AIRBORNE_STATUSES, VehicleParams

SENSOR_RATE_HZ = 10.0
SENSOR_DT_SEC = 1.0 / SENSOR_RATE_HZ
GRAVITY_MPS2 = 9.80665
MIN_TRUTH_SAMPLES = 2


@dataclass(frozen=True, eq=False)
class TruthTrack:
    """True state of one drone at every sensor sample. Arrays are read-only, length N."""

    t_sec: np.ndarray
    north_m: np.ndarray
    east_m: np.ndarray
    alt_m: np.ndarray
    vel_n: np.ndarray  # ground velocity, m/s
    vel_e: np.ndarray
    vel_d: np.ndarray  # positive down
    acc_n: np.ndarray  # kinematic acceleration, m/s^2
    acc_e: np.ndarray
    acc_d: np.ndarray
    heading_deg: np.ndarray  # where the nose points (air heading), clockwise from north
    yaw_rate_dps: np.ndarray
    airspeed_mps: np.ndarray
    wind: Wind

    @property
    def n(self) -> int:
        return len(self.t_sec)

    @property
    def duration_sec(self) -> float:
        return float(self.t_sec[-1] - self.t_sec[0])


def fly_truth(route: Route, params: VehicleParams, wind: Wind) -> TruthTrack:
    """Fly one route through `wind` at the sensor rate and return its true track."""
    result = simulate(
        Mission(name=route.asset_id, routes=(route,)),
        params=params,
        dt_sec=SENSOR_DT_SEC,
        disturbance=Disturbance(wind=wind),
    )
    airborne = [f for f in result.frames if f.vehicles[0].status in AIRBORNE_STATUSES]
    if len(airborne) < MIN_TRUTH_SAMPLES:
        raise ValueError(f"{route.asset_id}: flight too short to sample sensors")
    states = [f.vehicles[0] for f in airborne]
    lat = np.array([s.lat_deg for s in states])
    lon = np.array([s.lon_deg for s in states])
    return track_from_samples(
        t_sec=np.array([f.t_sec for f in airborne]),
        lat_deg=lat,
        lon_deg=lon,
        alt_m=np.array([s.alt_m for s in states]),
        heading_deg=np.array([s.heading_deg for s in states]),
        airspeed_mps=np.array([s.speed_mps for s in states]),
        wind=wind,
    )


def track_from_samples(
    t_sec: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    heading_deg: np.ndarray,
    airspeed_mps: np.ndarray,
    wind: Wind,
) -> TruthTrack:
    """Project positions to local metres and differentiate them into velocity and acceleration."""
    if len(t_sec) < MIN_TRUTH_SAMPLES:
        raise ValueError("need at least two samples")
    north, east = to_local_m(lat_deg, lon_deg, float(lat_deg[0]), float(lon_deg[0]))
    vel_n, vel_e = np.gradient(north, t_sec), np.gradient(east, t_sec)
    vel_d = -np.gradient(alt_m, t_sec)
    unwrapped = np.degrees(np.unwrap(np.radians(heading_deg)))
    return TruthTrack(
        t_sec=frozen_array(t_sec - t_sec[0]),
        north_m=frozen_array(north),
        east_m=frozen_array(east),
        alt_m=frozen_array(alt_m),
        vel_n=frozen_array(vel_n),
        vel_e=frozen_array(vel_e),
        vel_d=frozen_array(vel_d),
        acc_n=frozen_array(np.gradient(vel_n, t_sec)),
        acc_e=frozen_array(np.gradient(vel_e, t_sec)),
        acc_d=frozen_array(np.gradient(vel_d, t_sec)),
        heading_deg=frozen_array(np.mod(heading_deg, 360.0)),
        yaw_rate_dps=frozen_array(np.gradient(unwrapped, t_sec)),
        airspeed_mps=frozen_array(airspeed_mps),
        wind=wind,
    )


def to_local_m(
    lat_deg: np.ndarray, lon_deg: np.ndarray, lat0_deg: float, lon0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection: metres north and east of (lat0, lon0)."""
    metres_per_deg = math.radians(1.0) * EARTH_RADIUS_M
    north = (np.asarray(lat_deg) - lat0_deg) * metres_per_deg
    east = (np.asarray(lon_deg) - lon0_deg) * metres_per_deg * math.cos(math.radians(lat0_deg))
    return north, east
