"""Map a PX4 ULog into the detector's RawSensors at 10 Hz.

Topic mapping (and what is lost):
- sensor_combined (body accel + gyro, ~100-250 Hz) -> box-averaged into 0.1 s bins, rotated to
  the level NED frame with vehicle_attitude (the sim does the same rotation implicitly).
- vehicle_attitude yaw -> "magnetometer heading". LOSSY: this is the EKF's fused yaw, which
  already uses GNSS, not a raw magnetometer heading.
- sensor_gps / vehicle_gps_position -> fix (fix_type >= 3), satellites_used, hdop, position,
  velocity, interpolated from 5-10 Hz onto the 10 Hz grid. LOSSY: no per-satellite C/N0 in a
  stock log, so the C/N0 channels are zero and only the "px4" models (no C/N0) apply.
  Receiver garbage (HDOP 99.99, latitude 0, ...) is passed through untouched: build_channels
  decides validity, the same way for real and simulated receivers.
- vehicle_air_data.baro_alt_meter -> barometric altitude.
- airspeed_validated.true_airspeed_m_s (or airspeed.true_airspeed_m_s) -> airspeed.
Only cruising segments are kept (airspeed >= 10 m/s for at least 60 s), because Sortie's sim
has no take-off, landing or hand-launch.
"""

from __future__ import annotations

import numpy as np
from pyulog import ULog
from sortie.sensors.channels import RawSensors
from sortie.sensors.truth import SENSOR_DT_SEC, to_local_m

US_PER_SEC = 1e6
MIN_AIRSPEED_MPS = 10.0
MIN_SEGMENT_SEC = 60.0
GPS_FIX_3D = 3
GPS_TOPICS = ("sensor_gps", "vehicle_gps_position")
AIRSPEED_TOPICS = ("airspeed_validated", "airspeed")
TOPICS = ("sensor_combined", "vehicle_attitude", "vehicle_air_data", *GPS_TOPICS, *AIRSPEED_TOPICS)


class MappingError(ValueError):
    """The log lacks a topic the detector needs."""


def load_segments(path: str) -> list[RawSensors]:
    ulog = ULog(path, message_name_filter_list=list(TOPICS))
    topics = {d.name: d.data for d in ulog.data_list if d.multi_id == 0}
    gps = _first(topics, GPS_TOPICS)
    air = _first(topics, AIRSPEED_TOPICS)
    for need in ("sensor_combined", "vehicle_attitude", "vehicle_air_data"):
        if need not in topics:
            raise MappingError(f"log has no {need}")
    t0 = max(topics[n]["timestamp"][0] for n in ("sensor_combined", "vehicle_attitude"))
    t1 = min(topics[n]["timestamp"][-1] for n in ("sensor_combined", "vehicle_attitude"))
    grid = np.arange(t0, t1, SENSOR_DT_SEC * US_PER_SEC)
    airspeed = _interp(air, _airspeed_field(air), grid)
    return [_segment(topics, gps, air, grid[mask]) for mask in _cruise_masks(airspeed)]


def _first(topics: dict, names: tuple[str, ...]) -> dict:
    for name in names:
        if name in topics:
            return topics[name]
    raise MappingError(f"log has none of {names}")


def _airspeed_field(air: dict) -> str:
    for field in ("true_airspeed_m_s", "indicated_airspeed_m_s"):
        if field in air:
            return field
    raise MappingError("airspeed topic has no airspeed field")


def _cruise_masks(airspeed: np.ndarray) -> list[np.ndarray]:
    """Boolean grid masks, one per contiguous stretch above MIN_AIRSPEED for >= MIN_SEGMENT."""
    fast = airspeed >= MIN_AIRSPEED_MPS
    edges = np.flatnonzero(np.diff(np.concatenate(([0], fast.astype(int), [0]))))
    masks = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if (stop - start) * SENSOR_DT_SEC >= MIN_SEGMENT_SEC:
            mask = np.zeros(len(airspeed), dtype=bool)
            mask[start:stop] = True
            masks.append(mask)
    return masks


def _segment(topics: dict, gps: dict, air: dict, grid: np.ndarray) -> RawSensors:
    att = topics["vehicle_attitude"]
    quat = np.stack([_interp(att, f"q[{i}]", grid) for i in range(4)], axis=1)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    rot = _rotation(quat)
    imu = topics["sensor_combined"]
    acc = _bin_mean(imu, [f"accelerometer_m_s2[{i}]" for i in range(3)], grid)
    gyro = _bin_mean(imu, [f"gyro_rad[{i}]" for i in range(3)], grid)
    acc_ned = np.einsum("kij,kj->ki", rot, acc)
    yaw_rate = np.degrees(np.einsum("kij,kj->ki", rot, gyro)[:, 2])
    lat, lon, alt = _gps_position(gps, grid)
    north, east = to_local_m(lat, lon, float(lat[0]), float(lon[0]))
    fix = _hold(gps, "fix_type", grid) >= GPS_FIX_3D
    return RawSensors(
        dt_sec=SENSOR_DT_SEC,
        fix=fix,
        num_sats=_hold(gps, "satellites_used", grid),
        cn0_mean=np.zeros(len(grid)),
        cn0_std=np.zeros(len(grid)),
        cn0_gap=np.zeros(len(grid)),
        hdop=_hold(gps, "hdop", grid),
        pos_n=north,
        pos_e=east,
        alt_gnss=alt,
        vel_n=_interp(gps, "vel_n_m_s", grid),
        vel_e=_interp(gps, "vel_e_m_s", grid),
        acc_n=acc_ned[:, 0],
        acc_e=acc_ned[:, 1],
        acc_d=acc_ned[:, 2],
        yaw_rate_dps=yaw_rate,
        mag_heading_deg=np.degrees(_yaw(quat)) % 360.0,
        baro_alt=_interp(topics["vehicle_air_data"], "baro_alt_meter", grid),
        airspeed=_interp(air, _airspeed_field(air), grid),
    )


def _gps_position(gps: dict, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "latitude_deg" in gps:
        lat, lon = _interp(gps, "latitude_deg", grid), _interp(gps, "longitude_deg", grid)
        return lat, lon, _interp(gps, "altitude_msl_m", grid)
    lat, lon = _interp(gps, "lat", grid) * 1e-7, _interp(gps, "lon", grid) * 1e-7
    return lat, lon, _interp(gps, "alt", grid) * 1e-3


def _interp(topic: dict, field: str, grid: np.ndarray) -> np.ndarray:
    if field not in topic:
        raise MappingError(f"missing field {field}")
    return np.interp(grid, topic["timestamp"], np.asarray(topic[field], dtype=float))


def _hold(topic: dict, field: str, grid: np.ndarray) -> np.ndarray:
    """Last reported value at or before each grid time (for counts and flags)."""
    if field not in topic:
        raise MappingError(f"missing field {field}")
    idx = np.clip(np.searchsorted(topic["timestamp"], grid, side="right") - 1, 0, None)
    return np.asarray(topic[field], dtype=float)[idx]


def _bin_mean(topic: dict, fields: list[str], grid: np.ndarray) -> np.ndarray:
    """Average high-rate samples into the 0.1 s bin ending at each grid time."""
    t = topic["timestamp"]
    step = SENSOR_DT_SEC * US_PER_SEC
    bins = np.floor((t - (grid[0] - step)) / step).astype(int)
    keep = (bins >= 0) & (bins < len(grid))
    counts = np.bincount(bins[keep], minlength=len(grid))
    out = np.zeros((len(grid), len(fields)))
    for j, field in enumerate(fields):
        sums = np.bincount(bins[keep], weights=np.asarray(topic[field])[keep], minlength=len(grid))
        out[:, j] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    for j in range(len(fields)):  # empty bins (logging dropouts): carry the neighbour value
        good = ~np.isnan(out[:, j])
        out[:, j] = np.interp(np.arange(len(grid)), np.flatnonzero(good), out[good, j])
    return out


def _rotation(q: np.ndarray) -> np.ndarray:
    """[K, 3, 3] body-to-NED rotation matrices from PX4 quaternions (w, x, y, z)."""
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def _yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
