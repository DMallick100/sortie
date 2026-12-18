"""Keep-out zone checks: is a drone inside a zone's polygon AND inside its altitude band?"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sortie.domain import KeepOutZone
from sortie.engine import Frame


@dataclass(frozen=True)
class ZoneViolation:
    """The first moment one drone entered one keep-out zone."""

    asset_id: str
    zone_id: str
    t_sec: float
    lat_deg: float
    lon_deg: float
    alt_m: float


def point_in_polygon(lat: float, lon: float, polygon: tuple[tuple[float, float], ...]) -> bool:
    """Ray casting: shoot a ray from the point due east and count how many edges it crosses.

    An odd count means the point is inside. Treats lat/lon as flat x/y, which is accurate for
    zones a few kilometres across (not for zones spanning the poles or the 180th meridian).
    Points exactly on an edge may fall either way.
    """
    inside = False
    count = len(polygon)
    for i in range(count):
        lat_a, lon_a = polygon[i]
        lat_b, lon_b = polygon[(i + 1) % count]  # wraps, so the ring needn't repeat its start
        straddles = (lat_a > lat) != (lat_b > lat)
        if straddles:
            # Longitude where this edge crosses the point's latitude.
            crossing_lon = lon_a + (lat - lat_a) * (lon_b - lon_a) / (lat_b - lat_a)
            if lon < crossing_lon:
                inside = not inside
    return inside


def in_zone(lat: float, lon: float, alt_m: float, zone: KeepOutZone) -> bool:
    """Inside the polygon and between the zone's floor and ceiling (inclusive)."""
    return zone.floor_m <= alt_m <= zone.ceiling_m and point_in_polygon(lat, lon, zone.polygon)


def find_violations(
    frames: Iterable[Frame], zones: tuple[KeepOutZone, ...]
) -> tuple[ZoneViolation, ...]:
    """Every (drone, zone) pair that ever overlapped, with where and when it first happened."""
    first_entries: dict[tuple[str, str], ZoneViolation] = {}
    for frame in frames:
        for vehicle in frame.vehicles:
            for zone in zones:
                key = (vehicle.asset_id, zone.zone_id)
                if key in first_entries:
                    continue
                if in_zone(vehicle.lat_deg, vehicle.lon_deg, vehicle.alt_m, zone):
                    first_entries[key] = ZoneViolation(
                        asset_id=vehicle.asset_id,
                        zone_id=zone.zone_id,
                        t_sec=frame.t_sec,
                        lat_deg=vehicle.lat_deg,
                        lon_deg=vehicle.lon_deg,
                        alt_m=vehicle.alt_m,
                    )
    return tuple(first_entries.values())
