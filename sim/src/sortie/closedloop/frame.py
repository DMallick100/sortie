"""A flat local north/east frame around the launch point (same projection as sensors.truth)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from sortie.geo import EARTH_RADIUS_M

METRES_PER_DEG = math.radians(1.0) * EARTH_RADIUS_M


@dataclass(frozen=True)
class LocalFrame:
    """Equirectangular projection about (lat0, lon0); centimetre-accurate over a few km."""

    lat0_deg: float
    lon0_deg: float

    @property
    def _east_scale(self) -> float:
        return METRES_PER_DEG * math.cos(math.radians(self.lat0_deg))

    def to_local(self, lat_deg: float, lon_deg: float) -> tuple[float, float]:
        """(north_m, east_m) of a latitude/longitude."""
        return (
            (lat_deg - self.lat0_deg) * METRES_PER_DEG,
            (lon_deg - self.lon0_deg) * self._east_scale,
        )

    def to_geo(self, north_m: float, east_m: float) -> tuple[float, float]:
        """(lat_deg, lon_deg) of a local point."""
        return (
            self.lat0_deg + north_m / METRES_PER_DEG,
            self.lon0_deg + east_m / self._east_scale,
        )
