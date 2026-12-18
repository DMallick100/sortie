"""Hand-built missions and aircraft for the deconfliction tests.

Geometry: drone "east" flies due east along 40.0 N from 87.0 W for 4.2 km at 100 m, at the
default 15 m/s, so it passes the point CROSS_M east of its start at about T+CROSS_T_SEC.
"""

from sortie.domain import Mission, Route, Waypoint
from sortie.geo import destination
from sortie.traffic import Aircraft

LAUNCH_SEC = 1_800_000_000.0  # any fixed unix time
START = (40.0, -87.0)
ROUTE_M = 4200.0
CROSS_M = 2100.0
SPEED_MPS = 15.0
CROSS_T_SEC = CROSS_M / SPEED_MPS  # 140 s
ALT_M = 100.0
EAST, NORTH, WEST = 90.0, 0.0, 270.0


def point(east_m: float, north_m: float = 0.0) -> tuple[float, float]:
    lat, lon = destination(*START, EAST, east_m)
    return destination(lat, lon, NORTH, north_m) if north_m else (lat, lon)


def route(asset_id: str, legs: list[tuple[float, float]], alt_m: float = ALT_M, delay: float = 0):
    waypoints = tuple(
        Waypoint(lat_deg=lat, lon_deg=lon, alt_m=alt_m, t_sec=float(i))
        for i, (lat, lon) in enumerate(legs)
    )
    return Route(asset_id=asset_id, waypoints=waypoints, launch_delay_sec=delay)


def east_route(alt_m: float = ALT_M, delay: float = 0) -> Route:
    return route("east", [point(0), point(ROUTE_M)], alt_m, delay)


def north_route(delay: float = 0) -> Route:
    """Crosses `east`'s path at CROSS_M, arriving there at the same moment (with no delay)."""
    return route("north", [point(CROSS_M, -CROSS_M), point(CROSS_M, CROSS_M)], delay=delay)


def mission(*routes: Route) -> Mission:
    return Mission(name="test", routes=routes)


def aircraft(
    lat: float,
    lon: float,
    alt_m: float | None,
    track_deg: float | None,
    speed_mps: float | None,
    *,
    on_ground: bool = False,
    vertical_rate: float | None = 0.0,
    callsign: str | None = "TEST1",
) -> Aircraft:
    return Aircraft(
        icao24="abc123",
        callsign=callsign,
        lat_deg=lat,
        lon_deg=lon,
        alt_m=alt_m,
        ground_speed_mps=speed_mps,
        track_deg=track_deg,
        vertical_rate_mps=vertical_rate,
        on_ground=on_ground,
        position_time_sec=LAUNCH_SEC,
    )


def head_on(alt_m: float = ALT_M, speed_mps: float = 60.0) -> Aircraft:
    """Flies due west down `east`'s path and meets the drone at CROSS_M at T+CROSS_T_SEC."""
    start_east = CROSS_M + speed_mps * CROSS_T_SEC
    return aircraft(*point(start_east), alt_m, WEST, speed_mps)


def crossing(speed_mps: float = 60.0) -> Aircraft:
    """Flies due north across `east`'s path at CROSS_M, right at T+CROSS_T_SEC."""
    return aircraft(*point(CROSS_M, -speed_mps * CROSS_T_SEC), ALT_M, NORTH, speed_mps)
