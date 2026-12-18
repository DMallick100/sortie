"""Route a drone around a keep-out zone by inserting waypoints at the corners of a safety box.

Geometry happens on a flat local map (meters east/north of the zone's center), which is accurate
for zones a few kilometres across. The safety box is the zone's bounding box grown by `margin_m`
on every side. For each route leg that passes over the zone, we try going round the box via
1, 2, or 3 neighbouring corners, clockwise or counter-clockwise, keep the paths that never cut
through the box, and pick the shortest. The caller re-simulates to confirm it really clears.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

from sortie.domain import KeepOutZone, Route, Waypoint
from sortie.geo import EARTH_RADIUS_M, haversine_m
from sortie.zones import point_in_polygon

METERS_PER_DEG = math.pi * EARTH_RADIUS_M / 180
CORNER_COUNT = 4
MAX_CORNERS_PER_DETOUR = 3
# A detour path may brush the outer half of the margin but never enter the inner half.
CLEARANCE_FRACTION = 0.5

Point = tuple[float, float]  # (east m, north m)
Box = tuple[float, float, float, float]  # (min east, min north, max east, max north)


class _LocalMap:
    """Flat x/y meters around an origin; the east scale shrinks with latitude."""

    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.east_scale = METERS_PER_DEG * math.cos(math.radians(lat0))

    def to_xy(self, lat: float, lon: float) -> Point:
        return ((lon - self.lon0) * self.east_scale, (lat - self.lat0) * METERS_PER_DEG)

    def to_latlon(self, point: Point) -> tuple[float, float]:
        return (self.lat0 + point[1] / METERS_PER_DEG, self.lon0 + point[0] / self.east_scale)


def route_length_m(route: Route) -> float:
    return sum(
        haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
        for a, b in pairwise(route.waypoints)
    )


def detour_route(
    route: Route, zones: tuple[KeepOutZone, ...], margin_m: float, cruise_speed_mps: float
) -> Route | None:
    """A NEW route that goes around every zone in `zones`, or None if one can't be avoided
    this way (a waypoint sits inside the safety box). Waypoint times are recomputed."""
    waypoints: tuple[Waypoint, ...] | None = route.waypoints
    for zone in zones:
        waypoints = _around_zone(waypoints, zone, margin_m) if waypoints else None
    if waypoints is None:
        return None
    return replace(route, waypoints=retime(waypoints, cruise_speed_mps))


def retime(waypoints: tuple[Waypoint, ...], cruise_speed_mps: float) -> tuple[Waypoint, ...]:
    """tSec = distance flown so far / cruise speed (mirrors retime in web/src/domain/editing.ts)."""
    times = [0.0]
    for a, b in pairwise(waypoints):
        leg_m = haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
        times = [*times, times[-1] + leg_m / cruise_speed_mps]
    return tuple(replace(w, t_sec=t) for w, t in zip(waypoints, times, strict=True))


def _around_zone(
    waypoints: tuple[Waypoint, ...], zone: KeepOutZone, margin_m: float
) -> tuple[Waypoint, ...] | None:
    lats = [lat for lat, _ in zone.polygon]
    lons = [lon for _, lon in zone.polygon]
    local = _LocalMap((min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2)
    xs, ys = zip(*(local.to_xy(lat, lon) for lat, lon in zone.polygon), strict=True)
    outer = (min(xs) - margin_m, min(ys) - margin_m, max(xs) + margin_m, max(ys) + margin_m)
    inner = _shrink(outer, margin_m * CLEARANCE_FRACTION)
    result = [waypoints[0]]
    for a, b in pairwise(waypoints):
        pa, pb = local.to_xy(a.lat_deg, a.lon_deg), local.to_xy(b.lat_deg, b.lon_deg)
        if not _leg_crosses_zone(a, b, pa, pb, zone, local):
            result = [*result, b]
            continue
        if _inside(pa, outer) or _inside(pb, outer):
            return None  # the drone must fly to a point next to the zone; no way round
        corners = _best_corners(pa, pb, outer, inner)
        if corners is None:
            return None
        result = [*result, *_corner_waypoints(a, b, pa, pb, corners, local), b]
    return tuple(result)


def _leg_crosses_zone(
    a: Waypoint, b: Waypoint, pa: Point, pb: Point, zone: KeepOutZone, local: _LocalMap
) -> bool:
    """Does the straight leg a->b pass over the zone's polygon (ignoring altitude)?"""
    if point_in_polygon(a.lat_deg, a.lon_deg, zone.polygon):
        return True
    if point_in_polygon(b.lat_deg, b.lon_deg, zone.polygon):
        return True
    ring = [local.to_xy(lat, lon) for lat, lon in zone.polygon]
    edges = zip(ring, [*ring[1:], ring[0]], strict=True)
    return any(_segments_intersect(pa, pb, c, d) for c, d in edges)


def _best_corners(pa: Point, pb: Point, outer: Box, inner: Box) -> list[Point] | None:
    """Shortest chain of neighbouring box corners from pa to pb that stays out of `inner`."""
    corners = _corners(outer)
    chains = [
        [corners[(start + step * k) % CORNER_COUNT] for k in range(length)]
        for start in range(CORNER_COUNT)
        for step in (1, -1)  # counter-clockwise or clockwise round the box
        for length in range(1, MAX_CORNERS_PER_DETOUR + 1)
    ]
    valid = [c for c in chains if _path_clear([pa, *c, pb], inner)]
    return min(valid, key=lambda c: _path_length([pa, *c, pb]), default=None)


def _corner_waypoints(
    a: Waypoint, b: Waypoint, pa: Point, pb: Point, corners: list[Point], local: _LocalMap
) -> list[Waypoint]:
    """New waypoints at the corners; altitude blends from a's to b's along the way."""
    path = [pa, *corners, pb]
    total = _path_length(path)
    waypoints = []
    for i, corner in enumerate(corners, start=1):
        fraction = _path_length(path[: i + 1]) / total
        lat, lon = local.to_latlon(corner)
        alt = a.alt_m + (b.alt_m - a.alt_m) * fraction
        waypoints = [*waypoints, Waypoint(lat_deg=lat, lon_deg=lon, alt_m=alt, t_sec=0.0)]
    return waypoints


def _corners(box: Box) -> list[Point]:
    """Counter-clockwise from the south-west corner."""
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _shrink(box: Box, by: float) -> Box:
    x0, y0, x1, y1 = box
    return (x0 + by, y0 + by, x1 - by, y1 - by)


def _inside(point: Point, box: Box) -> bool:
    x0, y0, x1, y1 = box
    return x0 < point[0] < x1 and y0 < point[1] < y1


def _path_length(points: list[Point]) -> float:
    return sum(math.dist(p, q) for p, q in pairwise(points))


def _path_clear(points: list[Point], box: Box) -> bool:
    return not any(_segment_enters_box(p, q, box) for p, q in pairwise(points))


def _segment_enters_box(p: Point, q: Point, box: Box) -> bool:
    """Liang-Barsky clipping: does any stretch of segment p->q lie inside the box?"""
    x0, y0, x1, y1 = box
    t_in, t_out = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for delta, low, high, start in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if delta == 0:
            if not low < start < high:
                return False
            continue
        t_a, t_b = (low - start) / delta, (high - start) / delta
        t_in, t_out = max(t_in, min(t_a, t_b)), min(t_out, max(t_a, t_b))
    return t_in < t_out


def _segments_intersect(p: Point, q: Point, r: Point, s: Point) -> bool:
    """Proper or touching intersection of segments pq and rs (orientation test)."""

    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(r, s, p), orient(r, s, q)
    d3, d4 = orient(p, q, r), orient(p, q, s)
    return (d1 * d2 <= 0) and (d3 * d4 <= 0) and not (d1 == d2 == d3 == d4 == 0)
