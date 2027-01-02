"""The mission plan in the flat local frame: route legs and keep-out zones as plain numbers.

Used twice with different inputs: with the ESTIMATED position for observations (the plan is
known to the drone) and with the TRUE position for rewards and metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sortie.closedloop.world import Episode

Point = tuple[float, float]


@dataclass(frozen=True)
class ZoneDisc:
    """A keep-out zone seen as its centre and centre-to-corner radius."""

    north_m: float
    east_m: float
    radius_m: float


@dataclass(frozen=True)
class MissionGeometry:
    waypoints: tuple[Point, ...]  # local (north, east)
    leg_lengths: tuple[float, ...]
    zones: tuple[ZoneDisc, ...]

    @property
    def route_length_m(self) -> float:
        return sum(self.leg_lengths)


def build_geometry(episode: Episode) -> MissionGeometry:
    frame = episode.frame
    waypoints = tuple(frame.to_local(w.lat_deg, w.lon_deg) for w in episode.route.waypoints)
    legs = tuple(_distance(a, b) for a, b in zip(waypoints, waypoints[1:], strict=False))
    return MissionGeometry(waypoints, legs, tuple(_disc(episode, z) for z in episode.zones))


def _disc(episode: Episode, zone) -> ZoneDisc:
    corners = [episode.frame.to_local(lat, lon) for lat, lon in zone.polygon]
    north = sum(c[0] for c in corners) / len(corners)
    east = sum(c[1] for c in corners) / len(corners)
    return ZoneDisc(north, east, max(_distance((north, east), c) for c in corners))


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def remaining_m(geometry: MissionGeometry, position: Point, next_wp: int) -> float:
    """Route distance still to fly: to the next waypoint, then every later leg.

    After the last waypoint has been passed it is the distance back to that waypoint, so a
    drone that only believes it finished still has distance left.
    """
    last = len(geometry.waypoints) - 1
    target = min(next_wp, last)
    return _distance(position, geometry.waypoints[target]) + sum(geometry.leg_lengths[target:])


def leg_offsets(geometry: MissionGeometry, position: Point, next_wp: int) -> tuple[float, float]:
    """(signed cross-track, distance to go) on the leg that ends at waypoint `next_wp`."""
    last = len(geometry.waypoints) - 1
    end = geometry.waypoints[min(next_wp, last)]
    begin = geometry.waypoints[max(min(next_wp, last) - 1, 0)]
    leg_n, leg_e = end[0] - begin[0], end[1] - begin[1]
    length = math.hypot(leg_n, leg_e) or 1.0
    d_n, d_e = position[0] - begin[0], position[1] - begin[1]
    cross = (leg_n * d_e - leg_e * d_n) / length  # + means right of track
    return cross, _distance(position, end)


def distance_to_route_m(geometry: MissionGeometry, position: Point) -> float:
    """Distance from `position` to the nearest point of the whole planned route."""
    pairs = zip(geometry.waypoints, geometry.waypoints[1:], strict=False)
    return min(_segment_distance(position, a, b) for a, b in pairs)


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    seg_n, seg_e = b[0] - a[0], b[1] - a[1]
    squared = seg_n * seg_n + seg_e * seg_e
    if squared == 0.0:
        return _distance(p, a)
    along = ((p[0] - a[0]) * seg_n + (p[1] - a[1]) * seg_e) / squared
    along = min(max(along, 0.0), 1.0)
    return _distance(p, (a[0] + along * seg_n, a[1] + along * seg_e))


def nearest_zone(geometry: MissionGeometry, position: Point) -> tuple[float, float] | None:
    """(clearance to the nearest zone's corner circle, compass bearing to its centre)."""
    if not geometry.zones:
        return None
    zone = min(
        geometry.zones, key=lambda z: _distance(position, (z.north_m, z.east_m)) - z.radius_m
    )
    d_n, d_e = zone.north_m - position[0], zone.east_m - position[1]
    return math.hypot(d_n, d_e) - zone.radius_m, math.degrees(math.atan2(d_e, d_n)) % 360.0
