"""The closed loop itself: command -> flight -> sensors -> channels -> navigator, one tick.

`start` and `tick` are pure: the same Episode, plan, state and command always give the same
next state. Truth (where the drone really is, what the attacker is doing) is carried in the
state for rewards, labels and plots; a response policy must only look at `nav`, `fix`,
`air`, the channel rows and the mission plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

from sortie.closedloop.air_tick import AirSample, air_sample, imu_sample
from sortie.closedloop.channel_stream import ChannelRow, ChannelState, advance_channels
from sortie.closedloop.frame import LocalFrame
from sortie.closedloop.gnss_tick import GnssFix, GnssTruth, TrueKinematics, gnss_epoch, hold_counts
from sortie.closedloop.guidance import Command, Maneuver, steer
from sortie.closedloop.navigator import NavState, advance_nav
from sortie.closedloop.plan import SensorPlan, build_plan
from sortie.disturbance import Wind
from sortie.domain import KeepOutZone, Route
from sortie.geo import wrap_180
from sortie.sensors.attacks import Jammer, Spoofer
from sortie.sensors.gnss import GNSS_RATES_HZ
from sortie.sensors.sampling import SensorSuite
from sortie.sensors.truth import SENSOR_DT_SEC
from sortie.vehicle import AIRBORNE_STATUSES, Status, VehicleParams, VehicleState, initial_state
from sortie.zones import in_zone

TICKS_PER_SECOND = int(round(1.0 / SENSOR_DT_SEC))
# In vehicle.step, each of these transitions zeroes speed after completing the move.
_STOPPED_AFTER_MOVE = frozenset({Status.COMPLETE, Status.RETURNED, Status.BATTERY_DEPLETED})


@dataclass(frozen=True, eq=False)
class Episode:
    """One flight's fixed setup: plan, world, sensors and attacker. Nothing here changes."""

    route: Route
    zones: tuple[KeepOutZone, ...]
    params: VehicleParams
    wind: Wind
    suite: SensorSuite
    jammer: Jammer | None
    spoofer: Spoofer | None
    sensor_seed: int
    max_ticks: int
    scenario: str = "normal"
    nominal_duration_sec: float = 0.0
    synthetic_horizontal_air_data: bool = False  # opt in for synthetic validation fixtures

    @cached_property
    def frame(self) -> LocalFrame:
        start = self.route.waypoints[0]
        return LocalFrame(start.lat_deg, start.lon_deg)


class WorldState(NamedTuple):
    k: int  # ticks flown so far
    vehicle: VehicleState  # TRUE state (its lat/lon/alt are where the drone really is)
    true: TrueKinematics
    nav: NavState  # what the drone believes
    channels: ChannelState
    fix: GnssFix
    gnss_truth: GnssTruth
    air: AirSample
    gnss_valid: bool
    hold_point: tuple[float, float] | None = None
    in_zone: bool = False  # truly inside a keep-out zone right now


def start(episode: Episode) -> tuple[SensorPlan, WorldState]:
    """Draw the episode's sensor noise and put the drone on the launch point."""
    plan = build_plan(
        episode.max_ticks + 1,
        episode.suite,
        episode.sensor_seed,
        episode.params.cruise_speed_mps,
        episode.spoofer,
    )
    vehicle = initial_state(episode.route, episode.params)
    true = _kinematics(episode, vehicle, None, episode.wind)
    fix, truth = gnss_epoch(0, true, plan, episode.suite.gnss, episode.jammer, episode.spoofer)
    air = air_sample(0, true, plan, horizontal_only=episode.synthetic_horizontal_air_data)
    channels, row = advance_channels(ChannelState(), fix, imu_sample(0, true, plan), air)
    nav = NavState(north_m=0.0, east_m=0.0)  # the launch point is known
    state = WorldState(0, vehicle, true, nav, channels, fix, truth, air, row.valid)
    return plan, state


def tick(
    episode: Episode, plan: SensorPlan, state: WorldState, command: Command
) -> tuple[WorldState, ChannelRow]:
    """Advance the world by SENSOR_DT_SEC under `command`. Returns the new state and its row."""
    k = min(state.k + 1, plan.n - 1)
    frame = episode.frame
    estimate = frame.to_geo(state.nav.north_m, state.nav.east_m)
    hold_point = _hold_point(state, command, estimate)
    wind = episode.wind
    vehicle = steer(
        state.vehicle,
        episode.route,
        episode.params,
        SENSOR_DT_SEC,
        wind,
        estimate,
        command,
        hold_point,
    )
    true = _kinematics(episode, vehicle, state.true, wind)
    if (
        episode.synthetic_horizontal_air_data
        and state.vehicle.status in AIRBORNE_STATUSES
        and vehicle.status in _STOPPED_AFTER_MOVE
    ):
        # The sensor epoch represents the interval just flown. Keep the speed
        # used by vehicle.step for that interval, even though the vehicle is now stopped.
        true = true._replace(airspeed_mps=state.vehicle.speed_mps)
    fix, truth = gnss_epoch(k, true, plan, episode.suite.gnss, episode.jammer, episode.spoofer)
    if episode.suite.gnss.rate_hz == GNSS_RATES_HZ[0] and k % 2 == 1:
        fix = hold_counts(fix, state.fix)
    air = air_sample(k, true, plan, horizontal_only=episode.synthetic_horizontal_air_data)
    channels, row = advance_channels(state.channels, fix, imu_sample(k, true, plan), air)
    nav = advance_nav(state.nav, command.nav_mode, row.valid, fix, air)
    inside = any(in_zone(vehicle.lat_deg, vehicle.lon_deg, vehicle.alt_m, z) for z in episode.zones)
    new_state = WorldState(
        state.k + 1, vehicle, true, nav, channels, fix, truth, air, row.valid, hold_point, inside
    )
    return new_state, row


def _hold_point(
    state: WorldState, command: Command, estimate: tuple[float, float]
) -> tuple[float, float] | None:
    """A hold orbits the believed position at the moment the hold began."""
    if command.maneuver is not Maneuver.HOLD:
        return None
    return state.hold_point or estimate


def _kinematics(
    episode: Episode, vehicle: VehicleState, previous: TrueKinematics | None, wind: Wind
) -> TrueKinematics:
    """True position, velocity and acceleration by backward differences of the true track."""
    north, east = episode.frame.to_local(vehicle.lat_deg, vehicle.lon_deg)
    if previous is None:
        heading = math.radians(vehicle.heading_deg)
        vel_n = vehicle.speed_mps * math.cos(heading) + wind.north_mps
        vel_e = vehicle.speed_mps * math.sin(heading) + wind.east_mps
        return TrueKinematics(
            north, east, vehicle.alt_m, vel_n, vel_e, 0.0, 0.0, 0.0, 0.0,
            vehicle.heading_deg, 0.0, vehicle.speed_mps,
        )  # fmt: skip
    vel_n = (north - previous.north_m) / SENSOR_DT_SEC
    vel_e = (east - previous.east_m) / SENSOR_DT_SEC
    vel_d = -(vehicle.alt_m - previous.alt_m) / SENSOR_DT_SEC
    return TrueKinematics(
        north_m=north,
        east_m=east,
        alt_m=vehicle.alt_m,
        vel_n=vel_n,
        vel_e=vel_e,
        vel_d=vel_d,
        acc_n=(vel_n - previous.vel_n) / SENSOR_DT_SEC,
        acc_e=(vel_e - previous.vel_e) / SENSOR_DT_SEC,
        acc_d=(vel_d - previous.vel_d) / SENSOR_DT_SEC,
        heading_deg=vehicle.heading_deg,
        yaw_rate_dps=wrap_180(vehicle.heading_deg - previous.heading_deg) / SENSOR_DT_SEC,
        airspeed_mps=vehicle.speed_mps,
    )
