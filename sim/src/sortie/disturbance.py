"""What the world does to the drones in one rehearsal: wind, GPS outages, lost links, losses.

A `Disturbance` is drawn once per run (see failures.py) and is then fixed: the same Disturbance
always produces the same flight. Each time step, the engine asks it for a `StepEnv` per drone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Wind:
    """Constant wind as a velocity vector: where the air is moving TO, in m/s."""

    north_mps: float = 0.0
    east_mps: float = 0.0

    @property
    def is_calm(self) -> bool:
        return self.north_mps == 0.0 and self.east_mps == 0.0

    @staticmethod
    def from_speed(speed_mps: float, from_deg: float) -> Wind:
        """Wind as a forecast states it: speed, and the compass direction it blows FROM."""
        toward = math.radians(from_deg + 180)
        return Wind(north_mps=speed_mps * math.cos(toward), east_mps=speed_mps * math.sin(toward))


CALM_AIR = Wind()


@dataclass(frozen=True)
class StepEnv:
    """The conditions one drone flies through during one time step."""

    wind: Wind = CALM_AIR
    gps_ok: bool = True
    heading_noise_deg: float = 0.0  # added to the dead-reckoning heading error this step
    comms_ok: bool = True
    alive: bool = True


CALM = StepEnv()


@dataclass(frozen=True)
class Window:
    """A time interval [start_sec, end_sec)."""

    start_sec: float
    end_sec: float

    def contains(self, t_sec: float) -> bool:
        return self.start_sec <= t_sec < self.end_sec


@dataclass(frozen=True)
class DroneFailures:
    """The failures one drone will suffer in this run. None means it doesn't happen."""

    gps_outage: Window | None = None
    comms_loss_sec: float | None = None
    loss_sec: float | None = None

    def env_at(self, t_sec: float, wind: Wind, heading_noise_deg: float) -> StepEnv:
        gps_ok = self.gps_outage is None or not self.gps_outage.contains(t_sec)
        return StepEnv(
            wind=wind,
            gps_ok=gps_ok,
            heading_noise_deg=0.0 if gps_ok else heading_noise_deg,
            comms_ok=self.comms_loss_sec is None or t_sec < self.comms_loss_sec,
            alive=self.loss_sec is None or t_sec < self.loss_sec,
        )

    def gps_lost_at(self, t_sec: float) -> bool:
        return self.gps_outage is not None and self.gps_outage.contains(t_sec)


@dataclass(frozen=True)
class Disturbance:
    """Everything random about one run, already drawn.

    `heading_walk_deg` (degrees per square-root second) sets how fast the dead-reckoning heading
    error grows during a GPS outage. It is a random walk: after T seconds without GPS the error
    has a standard deviation of heading_walk_deg * sqrt(T).
    `noise_seed` seeds the random walk, so the whole run replays exactly.
    """

    wind: Wind = CALM_AIR
    drones: tuple[tuple[str, DroneFailures], ...] = ()
    heading_walk_deg: float = 0.0
    noise_seed: int = 0
