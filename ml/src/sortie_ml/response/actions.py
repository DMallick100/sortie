"""The six things the response policy can choose each second."""

from __future__ import annotations

from sortie.closedloop.guidance import Command, Maneuver
from sortie.closedloop.navigator import NavMode

CONTINUE_GNSS, CONTINUE_DR, CLIMB_DR, RETREAT_DR, HOLD_DR, RETURN_DR = range(6)
ACTION_NAMES: tuple[str, ...] = (
    "continue_gnss",  # fly the route on the GNSS position (coasts by itself if GNSS drops)
    "continue_dr",  # fly the route on dead reckoning, ignoring GNSS
    "climb_dr",  # as continue_dr, 60 m higher (more range to a ground jammer)
    "retreat_dr",  # dead-reckon back along the track to the previous waypoint and orbit
    "hold_dr",  # dead-reckon an orbit around the current estimated position
    "return_dr",  # dead-reckon back to the launch point and end the mission (commits)
)
N_ACTIONS = len(ACTION_NAMES)
DR = NavMode.DEAD_RECKONING
COMMANDS: tuple[Command, ...] = (
    Command(NavMode.GNSS, Maneuver.ROUTE),
    Command(DR, Maneuver.ROUTE),
    Command(DR, Maneuver.ROUTE, climb=True),
    Command(DR, Maneuver.RETREAT),
    Command(DR, Maneuver.HOLD),
    Command(DR, Maneuver.RETURN),
)


def command_for(action: int) -> Command:
    if not 0 <= int(action) < N_ACTIONS:
        raise ValueError(f"action must be in 0..{N_ACTIONS - 1}, got {action}")
    return COMMANDS[int(action)]
