"""Pure pacing rules for playback: which frame to send next, and how control messages change state.

No I/O and no clocks here, so every rule is unit-testable without a server.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from sortie.protocol import Command, CommandKind

MAX_MESSAGES_PER_SEC = 20.0


class End(StrEnum):
    """Why a playback stopped streaming."""

    COMPLETED = "completed"
    STOPPED = "stopped"
    DISCONNECTED = "disconnected"
    INVALID = "invalid"


@dataclass(frozen=True)
class Control:
    """Playback state. Replaced, never mutated, each time a command arrives."""

    speed: float
    paused: bool = False
    end: End | None = None
    error: str | None = None


def apply_command(control: Control, command: Command) -> Control:
    """Return the new playback state after one control message."""
    match command.kind:
        case CommandKind.PAUSE:
            return replace(control, paused=True)
        case CommandKind.RESUME:
            return replace(control, paused=False)
        case CommandKind.SPEED if command.speed is not None:
            return replace(control, speed=command.speed)
        case CommandKind.STOP:
            return replace(control, end=End.STOPPED)
        case CommandKind.DISCONNECT:
            return replace(control, end=End.DISCONNECTED)
        case _:
            message = command.message or "Invalid control message"
            return replace(control, end=End.INVALID, error=message)


def next_frame_index(
    times: Sequence[float],
    index: int,
    speed: float,
    max_messages_per_sec: float = MAX_MESSAGES_PER_SEC,
) -> int:
    """Index of the next frame to send, skipping frames so we stay under the message cap.

    At `speed`x, one wall-clock second covers `speed` sim seconds, so consecutive messages must
    be at least speed / max_messages_per_sec sim seconds apart. The last frame is never skipped.
    """
    last = len(times) - 1
    min_gap_sec = speed / max_messages_per_sec
    candidate = bisect_left(times, times[index] + min_gap_sec, lo=index + 1)
    return min(candidate, last)


def wall_delay_sec(times: Sequence[float], index: int, next_index: int, speed: float) -> float:
    """Real seconds to wait between sending frame `index` and frame `next_index`."""
    return (times[next_index] - times[index]) / speed
