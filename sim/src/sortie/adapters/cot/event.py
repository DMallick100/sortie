"""The parts of a Cursor-on-Target (CoT) event Sortie reads and writes, as frozen types.

A CoT event is one XML `<event>`: who (`uid`), what (`type`), how the position was obtained
(`how`), when (`time`, `start`, `stale`), where (`<point>`), and an open `<detail>` block.
See docs/day-09.md for an annotated example.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

COT_VERSION = "2.0"
# CoT's agreed "unknown" value for hae, ce, and le. Better than a confident-looking 0.
UNKNOWN_VALUE = 9999999.0


class CotError(ValueError):
    """A CoT event is malformed, hostile, unsupported, or expired. The message is user-readable."""


@dataclass(frozen=True)
class CotPoint:
    lat_deg: float
    lon_deg: float
    hae_m: float | None  # height above the WGS84 ellipsoid; None = unknown
    ce_m: float | None  # circular (horizontal) error, meters; None = unknown
    le_m: float | None  # linear (vertical) error, meters; None = unknown


@dataclass(frozen=True)
class CotEvent:
    """One validated CoT event. Only the fields Sortie uses are kept; other detail is ignored."""

    uid: str
    cot_type: str
    how: str
    time: datetime
    start: datetime
    stale: datetime
    point: CotPoint
    callsign: str | None = None
    course_deg: float | None = None
    speed_mps: float | None = None
    battery_pct: float | None = None
    remarks: str | None = None
    dest_callsigns: tuple[str, ...] = ()

    def is_stale(self, now: datetime) -> bool:
        """Past its stale time: receivers drop it. stale <= start is CoT's 'drop this track'."""
        return self.stale <= now or self.stale <= self.start


MAX_ID_LENGTH = 128  # uid, callsign
# XML 1.0 can't carry most control characters at all, and a TAK display shouldn't show them.
_CONTROL_CHARS = frozenset(chr(c) for c in range(32)) - {"\t", "\n", "\r"}


def check_text(value: str, field: str, max_length: int = MAX_ID_LENGTH) -> str:
    """Return `value` unchanged if it is non-empty, short enough, and has no control chars."""
    if not value.strip():
        raise CotError(f"{field} must not be empty")
    if len(value) > max_length:
        raise CotError(f"{field} is longer than {max_length} characters")
    if any(c in _CONTROL_CHARS for c in value):
        raise CotError(f"{field} contains control characters")
    return value
