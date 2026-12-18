"""OpenSky API credits: what one /states/all request costs, and an estimate of today's spend.

Costs from the OpenSky REST docs (December 2026), by bounding-box area in square degrees
(latitude range x longitude range):

    <= 25 sq deg -> 1 credit,  <= 100 -> 2,  <= 400 -> 3,  bigger or global -> 4

Anonymous access gets 400 credits a day per IP. The meter counts the credits *this server* spent
since it started, per UTC day, so it is an estimate: other programs on the same IP also spend
credits, and a restart forgets. When OpenSky sends `X-Rate-Limit-Remaining`, that real number is
kept alongside.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

ANONYMOUS_DAILY_CREDITS = 400
# (largest area in square degrees, credits), smallest first. Anything bigger costs MAX_CREDITS.
CREDIT_TIERS: tuple[tuple[float, int], ...] = ((25.0, 1), (100.0, 2), (400.0, 3))
MAX_CREDITS = 4


def credit_cost(area_sq_deg: float) -> int:
    """Credits one anonymous /states/all request for a box of this area costs."""
    return next((credits for limit, credits in CREDIT_TIERS if area_sq_deg <= limit), MAX_CREDITS)


@dataclass(frozen=True)
class CreditUsage:
    """Today's spend (UTC day). `remaining` is OpenSky's own count, if it has told us one."""

    used_today_estimate: int
    remaining: int | None
    daily_limit: int = ANONYMOUS_DAILY_CREDITS


class CreditMeter:
    """Adds up credits per UTC day. Not thread-safe: OpenSkyClient calls it under its lock."""

    def __init__(self) -> None:
        self._day = ""
        self._used = 0
        self._remaining: int | None = None

    def charge(self, now_sec: float, credits: int, remaining: int | None) -> None:
        self._roll_over(now_sec)
        self._used += credits
        if remaining is not None:
            self._remaining = remaining

    def usage(self, now_sec: float) -> CreditUsage:
        self._roll_over(now_sec)
        return CreditUsage(used_today_estimate=self._used, remaining=self._remaining)

    def _roll_over(self, now_sec: float) -> None:
        day = datetime.fromtimestamp(now_sec, UTC).date().isoformat()
        if day != self._day:
            self._day, self._used, self._remaining = day, 0, None
