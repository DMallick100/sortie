"""OpenSky Network client: live traffic with a short cache, falling back to a recorded snapshot.

Anonymous access (no account, no credentials): 400 API credits a day per IP; a request costs
1 to 4 credits by box area (sortie/credits.py). Data refreshes every 10 s, so we cache answers for
CACHE_TTL_SEC, keyed by box. A fresh live answer for a bigger box also serves any box inside it
(cut down to that box), so the map's viewport poll and "Check conflicts" don't pay twice. A 429
answer says how long to wait (X-Rate-Limit-Retry-After-Seconds); until then we don't call OpenSky
at all. Whatever goes wrong, `fetch` never raises: it returns the recorded
snapshot, labeled `recorded`, with a notice saying why. It never labels recorded data live.

We send only a generic User-Agent; no personal or account information goes to OpenSky.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import replace

import httpx

from sortie.credits import CreditMeter, CreditUsage, credit_cost
from sortie.traffic import BoundingBox, TrafficSnapshot, load_recorded, parse_states

logger = logging.getLogger(__name__)

OPENSKY_STATES_URL = "https://opensky-network.org/api/states/all"
USER_AGENT = "sortie/0.1"
TIMEOUT_SEC = 8.0
CACHE_TTL_SEC = 10.0
DEFAULT_RETRY_AFTER_SEC = 60.0
CACHE_GRID_DEG = 0.1  # boxes are widened to this grid so nearby requests share a cache entry
GRID_ROUND_DIGITS = 6
HTTP_OK = 200
HTTP_TOO_MANY_REQUESTS = 429
RETRY_AFTER_HEADER = "X-Rate-Limit-Retry-After-Seconds"
REMAINING_HEADER = "X-Rate-Limit-Remaining"

RATE_LIMITED = "OpenSky's rate limit is used up for now; showing a recorded snapshot."
UNAVAILABLE = "OpenSky didn't answer; showing a recorded snapshot."
BAD_RESPONSE = "OpenSky sent data we couldn't read; showing a recorded snapshot."

Clock = Callable[[], float]


class OpenSkyClient:
    """Thread-safe: the server calls `fetch` from worker threads."""

    def __init__(self, http: httpx.Client | None = None, clock: Clock = time.time) -> None:
        self._http = http or httpx.Client(timeout=TIMEOUT_SEC, headers={"User-Agent": USER_AGENT})
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: dict[BoundingBox, TrafficSnapshot] = {}
        self._cached_at: dict[BoundingBox, float] = {}
        self._blocked_until = 0.0
        self._meter = CreditMeter()

    def fetch(self, bbox: BoundingBox) -> TrafficSnapshot:
        """Traffic in `bbox` (widened to the cache grid). Never raises."""
        box = snap_to_grid(bbox)
        now = self._clock()
        with self._lock:
            cached = self._cached_for(box, now)
            if cached is not None:
                return cached
            snapshot = self._fetch_uncached(box, now)
            # Keep only fresh entries, so the cache can't grow without bound.
            fresh = {k for k, at in self._cached_at.items() if now - at < CACHE_TTL_SEC}
            self._cache = {**{k: self._cache[k] for k in fresh}, box: snapshot}
            self._cached_at = {**{k: self._cached_at[k] for k in fresh}, box: now}
            return snapshot

    def credit_usage(self) -> CreditUsage:
        """Credits this server spent today (UTC), and OpenSky's own remaining count if known."""
        with self._lock:
            return self._meter.usage(self._clock())

    def _cached_for(self, box: BoundingBox, now: float) -> TrafficSnapshot | None:
        """A fresh answer for exactly `box`, or a fresh live answer for a box containing it."""
        fresh = {k: v for k, v in self._cache.items() if now - self._cached_at[k] < CACHE_TTL_SEC}
        if box in fresh:
            return fresh[box]
        container = next(
            (v for k, v in fresh.items() if v.source == "live" and k.contains_box(box)), None
        )
        if container is None:
            return None
        inside = tuple(a for a in container.aircraft if box.contains(a.lat_deg, a.lon_deg))
        return replace(container, aircraft=inside)

    def _fetch_uncached(self, box: BoundingBox, now: float) -> TrafficSnapshot:
        if now < self._blocked_until:
            return load_recorded(now, box, RATE_LIMITED)
        try:
            response = self._http.get(OPENSKY_STATES_URL, params=box.as_params())
        except httpx.HTTPError as error:  # timeouts, DNS, refused connections, ...
            logger.warning("OpenSky request failed: %r", error)
            return load_recorded(now, box, UNAVAILABLE)
        if response.status_code != HTTP_TOO_MANY_REQUESTS:
            self._meter.charge(now, credit_cost(box.area_sq_deg), _remaining(response))
        if response.status_code == HTTP_TOO_MANY_REQUESTS:
            self._blocked_until = now + _retry_after(response)
            logger.warning("OpenSky rate limit hit; backing off until %s", self._blocked_until)
            return load_recorded(now, box, RATE_LIMITED)
        if response.status_code != HTTP_OK:
            logger.warning("OpenSky answered HTTP %s", response.status_code)
            return load_recorded(now, box, UNAVAILABLE)
        try:
            snapshot_time, aircraft = parse_states(response.json())
        except ValueError as error:  # includes JSON decode errors
            logger.warning("OpenSky response unreadable: %r", error)
            return load_recorded(now, box, BAD_RESPONSE)
        return TrafficSnapshot(source="live", time_sec=snapshot_time, aircraft=aircraft)


def snap_to_grid(bbox: BoundingBox) -> BoundingBox:
    """Widen the box outward to multiples of CACHE_GRID_DEG (never shrinks it)."""

    # Round the cell count first: -122.5 / 0.1 is -1225.0000000000002 in floating point, and an
    # already-aligned box must stay exactly as it is.
    def cells(value: float) -> float:
        return round(value / CACHE_GRID_DEG, GRID_ROUND_DIGITS)

    def down(value: float) -> float:
        return round(math.floor(cells(value)) * CACHE_GRID_DEG, GRID_ROUND_DIGITS)

    def up(value: float) -> float:
        return round(math.ceil(cells(value)) * CACHE_GRID_DEG, GRID_ROUND_DIGITS)

    return BoundingBox(
        lamin=max(-90.0, down(bbox.lamin)),
        lomin=max(-180.0, down(bbox.lomin)),
        lamax=min(90.0, up(bbox.lamax)),
        lomax=min(180.0, up(bbox.lomax)),
    )


def _retry_after(response: httpx.Response) -> float:
    try:
        seconds = float(response.headers.get(RETRY_AFTER_HEADER, DEFAULT_RETRY_AFTER_SEC))
    except ValueError:
        return DEFAULT_RETRY_AFTER_SEC
    return seconds if math.isfinite(seconds) and seconds > 0 else DEFAULT_RETRY_AFTER_SEC


def _remaining(response: httpx.Response) -> int | None:
    """OpenSky's X-Rate-Limit-Remaining, if present and a sane whole number."""
    try:
        value = int(response.headers.get(REMAINING_HEADER, ""))
    except ValueError:
        return None
    return value if value >= 0 else None
