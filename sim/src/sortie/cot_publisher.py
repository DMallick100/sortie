"""CoT output for live rehearsals: configured by environment, rate-limited per drone.

Disabled unless SORTIE_COT_URL is set, e.g. `udp://239.2.3.1:6969` (the TAK SA multicast group)
or `tcp://takserver.local:8087`. Rehearsal positions go out as `how="m-s"` (simulated) with a
SIMULATED remark, so nobody on the TAK network mistakes them for real aircraft.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from sortie.adapters.cot import (
    AltitudeReference,
    CotAdapter,
    CotEndpoint,
    CotError,
    CotOptions,
    CotSettings,
    CotTransportError,
    Transport,
    open_transport,
    parse_cot_url,
)
from sortie.adapters.cot.mapping import GEOID_UNDULATION_KLAF_M, HOW_SIMULATED
from sortie.domain import Track, TrackKind
from sortie.engine import Frame

logger = logging.getLogger(__name__)

URL_ENV = "SORTIE_COT_URL"
GROUND_ELEVATION_ENV = "SORTIE_GROUND_ELEVATION_M"
GEOID_ENV = "SORTIE_GEOID_UNDULATION_M"
PUBLISH_INTERVAL_SEC = 1.0  # at most one position per drone per second (1 Hz) on the network
SIMULATED_REMARKS = "SIMULATED: Sortie rehearsal, not a real aircraft"
MAX_ABS_ALTITUDE_SETTING_M = 10_000.0


@dataclass(frozen=True)
class CotConfig:
    endpoint: CotEndpoint | None = None  # None = CoT output off
    error: str | None = None  # why the configuration was refused, for the status endpoint
    altitude: AltitudeReference = field(default_factory=AltitudeReference)


def cot_config_from_env(env: Mapping[str, str]) -> CotConfig:
    """Read CoT settings. A bad value turns output off and says why; it never crashes the app."""
    try:
        altitude = AltitudeReference(
            ground_elevation_m=_meters(env, GROUND_ELEVATION_ENV, 0.0),
            geoid_undulation_m=_meters(env, GEOID_ENV, GEOID_UNDULATION_KLAF_M),
        )
        url = env.get(URL_ENV, "").strip()
        endpoint = parse_cot_url(url) if url else None
    except ValueError as error:
        logger.error("CoT output disabled: %s", error)
        return CotConfig(error=f"CoT output is off: {error}")
    return CotConfig(endpoint=endpoint, altitude=altitude)


def _meters(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number of meters, got {raw!r}") from error
    if not math.isfinite(value) or abs(value) > MAX_ABS_ALTITUDE_SETTING_M:
        raise ValueError(f"{name} must be within ±{MAX_ABS_ALTITUDE_SETTING_M:g} m")
    return value


def due_assets(
    last_sent: Mapping[str, float], asset_ids: Iterable[str], now: float, interval_sec: float
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Which drones may be published now, and the updated last-sent times. Pure."""
    due = tuple(a for a in asset_ids if now - last_sent.get(a, -math.inf) >= interval_sec)
    return due, {**last_sent, **dict.fromkeys(due, now)}


def frame_tracks(frame: Frame, asset_ids: Iterable[str]) -> tuple[Track, ...]:
    wanted = set(asset_ids)
    return tuple(
        Track(
            track_id=v.asset_id,
            kind=TrackKind.FRIENDLY_UAS,
            lat_deg=v.lat_deg,
            lon_deg=v.lon_deg,
            alt_m=v.alt_m,
            t_sec=frame.t_sec,
            heading_deg=v.heading_deg,
            speed_mps=v.speed_mps,
            battery_frac=v.battery_frac,
        )
        for v in frame.vehicles
        if v.asset_id in wanted
    )


class RehearsalPublisher:
    """Publishes rehearsal frames as CoT. Thread-safe; never raises into the playback loop."""

    def __init__(
        self,
        adapter: CotAdapter,
        clock: Callable[[], float] = time.monotonic,
        interval_sec: float = PUBLISH_INTERVAL_SEC,
    ) -> None:
        self._adapter = adapter
        self._clock = clock
        self._interval_sec = interval_sec
        self._lock = threading.Lock()
        self._last_sent: dict[str, float] = {}
        self._sent = 0
        self._last_error: str | None = None

    @property
    def interval_sec(self) -> float:
        return self._interval_sec

    @property
    def sent_count(self) -> int:
        return self._sent

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def publish_frame(self, frame: Frame) -> None:
        with self._lock:
            ids = (v.asset_id for v in frame.vehicles)
            now = self._clock()
            due, self._last_sent = due_assets(self._last_sent, ids, now, self._interval_sec)
            if not due:
                return
            try:
                self._adapter.publish_tracks(frame_tracks(frame, due))
            except (CotTransportError, CotError) as error:
                if str(error) != self._last_error:  # log each new problem once, not every frame
                    logger.warning("CoT output failed: %s", error)
                self._last_error = str(error)
                return
            self._sent += len(due)
            self._last_error = None


def open_publisher(config: CotConfig) -> RehearsalPublisher | None:
    """The real publisher for `config`, or None when output is off. Raises OSError if the
    socket can't be created."""
    if config.endpoint is None:
        return None
    return RehearsalPublisher(rehearsal_adapter(open_transport(config.endpoint), config.altitude))


def rehearsal_adapter(transport: Transport, altitude: AltitudeReference) -> CotAdapter:
    """An adapter that labels everything it sends as simulated."""
    options = CotOptions(how=HOW_SIMULATED, altitude=altitude, remarks=SIMULATED_REMARKS)
    return CotAdapter(transport, CotSettings(options=options))
