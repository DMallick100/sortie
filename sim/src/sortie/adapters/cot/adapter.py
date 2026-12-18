"""CotAdapter: Sortie's `Adapter` interface (adapters/base.py) spoken in Cursor-on-Target.

publish_tracks sends one CoT event per track. fetch_tracks and poll_tasks first drain whatever
the transport has received (never blocking), then answer from what has been heard.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sortie.adapters.cot.decode import event_to_task, event_to_track, parse_event
from sortie.adapters.cot.encode import CotOptions, track_to_cot, track_uid
from sortie.adapters.cot.event import CotError, CotEvent
from sortie.adapters.cot.mapping import TYPE_INVESTIGATE_TASK
from sortie.adapters.cot.transport import Transport
from sortie.domain import Task, Track

logger = logging.getLogger(__name__)

TRACK_WINDOW_SEC = 60.0  # fetch_tracks returns tracks heard within the last minute
MAX_TRACKS = 5000  # a flood of fake uids can't grow memory without bound
MAX_QUEUED_TASKS = 100
MAX_REMEMBERED_TASK_IDS = 1000  # TAK re-sends events; a task is acted on once


@dataclass(frozen=True)
class Heard:
    track: Track
    event: CotEvent
    received_sec: float


@dataclass(frozen=True)
class CotSettings:
    options: CotOptions = field(default_factory=CotOptions)
    task_type: str = TYPE_INVESTIGATE_TASK
    # Only accept tasks for these callsigns; None accepts any (the API checks the mission).
    assets: frozenset[str] | None = None
    track_window_sec: float = TRACK_WINDOW_SEC


class CotAdapter:
    name = "cot"

    def __init__(
        self,
        transport: Transport,
        settings: CotSettings | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._transport = transport
        self._settings = settings or CotSettings()
        self._clock = clock
        self._own_uids: frozenset[str] = frozenset()
        self._heard: dict[str, Heard] = {}
        self._tasks: tuple[Task, ...] = ()
        self._task_ids: tuple[str, ...] = ()
        self._rejected = 0

    @property
    def rejected_count(self) -> int:
        """Events received but refused (malformed, hostile, unsupported). See the debug log."""
        return self._rejected

    def publish_tracks(self, tracks: Sequence[Track]) -> None:
        """Raises CotTransportError if the network refuses, CotError for an unusable track."""
        now = datetime.fromtimestamp(self._clock(), UTC)
        options = self._settings.options
        for track in tracks:
            payload = track_to_cot(track, now, options).encode("utf-8")
            self._own_uids = self._own_uids | {track_uid(track.track_id, options)}
            self._transport.send(payload)

    def fetch_tracks(self) -> Sequence[Track]:
        """Latest report per uid, heard within the window and not past its stale time."""
        self._drain()
        now_sec = self._clock()
        now = datetime.fromtimestamp(now_sec, UTC)
        window = self._settings.track_window_sec
        return tuple(
            h.track
            for h in self._heard.values()
            if now_sec - h.received_sec <= window and not h.event.is_stale(now)
        )

    def poll_tasks(self) -> Sequence[Task]:
        self._drain()
        tasks, self._tasks = self._tasks, ()
        return tasks

    def close(self) -> None:
        self._transport.close()

    def _drain(self) -> None:
        now_sec = self._clock()
        for payload in self._transport.receive():
            try:
                self._accept(parse_event(payload), now_sec)
            except CotError as error:
                self._rejected += 1
                logger.debug("Ignored a CoT event: %s", error)
        self._heard = self._prune(now_sec)

    def _accept(self, event: CotEvent, now_sec: float) -> None:
        if event.uid in self._own_uids:
            return  # our own report, echoed back by multicast loopback or the server
        if event.is_stale(datetime.fromtimestamp(now_sec, UTC)):
            return
        altitude = self._settings.options.altitude
        if event.cot_type == self._settings.task_type:
            self._queue_task(event_to_task(event, altitude, self._settings.task_type))
            return
        track = event_to_track(event, altitude)
        previous = self._heard.get(event.uid)
        if previous is None or event.time >= previous.event.time:  # never go back in time
            self._heard = {**self._heard, event.uid: Heard(track, event, now_sec)}

    def _queue_task(self, task: Task) -> None:
        assets: Collection[str] | None = self._settings.assets
        if assets is not None and task.asset_id not in assets:
            return  # addressed to someone else
        if task.task_id in self._task_ids or len(self._tasks) >= MAX_QUEUED_TASKS:
            return
        self._tasks = (*self._tasks, task)
        self._task_ids = (*self._task_ids, task.task_id)[-MAX_REMEMBERED_TASK_IDS:]

    def _prune(self, now_sec: float) -> dict[str, Heard]:
        """Forget tracks outside the window; if still too many, keep the most recent."""
        window = self._settings.track_window_sec
        recent = [h for h in self._heard.values() if now_sec - h.received_sec <= window]
        recent.sort(key=lambda h: h.received_sec, reverse=True)
        return {h.event.uid: h for h in recent[:MAX_TRACKS]}
