"""In-memory stand-in adapter: records what it is sent and replays queued tasks.

Used in tests and as the default when no external system is configured.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sortie.domain import Task, Track

logger = logging.getLogger(__name__)


class LogAdapter:
    name = "log"

    def __init__(
        self,
        external_tracks: Sequence[Track] = (),
        queued_tasks: Sequence[Task] = (),
    ) -> None:
        self._external_tracks = tuple(external_tracks)
        self._queued_tasks = tuple(queued_tasks)
        self._published: tuple[Track, ...] = ()

    @property
    def published(self) -> tuple[Track, ...]:
        return self._published

    def publish_tracks(self, tracks: Sequence[Track]) -> None:
        self._published = self._published + tuple(tracks)
        logger.info("published %d track(s)", len(tracks))

    def fetch_tracks(self) -> Sequence[Track]:
        return self._external_tracks

    def poll_tasks(self) -> Sequence[Task]:
        tasks, self._queued_tasks = self._queued_tasks, ()
        return tasks
