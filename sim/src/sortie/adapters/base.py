"""The one interface every external system (Lattice, CoT, ...) implements."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from sortie.domain import Task, Track


@runtime_checkable
class Adapter(Protocol):
    """Bridges Sortie to an external C2 or data system."""

    name: str

    def publish_tracks(self, tracks: Sequence[Track]) -> None:
        """Push Sortie's own assets out (e.g. as Lattice entities or CoT events)."""
        ...

    def fetch_tracks(self) -> Sequence[Track]:
        """Pull external tracks in (e.g. other aircraft) for deconfliction."""
        ...

    def poll_tasks(self) -> Sequence[Task]:
        """Return tasks addressed to Sortie's assets since the last poll."""
        ...
