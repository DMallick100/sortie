"""Cursor-on-Target (CoT): the XML position format of ATAK, WinTAK, iTAK, and TAK Server."""

from sortie.adapters.cot.adapter import CotAdapter, CotSettings
from sortie.adapters.cot.decode import cot_to_track, event_to_task, event_to_track, parse_event
from sortie.adapters.cot.encode import CotOptions, investigate_task_to_cot, track_to_cot
from sortie.adapters.cot.event import CotError, CotEvent, CotPoint
from sortie.adapters.cot.mapping import AltitudeReference
from sortie.adapters.cot.transport import (
    CotEndpoint,
    CotTransportError,
    Transport,
    open_transport,
    parse_cot_url,
)

__all__ = [
    "AltitudeReference",
    "CotAdapter",
    "CotEndpoint",
    "CotError",
    "CotEvent",
    "CotOptions",
    "CotPoint",
    "CotSettings",
    "CotTransportError",
    "Transport",
    "cot_to_track",
    "event_to_task",
    "event_to_track",
    "investigate_task_to_cot",
    "open_transport",
    "parse_cot_url",
    "parse_event",
    "track_to_cot",
]
