"""Split a TCP byte stream into CoT events. TAK servers send events back to back with no
length prefix or delimiter, so each event ends at its closing `</event>` tag.

(A literal `</event>` can't appear inside an event's text: XML requires `<` there to be
escaped. It could hide in a CDATA section or comment; such an event would be cut in two and
both halves rejected by the parser, which is safe.)
"""

from __future__ import annotations

from dataclasses import dataclass

END_TAG = b"</event>"


@dataclass(frozen=True)
class Split:
    events: tuple[bytes, ...]  # complete events, in order
    rest: bytes  # the start of an event still arriving
    overflowed: bool = False  # True if an unfinished event grew too big and was dropped


def split_events(buffer: bytes, max_event_bytes: int) -> Split:
    """Complete events in `buffer`, and what's left over. Pure: never mutates its input."""
    events: tuple[bytes, ...] = ()
    start = 0
    while (end := buffer.find(END_TAG, start)) != -1:
        stop = end + len(END_TAG)
        events = (*events, buffer[start:stop].strip())
        start = stop
    rest = buffer[start:]
    if len(rest) > max_event_bytes:  # a peer that never closes its event can't eat our memory
        return Split(events=events, rest=b"", overflowed=True)
    return Split(events=events, rest=rest)
