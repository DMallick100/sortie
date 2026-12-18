"""Shared CoT test data: a fixed clock, a fake transport, and event builders."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

NOW = datetime(2026, 12, 17, 15, 0, 0, tzinfo=UTC)
NOW_SEC = NOW.timestamp()


class FakeTransport:
    """Records what is sent and hands out queued 'received' payloads once."""

    def __init__(self, inbox: tuple[bytes, ...] = (), fail_with: Exception | None = None) -> None:
        self.sent: list[bytes] = []
        self.inbox = inbox
        self.fail_with = fail_with
        self.closed = False

    def send(self, payload: bytes) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.sent.append(payload)

    def receive(self) -> tuple[bytes, ...]:
        waiting, self.inbox = self.inbox, ()
        return waiting

    def close(self) -> None:
        self.closed = True


def iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def event_xml(
    uid: str = "ANDROID-1",
    cot_type: str = "a-n-A-C-F",
    hae: str = "500.0",
    time: datetime = NOW,
    stale_after: float = 60.0,
    detail: str = '<contact callsign="N123"/><track course="90.0" speed="50.0"/>',
    lat: str = "40.42",
    lon: str = "-86.93",
) -> str:
    """A CoT event as a sender would write it. Test-only: builds XML with an f-string on
    purpose, to produce exactly the (sometimes broken) input under test."""
    stale = time + timedelta(seconds=stale_after)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<event version="2.0" uid="{uid}" type="{cot_type}" how="m-g" time="{iso(time)}" '
        f'start="{iso(time)}" stale="{iso(stale)}">'
        f'<point lat="{lat}" lon="{lon}" hae="{hae}" ce="10.0" le="15.0"/>'
        f"<detail>{detail}</detail></event>"
    )


def task_xml(
    dest: str = "uas-1",
    uid: str = "task-1",
    lat: str = "40.4200",
    lon: str = "-86.9500",
    time: datetime = NOW,
) -> str:
    detail = f'<contact callsign="Investigate"/><marti><dest callsign="{dest}"/></marti>'
    return event_xml(uid, "b-m-p-s-p-i", "9999999.0", time, 600.0, detail, lat, lon)
