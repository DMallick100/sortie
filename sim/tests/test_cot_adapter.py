"""CotAdapter over a fake transport: publish, de-dup, staleness, windows, echoes, tasks."""

from datetime import timedelta

import pytest
from cot_fixtures import NOW, NOW_SEC, FakeTransport, event_xml, task_xml

from sortie.adapters import Adapter
from sortie.adapters.cot import CotAdapter, CotSettings, CotTransportError, track_to_cot
from sortie.adapters.cot.adapter import MAX_QUEUED_TASKS, TRACK_WINDOW_SEC
from sortie.domain import Track, TrackKind

DRONE = Track("uas-1", TrackKind.FRIENDLY_UAS, 40.41, -86.93, 120.0, 0.0, 90.0, 15.0, 0.9)


def _adapter(*inbox: str, now=NOW_SEC, **settings) -> tuple[CotAdapter, FakeTransport]:
    transport = FakeTransport(tuple(x.encode() for x in inbox))
    clock = now if callable(now) else (lambda: now)
    return CotAdapter(transport, CotSettings(**settings), clock=clock), transport


def test_satisfies_the_adapter_protocol():
    adapter, _ = _adapter()
    assert isinstance(adapter, Adapter) and adapter.name == "cot"


def test_publish_sends_one_event_per_track():
    adapter, transport = _adapter()
    adapter.publish_tracks([DRONE, Track("uas-2", TrackKind.FRIENDLY_UAS, 1.0, 2.0, 3.0, 0.0)])
    assert [b'uid="sortie-uas-1"' in p for p in transport.sent] == [True, False]
    assert b'uid="sortie-uas-2"' in transport.sent[1]


def test_publish_failure_propagates_for_the_caller_to_handle():
    adapter = CotAdapter(FakeTransport(fail_with=CotTransportError("down")))
    with pytest.raises(CotTransportError):
        adapter.publish_tracks([DRONE])


def test_fetch_keeps_the_latest_report_per_uid():
    older = event_xml(uid="N1", lat="40.0", time=NOW - timedelta(seconds=5))
    newer = event_xml(uid="N1", lat="41.0")
    other = event_xml(uid="N2")
    adapter, _ = _adapter(newer, older, other)  # arrives out of order
    tracks = {t.track_id: t for t in adapter.fetch_tracks()}
    assert set(tracks) == {"N1", "N2"}
    assert tracks["N1"].lat_deg == 41.0


def test_stale_events_are_ignored():
    adapter, _ = _adapter(event_xml(uid="old", time=NOW - timedelta(minutes=5), stale_after=60))
    assert adapter.fetch_tracks() == ()


def test_tracks_drop_out_after_the_window_or_their_stale_time():
    now = [NOW_SEC]
    adapter, transport = _adapter(event_xml(uid="a", stale_after=30.0), now=lambda: now[0])
    assert len(adapter.fetch_tracks()) == 1
    now[0] += 31  # past the event's own stale time
    assert adapter.fetch_tracks() == ()
    transport.inbox = (event_xml(uid="b", stale_after=3600.0).encode(),)
    now[0] += 1
    assert len(adapter.fetch_tracks()) == 1
    now[0] += TRACK_WINDOW_SEC + 1  # not heard from for longer than the window
    assert adapter.fetch_tracks() == ()


def test_our_own_echoed_events_are_ignored():
    adapter, transport = _adapter()
    adapter.publish_tracks([DRONE])
    transport.inbox = (track_to_cot(DRONE, NOW).encode(),)
    assert adapter.fetch_tracks() == ()


def test_bad_events_are_counted_and_skipped():
    adapter, _ = _adapter("garbage", event_xml(cot_type="b-m-p-s-m"), event_xml(uid="ok"))
    assert [t.track_id for t in adapter.fetch_tracks()] == ["ok"]
    assert adapter.rejected_count == 2


def test_tasks_are_polled_once_and_deduplicated():
    adapter, transport = _adapter(task_xml(), task_xml(), event_xml())
    tasks = adapter.poll_tasks()
    assert [(t.task_id, t.asset_id, t.kind) for t in tasks] == [("task-1", "uas-1", "investigate")]
    transport.inbox = (task_xml().encode(),)  # TAK re-sends; act on it once
    assert adapter.poll_tasks() == ()


def test_tasks_for_other_assets_are_ignored():
    adapter, _ = _adapter(
        task_xml(dest="uas-9"), task_xml(dest="uas-1", uid="t2"), assets=frozenset({"uas-1"})
    )
    assert [t.task_id for t in adapter.poll_tasks()] == ["t2"]


def test_task_queue_is_bounded():
    inbox = [task_xml(uid=f"t{i}") for i in range(MAX_QUEUED_TASKS + 5)]
    adapter, _ = _adapter(*inbox)
    assert len(adapter.poll_tasks()) == MAX_QUEUED_TASKS


def test_custom_task_type():
    xml = event_xml(uid="k", cot_type="t-x-i", detail='<marti><dest callsign="uas-1"/></marti>')
    adapter, _ = _adapter(xml, task_type="t-x-i")
    assert [t.task_id for t in adapter.poll_tasks()] == ["k"]


def test_close_closes_the_transport():
    adapter, transport = _adapter()
    adapter.close()
    assert transport.closed
