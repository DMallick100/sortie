from sortie.adapters import Adapter, LogAdapter
from sortie.domain import Task, Track, TrackKind, Waypoint


def _track(track_id: str, kind: TrackKind = TrackKind.FRIENDLY_UAS) -> Track:
    return Track(track_id=track_id, kind=kind, lat_deg=40.41, lon_deg=-86.93, alt_m=120, t_sec=0)


def test_log_adapter_satisfies_adapter_protocol():
    assert isinstance(LogAdapter(), Adapter)


def test_publish_accumulates_without_mutating_input():
    adapter = LogAdapter()
    batch = [_track("uas-1")]
    adapter.publish_tracks(batch)
    adapter.publish_tracks([_track("uas-2")])
    assert [t.track_id for t in adapter.published] == ["uas-1", "uas-2"]
    assert len(batch) == 1


def test_fetch_returns_configured_external_tracks():
    aircraft = _track("N123", TrackKind.AIRCRAFT)
    assert LogAdapter(external_tracks=[aircraft]).fetch_tracks() == (aircraft,)


def test_poll_tasks_drains_queue_once():
    task = Task(
        task_id="t1", asset_id="uas-1", kind="investigate", target=Waypoint(40.42, -86.92, 150, 60)
    )
    adapter = LogAdapter(queued_tasks=[task])
    assert adapter.poll_tasks() == (task,)
    assert adapter.poll_tasks() == ()
