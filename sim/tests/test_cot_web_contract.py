"""The browser's "Simulate incoming task" CoT (web/src/connect/taskCot.ts) parses here.

fixtures/web-task.xml is also checked byte-for-byte against the TypeScript builder in
web/src/connect/taskCot.test.ts, so the two sides can't drift apart silently.
"""

from pathlib import Path

from sortie.adapters.cot import AltitudeReference, event_to_task, parse_event
from sortie.adapters.cot.mapping import HOW_HUMAN_ENTERED, TYPE_INVESTIGATE_TASK

WEB_TASK = Path(__file__).parent / "fixtures" / "web-task.xml"


def test_web_task_becomes_an_investigate_task():
    event = parse_event(WEB_TASK.read_bytes())
    assert (event.cot_type, event.how) == (TYPE_INVESTIGATE_TASK, HOW_HUMAN_ENTERED)
    assert (event.stale - event.time).total_seconds() == 600
    task = event_to_task(event, AltitudeReference())
    assert (task.task_id, task.asset_id, task.kind) == ("web-task-1", "uas-1", "investigate")
    assert (task.target.lat_deg, task.target.lon_deg) == (40.42, -86.95)
