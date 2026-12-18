"""The CoT endpoints and live rehearsal output, with a fake transport (no network)."""

import asyncio
import xml.etree.ElementTree as ET

import pytest
from cot_fixtures import NOW_SEC, FakeTransport, event_xml, task_xml
from fastapi.testclient import TestClient
from test_cot_decode_errors import BILLION_LAUGHS

from sortie.adapters.cot import AltitudeReference, CotTransportError
from sortie.adapters.cot.transport import CotEndpoint
from sortie.cot_publisher import CotConfig, RehearsalPublisher, rehearsal_adapter
from sortie.cot_routes import CotRuntime
from sortie.server import create_app

UDP = CotEndpoint("udp", "239.2.3.1", 6969)
VEHICLE = {
    "assetId": "uas-1",
    "latDeg": 40.41,
    "lonDeg": -86.93,
    "altM": 120,
    "headingDeg": 90,
    "speedMps": 15,
    "batteryFrac": 0.9,
}


async def _no_sleep(_delay_sec: float) -> None:
    await asyncio.sleep(0)


OFF = CotConfig()


def _client(publisher=None, config=OFF) -> TestClient:
    runtime = CotRuntime(config=config, publisher=publisher)
    return TestClient(create_app(sleep=_no_sleep, clock=lambda: NOW_SEC, cot=runtime))


def _publisher(transport: FakeTransport, clock=lambda: 0.0) -> RehearsalPublisher:
    adapter = rehearsal_adapter(transport, AltitudeReference())
    return RehearsalPublisher(adapter, clock=clock)


def test_status_when_off():
    body = _client().get("/api/cot/status").json()
    assert body == {
        "enabled": False,
        "transport": None,
        "host": None,
        "port": None,
        "multicast": False,
        "maxRateHz": None,
        "sentCount": 0,
        "lastError": None,
        "configError": None,
    }


def test_status_reports_a_config_error():
    body = _client(config=CotConfig(error="CoT output is off: bad")).get("/api/cot/status").json()
    assert body["enabled"] is False and body["configError"] == "CoT output is off: bad"


def test_status_when_multicast():
    body = (
        _client(_publisher(FakeTransport()), CotConfig(endpoint=UDP)).get("/api/cot/status").json()
    )
    assert body["enabled"] and body["transport"] == "udp" and body["multicast"]
    assert (body["host"], body["port"], body["maxRateHz"]) == ("239.2.3.1", 6969, 1.0)


def test_preview_returns_the_xml_sortie_would_send():
    response = _client().post("/api/cot/preview", json={"vehicle": VEHICLE})
    assert response.status_code == 200
    body = response.json()
    assert body["uid"] == "sortie-uas-1" and body["type"] == "a-f-A-M-F-Q"
    root = ET.fromstring(body["xml"])
    assert root.get("how") == "m-s" and root.get("time") == "2026-12-17T15:00:00.000Z"
    assert "SIMULATED" in root.find("detail/remarks").text


def test_preview_as_a_real_drone_uses_gps_how():
    body = _client().post("/api/cot/preview", json={"vehicle": VEHICLE, "simulated": False}).json()
    root = ET.fromstring(body["xml"])
    assert root.get("how") == "m-g" and root.find("detail/remarks") is None


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], "must be a JSON object"),
        ({}, "vehicle must be a JSON object"),
        ({"vehicle": {**VEHICLE, "latDeg": 95}}, "latDeg must be between"),
        ({"vehicle": {**VEHICLE, "altM": "high"}}, "altM must be a number"),
        ({"vehicle": {**VEHICLE, "assetId": 7}}, "assetId must be a string"),
        ({"vehicle": {**VEHICLE, "assetId": "a\u0000"}}, "control characters"),
        ({"vehicle": {**VEHICLE, "batteryFrac": True}}, "batteryFrac must be a number"),
        ({"vehicle": VEHICLE, "simulated": "yes"}, "simulated must be true or false"),
    ],
)
def test_preview_rejects_bad_input(body, message):
    response = _client().post("/api/cot/preview", json=body)
    assert response.status_code == 422 and message in response.json()["detail"]


def test_preview_not_json_is_400():
    response = _client().post("/api/cot/preview", content=b"{nope")
    assert response.status_code == 400


def test_ingest_track():
    response = _client().post("/api/cot/ingest", json={"xml": event_xml()})
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "track" and body["event"]["type"] == "a-n-A-C-F"
    assert body["track"]["trackId"] == "ANDROID-1" and body["track"]["kind"] == "aircraft"
    assert body["track"]["speedMps"] == 50.0 and body["event"]["callsign"] == "N123"


def test_ingest_task_without_mission_just_parses_it():
    body = _client().post("/api/cot/ingest", json={"xml": task_xml()}).json()
    assert body["kind"] == "task" and body["replan"] is None
    assert body["task"] == {
        "taskId": "task-1",
        "assetId": "uas-1",
        "kind": "investigate",
        "target": {"latDeg": 40.42, "lonDeg": -86.95},
        "remarks": None,
    }


def test_ingest_task_with_mission_returns_a_verified_replan(mission_json):
    payload = {"xml": task_xml(), "mission": mission_json, "missionTSec": 100}
    body = _client().post("/api/cot/ingest", json=payload).json()
    replan = body["replan"]
    assert replan["assetId"] == "uas-1" and replan["insertedIndex"] == 1
    assert replan["feasible"] and replan["outcome"] == "complete" and replan["reason"] is None
    waypoints = replan["route"]["waypoints"]
    assert len(waypoints) == 4 and waypoints[1]["latDeg"] == 40.42
    assert replan["addedDistanceM"] > 0 and replan["addedTimeSec"] > 0


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"xml": "<event"}, "not well-formed"),
        ({"xml": BILLION_LAUGHS}, "DTD or entity"),
        ({"xml": ""}, "xml string"),
        ({"xml": 5}, "xml string"),
        ({"xml": "x" * 70000}, "larger than 64 KB"),
        ({"xml": event_xml(cot_type="b-m-p-s-m")}, "not a position report"),
        ({"xml": event_xml(stale_after=-3600)}, "stale"),
        ({"xml": task_xml(dest="uas-9"), "mission": "m"}, "mission must be a JSON object"),
        ({"xml": task_xml(), "missionTSec": -1}, "missionTSec must be between"),
    ],
)
def test_ingest_rejects_bad_events(payload, message):
    response = _client().post("/api/cot/ingest", json=payload)
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_ingest_task_for_unknown_asset_is_422(mission_json):
    payload = {"xml": task_xml(dest="uas-9"), "mission": mission_json}
    response = _client().post("/api/cot/ingest", json=payload)
    assert response.status_code == 422 and "no route for uas-9" in response.json()["detail"]


def test_ingest_not_json_is_400():
    assert _client().post("/api/cot/ingest", content=b"<event/>").status_code == 400


def test_ingest_server_fault_is_500(mission_json, monkeypatch):
    monkeypatch.setattr("sortie.cot_routes.check_replan", _boom)
    payload = {"xml": task_xml(), "mission": mission_json}
    assert _client().post("/api/cot/ingest", json=payload).status_code == 500


def _boom(*_args):
    raise RuntimeError("boom")


def test_json_task_endpoint_replans(mission_json):
    task = {
        "taskId": "L-1",
        "assetId": "uas-1",
        "kind": "investigate",
        "target": {"latDeg": 40.42, "lonDeg": -86.95},
    }
    body = _client().post("/api/task", json={"task": task, "mission": mission_json}).json()
    assert body["task"]["taskId"] == "L-1" and body["replan"]["feasible"]


@pytest.mark.parametrize(
    ("payload", "status", "message"),
    [
        ({"task": {"kind": "strike"}}, 422, 'task.kind must be "investigate"'),
        ({"task": {"kind": "investigate"}}, 422, "task.target must be a JSON object"),
        (
            {
                "task": {
                    "kind": "investigate",
                    "taskId": "t",
                    "assetId": "uas-1",
                    "target": {"latDeg": 40.42, "lonDeg": -86.95},
                }
            },
            422,
            "needs a mission",
        ),
    ],
)
def test_json_task_endpoint_validates(payload, status, message):
    response = _client().post("/api/task", json=payload)
    assert response.status_code == status and message in response.json()["detail"]


def test_json_task_endpoint_bad_json_and_fault(mission_json, monkeypatch):
    assert _client().post("/api/task", content=b"x").status_code == 400
    monkeypatch.setattr("sortie.cot_routes.check_replan", _boom)
    task = {
        "taskId": "L",
        "assetId": "uas-1",
        "kind": "investigate",
        "target": {"latDeg": 40.42, "lonDeg": -86.95},
    }
    response = _client().post("/api/task", json={"task": task, "mission": mission_json})
    assert response.status_code == 500


def _rehearse(client, mission_json) -> list[dict]:
    messages = []
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 10})
        while (message := ws.receive_json())["type"] == "frame":
            messages.append(message)
    return messages


def test_rehearsal_publishes_cot_rate_limited(mission_json):
    ticks = iter(range(100_000))
    transport = FakeTransport()
    publisher = _publisher(transport, clock=lambda: next(ticks) * 0.1)  # 0.1 s per frame
    frames = _rehearse(_client(publisher, CotConfig(endpoint=UDP)), mission_json)
    assert transport.sent, "nothing was published"
    roots = [ET.fromstring(p) for p in transport.sent]
    assert {r.get("uid") for r in roots} == {"sortie-uas-1", "sortie-route-2"}
    assert all(r.get("how") == "m-s" for r in roots)
    per_drone = sum(r.get("uid") == "sortie-uas-1" for r in roots)
    assert per_drone == pytest.approx(len(frames) / 10, abs=1)  # 1 Hz of 10 frames a second


def test_rehearsal_keeps_streaming_when_cot_output_fails(mission_json):
    transport = FakeTransport(fail_with=CotTransportError("TAK down"))
    publisher = _publisher(transport)
    client = _client(publisher, CotConfig(endpoint=UDP))
    frames = _rehearse(client, mission_json)
    assert len(frames) > 2
    assert client.get("/api/cot/status").json()["lastError"] == "TAK down"


def test_rehearsal_without_cot_sends_nothing(mission_json):
    assert len(_rehearse(_client(), mission_json)) > 2


def test_default_app_reads_env_and_survives_socket_failure(monkeypatch):
    monkeypatch.setenv("SORTIE_COT_URL", "udp://127.0.0.1:9")
    app = create_app(sleep=_no_sleep)
    assert TestClient(app).get("/api/cot/status").json()["enabled"] is True

    def no_sockets(_config):
        raise OSError("no sockets for you")

    monkeypatch.setattr("sortie.server.open_publisher", no_sockets)
    body = TestClient(create_app(sleep=_no_sleep)).get("/api/cot/status").json()
    assert body["enabled"] is False and "no sockets for you" in body["configError"]
