import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from sortie.server import UNEXPECTED_ERROR, create_app

STOP_TEST_DELAY_SEC = 0.01


async def _no_sleep(_delay_sec: float) -> None:
    await asyncio.sleep(0)


async def _short_sleep(_delay_sec: float) -> None:
    await asyncio.sleep(STOP_TEST_DELAY_SEC)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(sleep=_no_sleep))


def _receive_until_closed(ws) -> list[dict]:
    messages = []
    try:
        while True:
            messages.append(ws.receive_json())
    except WebSocketDisconnect:
        return messages


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_rehearsal_streams_frames_then_done(client, mission_json):
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 10})
        messages = _receive_until_closed(ws)

    frames = [m for m in messages if m["type"] == "frame"]
    times = [f["tSec"] for f in frames]
    assert times == sorted(times) and len(frames) > 2
    assert messages[-1]["type"] == "done"
    assert all(v["status"] == "complete" for v in frames[-1]["vehicles"])
    assert {s["assetId"] for s in messages[-1]["summary"]} == {"uas-1", "route-2"}
    assert all(s["distanceFlownM"] > 0 for s in messages[-1]["summary"])


def test_invalid_mission_gets_error_message_not_a_crash(client):
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": {"name": "x", "routes": [{"assetId": "a"}]}})
        messages = _receive_until_closed(ws)
    assert len(messages) == 1
    assert messages[0]["type"] == "error"
    assert "Invalid mission" in messages[0]["message"]


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "pause"},
        {"type": "start", "mission": {"name": "x", "routes": []}},
        {"type": "start", "mission": {"name": "x", "routes": []}, "speed": -1},
    ],
)
def test_bad_start_messages_get_error(client, payload):
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json(payload)
        assert ws.receive_json()["type"] == "error"


def test_non_json_and_binary_start_get_error(client):
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_text("hello")
        assert ws.receive_json() == {"type": "error", "message": "Message is not valid JSON"}
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_bytes(b"\x00")
        assert "binary" in ws.receive_json()["message"]


def test_server_still_works_after_a_bad_request(client, mission_json):
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_text("garbage")
        ws.receive_json()
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 50})
        assert _receive_until_closed(ws)[-1]["type"] == "done"


def test_stop_closes_the_stream_early(mission_json):
    slow = TestClient(create_app(sleep=_short_sleep))
    with slow.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 10})
        assert ws.receive_json()["type"] == "frame"
        ws.send_json({"type": "stop"})
        messages = _receive_until_closed(ws)
    # A few frames may already be in flight, but nowhere near the full run, and no "done".
    assert all(m["type"] == "frame" for m in messages)
    assert len(messages) < 50


def test_invalid_control_message_ends_with_error(mission_json):
    slow = TestClient(create_app(sleep=_short_sleep))
    with slow.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 10})
        ws.receive_json()
        ws.send_json({"type": "speed", "speed": "fast"})
        messages = _receive_until_closed(ws)
    assert messages[-1] == {"type": "error", "message": "Speed must be a number"}


def test_client_disconnect_mid_stream_is_handled(mission_json):
    slow = TestClient(create_app(sleep=_short_sleep))
    with slow.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json, "speed": 10})
        ws.receive_json()
    # Leaving the block disconnects; the server must not raise. A fresh session still works.
    with slow.websocket_connect("/ws/rehearse") as ws:
        ws.send_text("{}")
        assert ws.receive_json()["type"] == "error"


def test_unexpected_failure_is_reported_not_crashed(client, mission_json, monkeypatch):
    def explode(_mission):
        raise RuntimeError("engine bug")

    monkeypatch.setattr("sortie.server.simulate", explode)
    with client.websocket_connect("/ws/rehearse") as ws:
        ws.send_json({"type": "start", "mission": mission_json})
        message = ws.receive_json()
    assert message == {"type": "error", "message": UNEXPECTED_ERROR}
