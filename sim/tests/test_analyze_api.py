"""POST /api/analyze: request validation, the endpoint, and report serialization."""

import pytest
from fastapi.testclient import TestClient

from sortie.analysis_request import MAX_RUNS, parse_analyze_request
from sortie.protocol import ProtocolError
from sortie.server import create_app

SMALL_RUNS = 5


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_analyze_happy_path_returns_a_camel_case_report(client, mission_json):
    body = {"mission": mission_json, "preset": "contested", "runs": SMALL_RUNS, "seed": 1}
    response = client.post("/api/analyze", json=body)

    assert response.status_code == 200
    report = response.json()
    assert (report["preset"], report["runs"], report["seed"]) == ("contested", SMALL_RUNS, 1)
    assert 0 <= report["ci95"]["low"] <= report["successRate"] <= report["ci95"]["high"] <= 1
    assert [d["assetId"] for d in report["perDrone"]] == ["uas-1", "route-2"]
    assert [c["cause"] for c in report["causeCounts"]] == [
        "lost",
        "returned",
        "battery",
        "zone_violation",
        "incomplete",
    ]
    zone_hits = [p for p in report["failurePoints"] if p["cause"] == "zone_violation"]
    assert zone_hits and set(zone_hits[0]) == {"cause", "assetId", "latDeg", "lonDeg", "tSec"}
    assert report["meanFlightTimeSec"] > 0 and report["runtimeSec"] >= 0


def test_same_seed_gives_the_same_numbers_over_http(client, mission_json):
    body = {"mission": mission_json, "preset": "harsh", "runs": SMALL_RUNS, "seed": 9}
    first, second = (client.post("/api/analyze", json=body).json() for _ in range(2))
    first.pop("runtimeSec"), second.pop("runtimeSec")
    assert first == second


def test_defaults_are_nominal_100_runs_seed_1(mission_json):
    request = parse_analyze_request({"mission": mission_json})
    assert (request.preset, request.runs, request.seed) == ("nominal", 100, 1)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"runs": 0}, "runs must be between 1 and 1000"),
        ({"runs": MAX_RUNS + 1}, "runs must be between 1 and 1000"),
        ({"runs": 2.5}, "runs must be a whole number"),
        ({"runs": True}, "runs must be a whole number"),
        ({"preset": "apocalypse"}, "Unknown preset 'apocalypse'"),
        ({"seed": -1}, "seed must be between"),
        ({"mission": None}, "needs a mission object"),
        ({"mission": {"name": "x", "routes": []}}, "no routes to fly"),
        ({"mission": {"name": "x"}}, "Invalid mission JSON"),
    ],
)
def test_invalid_requests_get_422_with_a_clear_message(client, mission_json, overrides, message):
    body = {"mission": mission_json, "preset": "nominal", "runs": SMALL_RUNS, **overrides}
    response = client.post("/api/analyze", json=body)
    assert response.status_code == 422
    assert message in response.json()["detail"]


@pytest.mark.parametrize("content", [b"not json", b'{"runs": NaN}', b"\xff\xfe"])
def test_unparseable_body_gets_400(client, content):
    response = client.post(
        "/api/analyze", content=content, headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "The request body is not valid JSON"}


def test_body_must_be_an_object():
    with pytest.raises(ProtocolError, match="JSON object"):
        parse_analyze_request([1, 2])


def test_server_fault_gets_500_without_leaking_details(client, mission_json, monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr("sortie.server.run_batch", explode)
    response = client.post("/api/analyze", json={"mission": mission_json, "runs": 1})
    assert response.status_code == 500
    assert "secret" not in response.text
