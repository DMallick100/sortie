"""GET /api/traffic and POST /api/deconflict: validation, happy paths, and failures."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from scenarios import LAUNCH_SEC, aircraft, head_on

from sortie.airspace_request import mission_bbox, parse_bbox, parse_deconflict_request
from sortie.credits import CreditUsage
from sortie.mission_io import mission_from_dict
from sortie.protocol import ProtocolError
from sortie.server import create_app
from sortie.traffic import BoundingBox, TrafficSnapshot

GOOD_BOX = {"lamin": "40.0", "lomin": "-87.5", "lamax": "41.0", "lomax": "-86.5"}


class FakeTraffic:
    """Stands in for OpenSky: returns fixed aircraft and records the boxes it was asked for."""

    def __init__(self, snapshot: TrafficSnapshot) -> None:
        self.snapshot = snapshot
        self.boxes: list[BoundingBox] = []

    def fetch(self, bbox: BoundingBox) -> TrafficSnapshot:
        self.boxes.append(bbox)
        return self.snapshot

    def credit_usage(self) -> CreditUsage:
        return CreditUsage(used_today_estimate=7, remaining=393)


class BrokenTraffic:
    def fetch(self, bbox: BoundingBox) -> TrafficSnapshot:
        raise RuntimeError("boom")


def make_client(planes=(), source="live"):
    fake = FakeTraffic(TrafficSnapshot(source=source, time_sec=LAUNCH_SEC, aircraft=planes))
    return TestClient(create_app(traffic=fake, clock=lambda: LAUNCH_SEC)), fake


def test_traffic_endpoint_returns_camel_case_aircraft_and_source():
    plane = aircraft(40.4, -86.9, None, None, None, callsign=None, vertical_rate=None)
    client, fake = make_client((plane,), source="recorded")
    response = client.get("/api/traffic", params=GOOD_BOX)

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "recorded" and body["snapshotTimeSec"] == LAUNCH_SEC
    assert body["bbox"] == {"lamin": 40.0, "lomin": -87.5, "lamax": 41.0, "lomax": -86.5}
    assert body["aircraft"] == [
        {
            "icao24": "abc123",
            "callsign": None,
            "latDeg": 40.4,
            "lonDeg": -86.9,
            "altM": None,
            "groundSpeedMps": None,
            "trackDeg": None,
            "verticalRateMps": None,
            "onGround": False,
            "positionTimeSec": LAUNCH_SEC,
        }
    ]
    assert fake.boxes == [BoundingBox(40.0, -87.5, 41.0, -86.5)]
    assert body["credits"] == {"usedTodayEstimate": 7, "remaining": 393, "dailyLimit": 400}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"lamin": None}, "Missing query parameter lamin"),
        ({"lomax": "east"}, "lomax must be a number"),
        ({"lamin": "nan"}, "lamin must be a finite number"),
        ({"lamin": "42"}, "lamin < lamax"),
        ({"lomin": "-200"}, "Longitudes"),
        ({"lamin": "20", "lamax": "40", "lomin": "-90", "lomax": "-69.9"}, "at most 400 square"),
        ({"lomin": "170", "lomax": "-170"}, "lomin < lomax"),  # crosses the 180th meridian
        ({"lamin": "-91"}, "Latitudes"),
    ],
)
def test_traffic_endpoint_rejects_bad_boxes(overrides, message):
    client, fake = make_client()
    params = {k: v for k, v in {**GOOD_BOX, **overrides}.items() if v is not None}
    response = client.get("/api/traffic", params=params)
    assert response.status_code == 422 and message in response.json()["detail"]
    assert fake.boxes == []


@pytest.mark.parametrize(
    "box",
    [
        {"lamin": "20", "lomin": "-90", "lamax": "40", "lomax": "-70"},  # exactly 400 sq deg
        {"lamin": "37", "lomin": "-122.5", "lamax": "38", "lomax": "-121.5"},  # San Jose
        {"lamin": "-90", "lomin": "179", "lamax": "-89", "lomax": "180"},  # edges of the globe
    ],
)
def test_traffic_boxes_up_to_400_square_degrees_anywhere_are_accepted(box):
    assert parse_bbox(box).area_sq_deg <= 400


def test_traffic_box_limit_counts_the_widened_grid_box():
    # 399.96 sq deg as asked, but 400.4 once widened to the 0.1 degree cache grid.
    with pytest.raises(ProtocolError, match="at most 400"):
        parse_bbox({"lamin": "20.01", "lomin": "-90", "lamax": "40.01", "lomax": "-70.01"})


def test_traffic_endpoint_hides_provider_faults_behind_a_500():
    client = TestClient(create_app(traffic=BrokenTraffic()))
    response = client.get("/api/traffic", params=GOOD_BOX)
    assert response.status_code == 500 and "unexpected error" in response.json()["detail"]


def test_deconflict_finds_the_zone_conflict_and_a_verified_detour(mission_json):
    client, fake = make_client()
    response = client.post("/api/deconflict", json={"mission": mission_json})

    assert response.status_code == 200
    body = response.json()
    assert body["launchTimeUtc"] == datetime.fromtimestamp(LAUNCH_SEC, UTC).isoformat()
    assert body["traffic"]["source"] == "live" and body["traffic"]["aircraftCount"] == 0
    assert body["separation"]["aircraft"] == {"horizontalM": 1000.0, "verticalM": 150.0}
    [conflict] = body["conflicts"]
    assert (conflict["kind"], conflict["assetId"], conflict["other"]) == (
        "zone",
        "uas-1",
        "stadium-tfr",
    )
    closest_keys = {"tSec", "horizontalM", "verticalM", "latDeg", "lonDeg", "altM"}
    assert set(conflict["closest"]) == closest_keys
    [fix] = body["resolutions"]
    assert fix["kinds"] == ["detour"] and fix["description"].startswith("Detour uas-1 around")
    assert fix["route"]["assetId"] == "uas-1" and fix["route"]["launchDelaySec"] == 0
    assert body["unresolved"] == []
    assert fake.boxes == [mission_bbox(mission_from_dict(mission_json))]


def test_deconflict_with_traffic_reports_aircraft_conflicts(mission_json):
    sample = mission_from_dict(mission_json)
    start = sample.routes[1].waypoints[0]  # route-2 flies east at 0 m from here
    plane = aircraft(start.lat_deg, start.lon_deg, 50.0, 90.0, 15.0, callsign="N123")
    client, _ = make_client((plane,))
    body = client.post("/api/deconflict", json={"mission": mission_json}).json()
    traffic = [c for c in body["conflicts"] if c["kind"] == "aircraft"]
    # uas-1 launches 70 m above it and about 370 m away, so it conflicts too.
    assert [(c["assetId"], c["other"]) for c in traffic] == [("uas-1", "N123"), ("route-2", "N123")]
    assert traffic[1]["predictionAgeSec"] == 0
    assert any(r["assetId"] == "route-2" for r in body["resolutions"])


def test_deconflict_without_traffic_never_asks_for_it(mission_json):
    client, fake = make_client((head_on(),))
    body = client.post(
        "/api/deconflict", json={"mission": mission_json, "includeTraffic": False}
    ).json()
    assert body["traffic"] is None and fake.boxes == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"mission": None}, "needs a mission object"),
        ({"mission": {"name": "x", "routes": []}}, "no routes to fly"),
        ({"includeTraffic": "yes"}, "includeTraffic must be true or false"),
        ({"launchTimeUtc": 5}, "must be an ISO 8601 string"),
        ({"launchTimeUtc": "tomorrow"}, "not a valid ISO 8601"),
        ({"launchTimeUtc": "2027-01-15T08:00:00"}, "needs a timezone"),
        ({"launchTimeUtc": "2020-01-01T00:00:00Z"}, "within 15 minutes before"),
        ({"groundElevationM": "high"}, "groundElevationM must be a number"),
        ({"groundElevationM": 9000}, "groundElevationM must be between"),
    ],
)
def test_deconflict_rejects_invalid_requests(mission_json, overrides, message):
    client, _ = make_client()
    response = client.post("/api/deconflict", json={"mission": mission_json, **overrides})
    assert response.status_code == 422 and message in response.json()["detail"]


def test_deconflict_rejects_non_json_and_hides_faults(mission_json):
    client, _ = make_client()
    response = client.post(
        "/api/deconflict", content=b"{nope", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    broken = TestClient(create_app(traffic=BrokenTraffic(), clock=lambda: LAUNCH_SEC))
    assert broken.post("/api/deconflict", json={"mission": mission_json}).status_code == 500


def test_launch_time_parses_with_timezone_and_defaults_to_now(mission_json):
    later = datetime.fromtimestamp(LAUNCH_SEC + 3600, UTC).isoformat().replace("+00:00", "Z")
    parsed = parse_deconflict_request({"mission": mission_json, "launchTimeUtc": later}, LAUNCH_SEC)
    assert parsed.launch_sec == LAUNCH_SEC + 3600 and parsed.include_traffic
    assert parse_deconflict_request({"mission": mission_json}, LAUNCH_SEC).launch_sec == LAUNCH_SEC


def test_a_mission_too_spread_out_for_one_traffic_request_is_rejected(mission_json):
    far = {"latDeg": 45.0, "lonDeg": -80.0, "altM": 100, "tSec": 9999}
    mission_json["routes"][0]["waypoints"].append(far)
    with pytest.raises(ProtocolError, match="too spread out"):
        parse_deconflict_request({"mission": mission_json}, LAUNCH_SEC)
    ok = parse_deconflict_request({"mission": mission_json, "includeTraffic": False}, LAUNCH_SEC)
    assert not ok.include_traffic


def test_mission_bbox_adds_the_margin_and_clamps(mission_json):
    box = mission_bbox(mission_from_dict(mission_json), margin_deg=1.0)
    assert box.lamin == pytest.approx(40.41 - 1) and box.lamax == pytest.approx(40.445 + 1)
    assert box.lomin == pytest.approx(-86.94 - 1) and box.lomax == pytest.approx(-86.91 + 1)
    assert mission_bbox(mission_from_dict(mission_json), margin_deg=100).lamax == 90
