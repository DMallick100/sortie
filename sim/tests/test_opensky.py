"""OpenSky client: live answers, cache, 429 back-off, and the recorded fallback (httpx mocked)."""

import httpx
import pytest

from sortie.credits import CreditUsage
from sortie.opensky import (
    BAD_RESPONSE,
    CACHE_TTL_SEC,
    RATE_LIMITED,
    REMAINING_HEADER,
    RETRY_AFTER_HEADER,
    UNAVAILABLE,
    USER_AGENT,
    OpenSkyClient,
    snap_to_grid,
)
from sortie.traffic import OUTSIDE_RECORDED, BoundingBox

BOX = BoundingBox(39.43, -87.94, 41.45, -85.91)
LIVE_BODY = {
    "time": 1_800_000_000,
    "states": [
        ["a1b2c3", "N1 ", "US", 1_800_000_000, 0, -86.9, 40.4, 300.0, False, 50.0]
        + [90.0, 0.0, None, 310.0, None, False, 0]
    ],
}


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


def client_with(handler):
    calls = []

    def record(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    clock = FakeClock()
    http = httpx.Client(transport=httpx.MockTransport(record), headers={"User-Agent": USER_AGENT})
    return OpenSkyClient(http=http, clock=clock), calls, clock


def test_live_answer_is_labeled_live_and_sends_only_a_generic_user_agent():
    client, calls, _ = client_with(lambda _: httpx.Response(200, json=LIVE_BODY))
    snap = client.fetch(BOX)
    assert snap.source == "live" and snap.notice is None and snap.time_sec == 1_800_000_000
    assert [a.callsign for a in snap.aircraft] == ["N1"]
    request = calls[0]
    assert request.headers["user-agent"] == "sortie/0.1"
    assert "authorization" not in request.headers
    assert dict(request.url.params) == {
        "lamin": "39.4",
        "lomin": "-88.0",
        "lamax": "41.5",
        "lomax": "-85.9",
    }


@pytest.mark.parametrize(
    ("handler", "notice"),
    [
        (lambda _: httpx.Response(500), UNAVAILABLE),
        (lambda _: httpx.Response(200, text="<html>oops"), BAD_RESPONSE),
        (lambda _: httpx.Response(200, json={"nope": 1}), BAD_RESPONSE),
    ],
)
def test_bad_answers_fall_back_to_the_recorded_snapshot(handler, notice):
    client, _, _ = client_with(handler)
    snap = client.fetch(BOX)
    assert snap.source == "recorded" and snap.notice == notice and snap.aircraft


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
def test_timeouts_and_network_errors_fall_back_without_raising(error):
    def fail(request):
        raise error

    client, _, _ = client_with(fail)
    snap = client.fetch(BOX)
    assert snap.source == "recorded" and snap.notice == UNAVAILABLE


def test_rate_limit_backs_off_for_the_time_opensky_asks():
    client, calls, clock = client_with(
        lambda _: httpx.Response(429, headers={RETRY_AFTER_HEADER: "120"})
    )
    assert client.fetch(BOX).notice == RATE_LIMITED
    clock.now += 60  # past the cache, still inside the back-off: no new request
    assert client.fetch(BOX).notice == RATE_LIMITED
    assert len(calls) == 1
    clock.now += 61
    client.fetch(BOX)
    assert len(calls) == 2


@pytest.mark.parametrize("header", ["soon", "-5", "nan"])
def test_unreadable_retry_after_uses_a_default(header):
    client, calls, clock = client_with(
        lambda _: httpx.Response(429, headers={RETRY_AFTER_HEADER: header})
    )
    client.fetch(BOX)
    clock.now += 30
    client.fetch(BOX)
    assert len(calls) == 1


def test_answers_are_cached_briefly_per_box():
    client, calls, clock = client_with(lambda _: httpx.Response(200, json=LIVE_BODY))
    first = client.fetch(BOX)
    assert client.fetch(BoundingBox(39.45, -87.92, 41.42, -85.95)) is first  # same grid box
    clock.now += CACHE_TTL_SEC + 0.1
    client.fetch(BOX)
    assert len(calls) == 2


def test_snap_to_grid_only_ever_grows_the_box():
    assert snap_to_grid(BoundingBox(40.41, -86.99, 40.44, -86.91)) == BoundingBox(
        40.4, -87.0, 40.5, -86.9
    )
    assert snap_to_grid(BoundingBox(89.95, 179.95, 90, 180)) == BoundingBox(89.9, 179.9, 90, 180)


@pytest.mark.parametrize(
    "box",
    [BoundingBox(37.0, -122.5, 38.0, -121.5), BoundingBox(20.5, -89.5, 40.5, -69.5)],
)
def test_snap_to_grid_leaves_the_web_apps_half_degree_boxes_alone(box):
    assert snap_to_grid(box) == box


SAN_JOSE = BoundingBox(37.0, -122.5, 38.0, -121.5)
TWO_PLANES = {
    "time": 1_800_000_000,
    "states": [
        ["a1b2c3", "N1 ", "US", 1_800_000_000, 0, -86.9, 40.4, 300.0, False, 50.0]
        + [90.0, 0.0, None, 310.0, None, False, 0],
        ["d4e5f6", "N2 ", "US", 1_800_000_000, 0, -80.0, 35.0, 300.0, False, 50.0]
        + [90.0, 0.0, None, 310.0, None, False, 0],
    ],
}


def test_cache_is_keyed_by_box():
    client, calls, _ = client_with(lambda _: httpx.Response(200, json=LIVE_BODY))
    client.fetch(BOX)
    client.fetch(SAN_JOSE)
    client.fetch(SAN_JOSE)
    client.fetch(BOX)
    assert [r.url.params["lamin"] for r in calls] == ["39.4", "37.0"]


def test_a_fresh_live_answer_for_a_bigger_box_serves_boxes_inside_it():
    client, calls, clock = client_with(lambda _: httpx.Response(200, json=TWO_PLANES))
    view = client.fetch(BoundingBox(30, -100, 45, -75))  # the map's viewport
    mission = client.fetch(BOX)  # "Check conflicts" inside it: no second request
    assert len(calls) == 1 and len(view.aircraft) == 2
    assert [a.callsign for a in mission.aircraft] == ["N1"] and mission.source == "live"
    clock.now += CACHE_TTL_SEC + 0.1
    client.fetch(BOX)
    assert len(calls) == 2


def test_recorded_answers_only_serve_their_own_box():
    client, calls, _ = client_with(lambda _: httpx.Response(500))
    client.fetch(BoundingBox(30, -100, 45, -75))
    client.fetch(BOX)
    assert len(calls) == 2


def test_outside_lafayette_the_fallback_is_empty_and_says_so():
    client, _, _ = client_with(lambda _: httpx.Response(500))
    snap = client.fetch(SAN_JOSE)
    assert snap.source == "recorded" and snap.aircraft == () and snap.notice == OUTSIDE_RECORDED


def test_credits_are_counted_by_area_tier_and_opensky_remaining_is_kept():
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=LIVE_BODY, headers={REMAINING_HEADER: "390"})

    client, _, _ = client_with(answer)
    client.fetch(SAN_JOSE)  # 1 sq deg: 1 credit
    client.fetch(BoundingBox(20, -90, 40, -70))  # 400 sq deg: 3 credits
    usage = client.credit_usage()
    assert (usage.used_today_estimate, usage.remaining) == (4, 390)


def test_a_rate_limited_answer_costs_nothing():
    client, _, _ = client_with(lambda _: httpx.Response(429))
    client.fetch(SAN_JOSE)
    assert client.credit_usage().used_today_estimate == 0


@pytest.mark.parametrize("header", ["lots", "-1"])
def test_unreadable_remaining_headers_are_ignored(header):
    client, _, _ = client_with(
        lambda _: httpx.Response(200, json=LIVE_BODY, headers={REMAINING_HEADER: header})
    )
    client.fetch(SAN_JOSE)
    assert client.credit_usage() == CreditUsage(used_today_estimate=1, remaining=None)
