import json

import pytest

from sortie.mission_io import MissionFormatError
from sortie.protocol import (
    DEFAULT_SPEED,
    Command,
    CommandKind,
    ProtocolError,
    parse_command,
    parse_speed,
    parse_start,
)


def _start(mission, **extra) -> str:
    return json.dumps({"type": "start", "mission": mission, **extra})


def test_parse_start_reads_mission_and_speed(mission_json):
    request = parse_start(_start(mission_json, speed=50))
    assert request.mission.name == "KLAF survey"
    assert request.speed == 50.0


def test_parse_start_defaults_speed(mission_json):
    assert parse_start(_start(mission_json)).speed == DEFAULT_SPEED


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("not json", "not valid JSON"),
        ("[1, 2]", "JSON object"),
        ('{"type": "pause"}', "first message"),
        ('{"type": "start"}', "mission object"),
        ('{"type": "start", "mission": "x"}', "mission object"),
    ],
)
def test_parse_start_rejects_bad_envelopes(raw, fragment):
    with pytest.raises(ProtocolError, match=fragment):
        parse_start(raw)


def test_parse_start_rejects_malformed_mission():
    with pytest.raises(MissionFormatError):
        parse_start(_start({"name": "x", "routes": [{"assetId": "a"}]}))


def test_parse_start_rejects_mission_without_routes():
    with pytest.raises(ProtocolError, match="no routes"):
        parse_start(_start({"name": "x", "routes": []}))


def test_parse_start_rejects_short_route(mission_json):
    route = {**mission_json["routes"][0], "waypoints": mission_json["routes"][0]["waypoints"][:1]}
    with pytest.raises(ProtocolError, match="at least 2 waypoints"):
        parse_start(_start({**mission_json, "routes": [route]}))


def test_parse_start_rejects_duplicate_asset_ids(mission_json):
    route = mission_json["routes"][0]
    with pytest.raises(ProtocolError, match="unique"):
        parse_start(_start({**mission_json, "routes": [route, route]}))


@pytest.mark.parametrize("bad", [None, "10", True, 0, -5, 0.01, 5000, float("nan"), float("inf")])
def test_parse_speed_rejects_out_of_range_or_non_numbers(bad):
    with pytest.raises(ProtocolError):
        parse_speed(bad)


def test_parse_speed_accepts_ints_and_floats():
    assert parse_speed(1) == 1.0
    assert parse_speed(12.5) == 12.5


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"type": "pause"}', Command(CommandKind.PAUSE)),
        ('{"type": "resume"}', Command(CommandKind.RESUME)),
        ('{"type": "stop"}', Command(CommandKind.STOP)),
        ('{"type": "speed", "speed": 50}', Command(CommandKind.SPEED, speed=50.0)),
    ],
)
def test_parse_command(raw, expected):
    assert parse_command(raw) == expected


@pytest.mark.parametrize(
    "raw", ['{"type": "explode"}', '{"type": "speed"}', '{"type": "disconnect"}', "nope"]
)
def test_parse_command_rejects_unknown_or_invalid(raw):
    with pytest.raises(ProtocolError):
        parse_command(raw)
