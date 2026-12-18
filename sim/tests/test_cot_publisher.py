"""CoT output config from the environment, the 1 Hz rate limit, and error handling."""

import pytest
from cot_fixtures import FakeTransport

from sortie.adapters.cot import CotAdapter, CotError, CotTransportError
from sortie.adapters.cot.mapping import GEOID_UNDULATION_KLAF_M
from sortie.adapters.cot.transport import CotEndpoint
from sortie.cot_publisher import (
    CotConfig,
    RehearsalPublisher,
    cot_config_from_env,
    due_assets,
    open_publisher,
)
from sortie.engine import Frame
from sortie.vehicle import Status, VehicleState


def _frame(t_sec: float, *ids: str) -> Frame:
    vehicles = tuple(
        VehicleState(i, 40.41, -86.93, 120.0, 90.0, 15.0, 0.9, 1, Status.FLYING) for i in ids
    )
    return Frame(t_sec, vehicles)


def test_no_url_means_output_off():
    config = cot_config_from_env({})
    assert config == CotConfig()
    assert open_publisher(config) is None


def test_env_settings_are_read():
    config = cot_config_from_env(
        {
            "SORTIE_COT_URL": "udp://239.2.3.1:6969",
            "SORTIE_GROUND_ELEVATION_M": "185",
            "SORTIE_GEOID_UNDULATION_M": "-33.5",
        }
    )
    assert config.endpoint == CotEndpoint("udp", "239.2.3.1", 6969) and config.error is None
    assert config.altitude.ground_elevation_m == 185.0
    assert config.altitude.geoid_undulation_m == -33.5


def test_geoid_defaults_to_klaf():
    assert cot_config_from_env({}).altitude.geoid_undulation_m == GEOID_UNDULATION_KLAF_M


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"SORTIE_COT_URL": "http://x"}, "udp:// or tcp://"),
        ({"SORTIE_GROUND_ELEVATION_M": "high"}, "must be a number"),
        ({"SORTIE_GEOID_UNDULATION_M": "nan"}, "within"),
        ({"SORTIE_GROUND_ELEVATION_M": "99999"}, "within"),
    ],
)
def test_bad_settings_turn_output_off_and_say_why(env, message):
    config = cot_config_from_env(env)
    assert config.endpoint is None
    assert config.error.startswith("CoT output is off:") and message in config.error


def test_open_publisher_for_a_real_endpoint_builds_one():
    publisher = open_publisher(CotConfig(endpoint=CotEndpoint("udp", "127.0.0.1", 9)))
    assert isinstance(publisher, RehearsalPublisher) and publisher.interval_sec == 1.0


def test_due_assets_is_pure_and_rate_limited():
    last = {"a": 10.0}
    due, updated = due_assets(last, ["a", "b"], 10.5, 1.0)
    assert due == ("b",) and updated == {"a": 10.0, "b": 10.5}
    assert last == {"a": 10.0}  # input untouched
    due, _ = due_assets(updated, ["a", "b"], 11.0, 1.0)
    assert due == ("a",)


def test_publisher_sends_each_drone_at_most_once_per_interval():
    now = [0.0]
    transport = FakeTransport()
    publisher = RehearsalPublisher(CotAdapter(transport), clock=lambda: now[0])
    for step in range(20):  # 20 frames over 5 s of wall time
        now[0] = step * 0.25
        publisher.publish_frame(_frame(step * 2.5, "uas-1", "uas-2"))
    assert len(transport.sent) == 2 * 5 and publisher.sent_count == 10
    assert publisher.last_error is None


def test_publisher_records_errors_without_raising():
    transport = FakeTransport(fail_with=CotTransportError("TAK down"))
    now = [0.0]
    publisher = RehearsalPublisher(CotAdapter(transport), clock=lambda: now[0])
    publisher.publish_frame(_frame(0.0, "uas-1"))
    now[0] = 5.0
    publisher.publish_frame(_frame(1.0, "uas-1"))
    assert publisher.last_error == "TAK down" and publisher.sent_count == 0
    transport.fail_with = None
    now[0] = 10.0
    publisher.publish_frame(_frame(2.0, "uas-1"))
    assert publisher.last_error is None and publisher.sent_count == 1


def test_publisher_survives_an_unencodable_track():
    publisher = RehearsalPublisher(CotAdapter(FakeTransport()), clock=lambda: 0.0)
    publisher.publish_frame(_frame(0.0, "bad\x00id"))
    assert publisher.last_error is not None and "control characters" in publisher.last_error
    assert isinstance(CotError("x"), ValueError)
