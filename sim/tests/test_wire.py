from sortie.engine import Frame
from sortie.vehicle import Status, VehicleState
from sortie.wire import done_message, error_message, frame_message, vehicle_to_dict


def _vehicle(status: Status = Status.FLYING) -> VehicleState:
    return VehicleState(
        asset_id="uas-1",
        lat_deg=40.4,
        lon_deg=-86.9,
        alt_m=120.0,
        heading_deg=45.0,
        speed_mps=15.0,
        battery_frac=0.75,
        next_wp=1,
        status=status,
        distance_flown_m=1234.5,
    )


def test_vehicle_to_dict_uses_camel_case_and_plain_status_string():
    assert vehicle_to_dict(_vehicle()) == {
        "assetId": "uas-1",
        "latDeg": 40.4,
        "lonDeg": -86.9,
        "altM": 120.0,
        "headingDeg": 45.0,
        "speedMps": 15.0,
        "batteryFrac": 0.75,
        "status": "flying",
    }


def test_frame_message_wraps_every_vehicle():
    message = frame_message(Frame(12.5, (_vehicle(), _vehicle())))
    assert message["type"] == "frame"
    assert message["tSec"] == 12.5
    assert len(message["vehicles"]) == 2


def test_done_message_summarises_how_each_drone_finished():
    message = done_message(Frame(300.0, (_vehicle(Status.COMPLETE),)))
    assert message == {
        "type": "done",
        "tSec": 300.0,
        "summary": [
            {
                "assetId": "uas-1",
                "status": "complete",
                "distanceFlownM": 1234.5,
                "batteryFrac": 0.75,
            }
        ],
    }


def test_error_message():
    assert error_message("boom") == {"type": "error", "message": "boom"}


def test_serialisers_do_not_mutate_input():
    frame = Frame(1.0, (_vehicle(),))
    frame_message(frame)["vehicles"].clear()
    assert len(frame.vehicles) == 1
