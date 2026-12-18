import json
import time
from pathlib import Path

import pytest

from sortie.__main__ import main
from sortie.domain import Mission, Route, Waypoint
from sortie.engine import simulate
from sortie.geo import haversine_m
from sortie.mission_io import MissionFormatError, mission_from_dict
from sortie.vehicle import Status, VehicleParams

FIXTURE = Path(__file__).parent / "fixtures" / "sample-mission.json"


def _sample() -> Mission:
    return mission_from_dict(json.loads(FIXTURE.read_text()))


def test_loads_web_app_json():
    mission = _sample()
    assert mission.name == "KLAF survey"
    assert [r.asset_id for r in mission.routes] == ["uas-1", "route-2"]
    assert mission.keep_out_zones[0].ceiling_m == 900


def test_bad_json_raises_mission_format_error():
    with pytest.raises(MissionFormatError):
        mission_from_dict({"name": "x", "routes": [{"assetId": "a"}]})


def test_every_drone_completes_the_sample_mission():
    result = simulate(_sample())
    assert result.all_complete
    assert result.frames[0].t_sec == 0
    assert all(len(f.vehicles) == 2 for f in result.frames)


def test_flight_time_matches_distance_over_speed():
    result = simulate(_sample())
    route = _sample().routes[0]
    planned_m = sum(
        haversine_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
        for a, b in zip(route.waypoints, route.waypoints[1:], strict=False)
    )
    uas1 = next(v for v in result.final.vehicles if v.asset_id == "uas-1")
    # Within 2%: the 20 m arrival radius and turns shorten or lengthen the path slightly.
    assert uas1.distance_flown_m == pytest.approx(planned_m, rel=0.02)
    assert result.final.t_sec == pytest.approx(uas1.distance_flown_m / 15, abs=1)


def test_runs_at_least_10x_faster_than_real_time():
    started = time.perf_counter()
    result = simulate(_sample())
    wall = time.perf_counter() - started
    assert result.final.t_sec / wall > 10


def test_stops_at_max_duration_when_drones_are_still_flying():
    far = Mission("far", (Route("a", (Waypoint(0, 0, 100, 0), Waypoint(1, 0, 100, 0))),))
    result = simulate(far, max_duration_sec=60)
    assert result.final.t_sec == 60
    assert result.final.vehicles[0].status is Status.FLYING
    assert not result.all_complete


def test_low_battery_mission_reports_depletion():
    result = simulate(_sample(), params=VehicleParams(battery_wh=1))
    assert {v.status for v in result.final.vehicles} == {Status.BATTERY_DEPLETED}


def test_rejects_non_positive_time_step():
    with pytest.raises(ValueError):
        simulate(_sample(), dt_sec=0)


def test_cli_prints_summary(capsys):
    assert main(["sortie", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    assert "KLAF survey" in out and "uas-1: complete" in out


def test_cli_usage_error():
    assert main(["sortie"]) == 2
