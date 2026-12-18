"""Server -> client messages as plain camelCase dicts (see docs/day-04.md for the protocol).

Every function here is pure: it reads frozen sim types and returns a new dict, ready for JSON.
"""

from __future__ import annotations

from typing import Any

from sortie.engine import Frame
from sortie.vehicle import VehicleState

Message = dict[str, Any]


def vehicle_to_dict(vehicle: VehicleState) -> Message:
    return {
        "assetId": vehicle.asset_id,
        "latDeg": vehicle.lat_deg,
        "lonDeg": vehicle.lon_deg,
        "altM": vehicle.alt_m,
        "headingDeg": vehicle.heading_deg,
        "speedMps": vehicle.speed_mps,
        "batteryFrac": vehicle.battery_frac,
        "status": str(vehicle.status),
    }


def frame_message(frame: Frame) -> Message:
    return {
        "type": "frame",
        "tSec": frame.t_sec,
        "vehicles": [vehicle_to_dict(v) for v in frame.vehicles],
    }


def done_message(final: Frame) -> Message:
    """Sent once after the last frame: how each drone finished."""
    return {
        "type": "done",
        "tSec": final.t_sec,
        "summary": [
            {
                "assetId": v.asset_id,
                "status": str(v.status),
                "distanceFlownM": v.distance_flown_m,
                "batteryFrac": v.battery_frac,
            }
            for v in final.vehicles
        ],
    }


def error_message(text: str) -> Message:
    return {"type": "error", "message": text}
