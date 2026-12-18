"""The CoT endpoints: output status, preview, ingest, and the vendor-neutral task endpoint.

GET  /api/cot/status   where rehearsal positions are being sent (if anywhere)
POST /api/cot/preview  the CoT XML Sortie would send for one drone
POST /api/cot/ingest   a CoT event in -> a parsed track, or a task plus a verified re-plan
POST /api/task         the same re-plan from a JSON task (what a Lattice adapter would call)
Errors are {"detail": "..."}: 400 not JSON, 422 invalid (bad XML, stale, unknown asset...).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from sortie.adapters.cot import (
    CotError,
    CotOptions,
    event_to_task,
    event_to_track,
    parse_event,
    track_to_cot,
)
from sortie.adapters.cot.encode import track_uid
from sortie.adapters.cot.mapping import HOW_GPS, HOW_SIMULATED, KIND_TO_TYPE, TYPE_INVESTIGATE_TASK
from sortie.cot_publisher import SIMULATED_REMARKS, CotConfig, RehearsalPublisher
from sortie.cot_request import parse_ingest_request, parse_preview_request, parse_task_request
from sortie.cot_wire import event_to_dict, replan_to_dict, status_to_dict, task_to_dict
from sortie.cot_wire import track_to_dict as track_json
from sortie.domain import Mission, Task
from sortie.http_errors import (
    HTTP_SERVER_ERROR,
    HTTP_UNPROCESSABLE,
    UNEXPECTED_ERROR,
    BadRequest,
    error_response,
    json_body,
)
from sortie.replan import insert_investigate, next_waypoint_index
from sortie.replan_check import check_replan

logger = logging.getLogger(__name__)
Json = dict[str, object]


@dataclass(frozen=True)
class CotRuntime:
    config: CotConfig
    publisher: RehearsalPublisher | None  # None = CoT output off


def register_cot_routes(app: FastAPI, runtime: CotRuntime, clock: Callable[[], float]) -> None:
    altitude = runtime.config.altitude

    @app.get("/api/cot/status")
    def cot_status() -> JSONResponse:
        return JSONResponse(status_to_dict(runtime.config, runtime.publisher))

    @app.post("/api/cot/preview")
    async def cot_preview(request: Request) -> JSONResponse:
        try:
            parsed = parse_preview_request(await json_body(request))
            how = HOW_SIMULATED if parsed.simulated else HOW_GPS
            remarks = SIMULATED_REMARKS if parsed.simulated else None
            options = CotOptions(how=how, altitude=altitude, remarks=remarks)
            xml = track_to_cot(parsed.track, _now(clock), options)
        except BadRequest as error:
            return error_response(error.status_code, error.message)
        except ValueError as error:  # ProtocolError, CotError
            return error_response(HTTP_UNPROCESSABLE, str(error))
        uid = track_uid(parsed.track.track_id, options)
        return JSONResponse({"xml": xml, "uid": uid, "type": KIND_TO_TYPE[parsed.track.kind]})

    @app.post("/api/cot/ingest")
    async def cot_ingest(request: Request) -> JSONResponse:
        try:
            parsed = parse_ingest_request(await json_body(request))
            event = parse_event(parsed.xml)
            if event.is_stale(_now(clock)):
                raise CotError(f"This CoT event is stale: it expired at {event.stale.isoformat()}")
            if event.cot_type != TYPE_INVESTIGATE_TASK:
                track = event_to_track(event, altitude)
                return JSONResponse(
                    {"kind": "track", "event": event_to_dict(event), "track": track_json(track)}
                )
            task = event_to_task(event, altitude)
            replan = None
            if parsed.mission is not None:
                replan = await _replan(parsed.mission, task, parsed.mission_t_sec)
        except BadRequest as error:
            return error_response(error.status_code, error.message)
        except ValueError as error:  # ProtocolError, MissionFormatError, CotError, ReplanError
            return error_response(HTTP_UNPROCESSABLE, str(error))
        except Exception:
            logger.exception("CoT ingest failed")
            return error_response(HTTP_SERVER_ERROR, UNEXPECTED_ERROR)
        body = {"kind": "task", "event": event_to_dict(event), "task": task_to_dict(task)}
        return JSONResponse({**body, "replan": replan})

    @app.post("/api/task")
    async def task(request: Request) -> JSONResponse:
        try:
            parsed = parse_task_request(await json_body(request))
            replan = await _replan(parsed.mission, parsed.task, parsed.mission_t_sec)
        except BadRequest as error:
            return error_response(error.status_code, error.message)
        except ValueError as error:
            return error_response(HTTP_UNPROCESSABLE, str(error))
        except Exception:
            logger.exception("Re-plan failed")
            return error_response(HTTP_SERVER_ERROR, UNEXPECTED_ERROR)
        return JSONResponse({"task": task_to_dict(parsed.task), "replan": replan})


async def _replan(mission: Mission, task: Task, mission_t_sec: float) -> Json:
    """Insert the target as the drone's next waypoint (by plan at `mission_t_sec`), then verify
    the new mission in a worker thread: simulating is CPU-bound."""
    route = next((r for r in mission.routes if r.asset_id == task.asset_id), None)
    next_index = next_waypoint_index(route, mission_t_sec) if route else 1
    replan = insert_investigate(mission, task, next_index)
    feasibility = await asyncio.to_thread(check_replan, mission, replan)
    return replan_to_dict(replan, feasibility)


def _now(clock: Callable[[], float]) -> datetime:
    return datetime.fromtimestamp(clock(), UTC)
