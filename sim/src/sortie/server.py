"""HTTP + WebSocket server that rehearses a mission and streams it to the browser.

Run: uv run uvicorn sortie.server:app --port 8000 --reload   (or `make sim-server`)
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import replace

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.websockets import WebSocketState

from sortie.airspace import TrafficProvider, check_airspace
from sortie.airspace_request import parse_bbox, parse_deconflict_request
from sortie.airspace_wire import report_to_dict as airspace_report_to_dict
from sortie.airspace_wire import traffic_to_dict
from sortie.analysis_request import parse_analyze_request
from sortie.cot_publisher import RehearsalPublisher, cot_config_from_env, open_publisher
from sortie.cot_routes import CotRuntime, register_cot_routes
from sortie.engine import Frame, simulate
from sortie.failures import PRESETS
from sortie.http_errors import (
    HTTP_SERVER_ERROR,
    HTTP_UNPROCESSABLE,
    UNEXPECTED_ERROR,
    BadRequest,
    error_response,
    json_body,
)
from sortie.montecarlo import run_batch
from sortie.opensky import Clock, OpenSkyClient
from sortie.playback import End
from sortie.protocol import Command, CommandKind, ProtocolError, parse_command, parse_start
from sortie.report_wire import report_to_dict
from sortie.streaming import OnFrame, Sleep, cancel_and_wait, stream_frames
from sortie.wire import done_message, error_message

logger = logging.getLogger(__name__)


def create_app(
    sleep: Sleep = asyncio.sleep,
    traffic: TrafficProvider | None = None,
    clock: Clock = time.time,
    cot: CotRuntime | None = None,
) -> FastAPI:
    """Build the app. Tests pass a no-op `sleep` so playback runs instantly, a fake `traffic`
    provider and `clock` so nothing calls OpenSky, and a `cot` runtime with a fake transport so
    nothing goes on the network. Without `cot`, CoT output is read from SORTIE_COT_URL."""
    app = FastAPI(title="Sortie rehearsal server")
    provider = traffic or OpenSkyClient(clock=clock)
    cot_runtime = cot or _cot_from_env()
    register_cot_routes(app, cot_runtime, clock)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/analyze")
    async def analyze(request: Request) -> JSONResponse:
        """Run a Monte Carlo batch. 400 = not JSON, 422 = invalid request, 500 = server fault."""
        try:
            parsed = parse_analyze_request(await json_body(request))
        except BadRequest as error:
            return error_response(error.status_code, error.message)
        except ValueError as error:  # includes ProtocolError and MissionFormatError
            return error_response(HTTP_UNPROCESSABLE, str(error))
        try:
            # CPU-bound: a worker thread keeps the event loop free for other requests.
            report = await asyncio.to_thread(
                run_batch, parsed.mission, PRESETS[parsed.preset], parsed.runs, parsed.seed
            )
        except Exception:
            logger.exception("Analysis failed")
            return error_response(HTTP_SERVER_ERROR, UNEXPECTED_ERROR)
        return JSONResponse(report_to_dict(report, parsed.preset))

    @app.get("/api/traffic")
    async def traffic_in_box(request: Request) -> JSONResponse:
        """Aircraft in a box: live from OpenSky, or the recorded snapshot if that fails."""
        try:
            bbox = parse_bbox(request.query_params)
        except ValueError as error:
            return error_response(HTTP_UNPROCESSABLE, str(error))
        try:
            snapshot = await asyncio.to_thread(provider.fetch, bbox)
            usage = provider.credit_usage()
        except Exception:
            logger.exception("Traffic fetch failed")
            return error_response(HTTP_SERVER_ERROR, UNEXPECTED_ERROR)
        return JSONResponse(traffic_to_dict(snapshot, bbox, usage))

    @app.post("/api/deconflict")
    async def deconflict(request: Request) -> JSONResponse:
        """4D conflicts and verified fixes. 400 = not JSON, 422 = invalid, 500 = server fault."""
        try:
            parsed = parse_deconflict_request(await json_body(request), clock())
        except BadRequest as error:
            return error_response(error.status_code, error.message)
        except ValueError as error:
            return error_response(HTTP_UNPROCESSABLE, str(error))
        try:
            report = await asyncio.to_thread(check_airspace, parsed, provider)
        except Exception:
            logger.exception("Deconfliction failed")
            return error_response(HTTP_SERVER_ERROR, UNEXPECTED_ERROR)
        return JSONResponse(airspace_report_to_dict(report))

    @app.websocket("/ws/rehearse")
    async def rehearse(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await _run_session(websocket, sleep, cot_runtime.publisher)
        except WebSocketDisconnect:
            logger.info("Client disconnected during rehearsal")
        except Exception:
            logger.exception("Rehearsal failed")
            await _try_send_error(websocket, UNEXPECTED_ERROR)
        await _close_quietly(websocket)

    return app


def _cot_from_env() -> CotRuntime:
    config = cot_config_from_env(os.environ)
    try:
        return CotRuntime(config=config, publisher=open_publisher(config))
    except OSError as error:
        logger.error("CoT output disabled: %s", error)
        failed = replace(config, error=f"CoT output is off: {error}")
        return CotRuntime(config=failed, publisher=None)


async def _run_session(
    websocket: WebSocket, sleep: Sleep, publisher: RehearsalPublisher | None
) -> None:
    """One rehearsal: validate the start message, simulate, stream, then say done."""
    try:
        request = parse_start(await _receive_text(websocket))
        # The sim is CPU-bound; a worker thread keeps the server responsive meanwhile.
        result = await asyncio.to_thread(simulate, request.mission)
    except ValueError as error:  # includes ProtocolError and MissionFormatError
        await websocket.send_json(error_message(str(error)))
        return

    commands: asyncio.Queue[Command] = asyncio.Queue()
    receiver = asyncio.create_task(_receive_commands(websocket, commands))
    try:
        on_frame = _publish_with(publisher) if publisher else None
        control = await stream_frames(
            result, request.speed, commands, websocket.send_json, sleep, on_frame
        )
    finally:
        await cancel_and_wait({receiver})

    if control.end is End.COMPLETED:
        await websocket.send_json(done_message(result.final))
    elif control.end is End.INVALID:
        await websocket.send_json(error_message(control.error or "Invalid control message"))


def _publish_with(publisher: RehearsalPublisher) -> OnFrame:
    """Each streamed frame also goes out as CoT (rate-limited inside the publisher). A worker
    thread keeps a slow TAK server from stalling playback."""

    async def publish(frame: Frame) -> None:
        await asyncio.to_thread(publisher.publish_frame, frame)

    return publish


async def _receive_commands(websocket: WebSocket, commands: asyncio.Queue[Command]) -> None:
    """Background task: turn incoming control messages into Commands for the playback loop."""
    try:
        while True:
            try:
                await commands.put(parse_command(await _receive_text(websocket)))
            except ProtocolError as error:
                await commands.put(Command(CommandKind.INVALID, message=str(error)))
    except WebSocketDisconnect:
        await commands.put(Command(CommandKind.DISCONNECT))


async def _receive_text(websocket: WebSocket) -> str:
    """Next text message. Raises WebSocketDisconnect, or ProtocolError for a binary message."""
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    text = message.get("text")
    if text is None:
        raise ProtocolError("Messages must be JSON text, not binary")
    return text


async def _try_send_error(websocket: WebSocket, text: str) -> None:
    if websocket.application_state is not WebSocketState.CONNECTED:
        return
    try:
        await websocket.send_json(error_message(text))
    except (WebSocketDisconnect, RuntimeError):
        logger.info("Could not report the error; the client is gone")


async def _close_quietly(websocket: WebSocket) -> None:
    if WebSocketState.DISCONNECTED in (websocket.application_state, websocket.client_state):
        return
    try:
        await websocket.close()
    except (WebSocketDisconnect, RuntimeError):
        logger.info("Socket was already closed by the client")


app = create_app()
