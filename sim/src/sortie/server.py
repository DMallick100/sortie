"""HTTP + WebSocket server that rehearses a mission and streams it to the browser.

Run: uv run uvicorn sortie.server:app --port 8000 --reload   (or `make sim-server`)
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from sortie.engine import simulate
from sortie.playback import End
from sortie.protocol import Command, CommandKind, ProtocolError, parse_command, parse_start
from sortie.streaming import Sleep, stream_frames
from sortie.wire import done_message, error_message

logger = logging.getLogger(__name__)

UNEXPECTED_ERROR = "The simulator hit an unexpected error; see the server log."


def create_app(sleep: Sleep = asyncio.sleep) -> FastAPI:
    """Build the app. Tests pass a no-op `sleep` so playback runs instantly."""
    app = FastAPI(title="Sortie rehearsal server")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/rehearse")
    async def rehearse(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await _run_session(websocket, sleep)
        except WebSocketDisconnect:
            logger.info("Client disconnected during rehearsal")
        except Exception:
            logger.exception("Rehearsal failed")
            await _try_send_error(websocket, UNEXPECTED_ERROR)
        await _close_quietly(websocket)

    return app


async def _run_session(websocket: WebSocket, sleep: Sleep) -> None:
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
        control = await stream_frames(result, request.speed, commands, websocket.send_json, sleep)
    finally:
        receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)

    if control.end is End.COMPLETED:
        await websocket.send_json(done_message(result.final))
    elif control.end is End.INVALID:
        await websocket.send_json(error_message(control.error or "Invalid control message"))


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
