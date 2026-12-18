"""The async playback loop: sends frames paced by sim time / speed, reacting to control messages.

It knows nothing about WebSockets. The server hands it a `send` function and a queue of
Commands, and tests hand it fakes, so the loop runs instantly and deterministically in tests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable

from sortie.engine import Frame, SimResult
from sortie.playback import Control, End, apply_command, next_frame_index, wall_delay_sec
from sortie.protocol import Command
from sortie.wire import Message, frame_message

Send = Callable[[Message], Awaitable[None]]
Sleep = Callable[[float], Awaitable[None]]
OnFrame = Callable[[Frame], Awaitable[None]]


async def stream_frames(
    result: SimResult,
    speed: float,
    commands: asyncio.Queue[Command],
    send: Send,
    sleep: Sleep = asyncio.sleep,
    on_frame: OnFrame | None = None,
) -> Control:
    """Stream every frame (minus skipped ones) and return the final Control, whose `end` says why.

    Applies queued commands between frames: pause blocks until resume, stop/disconnect end early.
    `on_frame` sees each frame right after it is sent (e.g. to publish it as CoT); it must not
    raise.
    """
    frames = result.frames
    times = [f.t_sec for f in frames]
    last = len(frames) - 1
    control = Control(speed=speed)
    index = 0
    while True:
        control = _drain(commands, control)
        if control.end is not None:
            return control
        if control.paused:
            control = apply_command(control, await commands.get())
            continue
        await send(frame_message(frames[index]))
        if on_frame is not None:
            await on_frame(frames[index])
        if index == last:
            return Control(speed=control.speed, end=End.COMPLETED)
        next_index = next_frame_index(times, index, control.speed)
        delay = wall_delay_sec(times, index, next_index, control.speed)
        command = await _sleep_or_command(commands, delay, sleep)
        if command is not None:
            control = apply_command(control, command)
        index = next_index


def _drain(commands: asyncio.Queue[Command], control: Control) -> Control:
    """Apply every command already waiting, without blocking."""
    while not commands.empty():
        control = apply_command(control, commands.get_nowait())
    return control


async def _sleep_or_command(
    commands: asyncio.Queue[Command], delay_sec: float, sleep: Sleep
) -> Command | None:
    """Wait `delay_sec`, but wake early if a command arrives so stop/pause feel instant."""
    get_task = asyncio.ensure_future(commands.get())
    sleep_task = asyncio.ensure_future(sleep(delay_sec))
    done, pending = await asyncio.wait({get_task, sleep_task}, return_when=asyncio.FIRST_COMPLETED)
    await cancel_and_wait(pending)
    return get_task.result() if get_task in done else None


async def cancel_and_wait(tasks: Iterable[asyncio.Future[object]]) -> None:
    """Cancel helper tasks and wait until they have stopped.

    Uses asyncio.wait, not gather: gather re-raises a child's CancelledError in the caller, and
    if the caller is itself being cancelled (e.g. the server tearing the session down), that
    foreign CancelledError escapes the caller's cancel scope instead of ending it cleanly.
    """
    pending = set(tasks)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.wait(pending)
    for task in pending:
        if task.done() and not task.cancelled():
            task.exception()  # mark it retrieved; helpers report their own errors
