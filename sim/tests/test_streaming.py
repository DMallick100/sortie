import asyncio

import pytest

from sortie.engine import SimResult, simulate
from sortie.mission_io import mission_from_dict
from sortie.playback import End
from sortie.protocol import Command, CommandKind
from sortie.streaming import stream_frames

RESUME_DELAY_SEC = 0.05


class FakeClient:
    """Stands in for the browser: records what was sent and injects commands after frame N."""

    def __init__(self, script: dict[int, Command] | None = None) -> None:
        self.script = script or {}
        self.log: list[str] = []
        self.sent: list[dict] = []
        self.sleeps: list[float] = []
        self.commands: asyncio.Queue[Command] = asyncio.Queue()

    async def send(self, message: dict) -> None:
        self.sent.append(message)
        self.log.append("frame")
        command = self.script.get(len(self.sent))
        if command is None:
            return
        self.commands.put_nowait(command)
        if command.kind is CommandKind.PAUSE:
            asyncio.get_running_loop().call_later(RESUME_DELAY_SEC, self._resume)

    def _resume(self) -> None:
        self.log.append("resume")
        self.commands.put_nowait(Command(CommandKind.RESUME))

    async def sleep(self, delay_sec: float) -> None:
        self.sleeps.append(delay_sec)
        await asyncio.sleep(0)  # yield to the event loop, but take no real time


def _result(mission_json) -> SimResult:
    return simulate(mission_from_dict(mission_json))


def _run(result: SimResult, speed: float, script: dict[int, Command] | None = None):
    async def go():
        client = FakeClient(script)  # created inside the loop so its Queue binds to it
        control = await stream_frames(result, speed, client.commands, client.send, client.sleep)
        return control, client

    return asyncio.run(go())


def test_streams_frames_in_time_order_ending_with_final_frame(mission_json):
    result = _result(mission_json)
    control, client = _run(result, 10)
    times = [m["tSec"] for m in client.sent]
    assert control.end is End.COMPLETED
    assert times == sorted(times)
    assert times[0] == 0
    assert times[-1] == result.final.t_sec
    assert all(v["status"] == "complete" for v in client.sent[-1]["vehicles"])


def test_total_wait_is_sim_time_divided_by_speed(mission_json):
    result = _result(mission_json)
    _, client = _run(result, 10)
    assert sum(client.sleeps) == pytest.approx(result.final.t_sec / 10)


def test_stop_ends_playback_early(mission_json):
    control, client = _run(_result(mission_json), 10, {3: Command(CommandKind.STOP)})
    assert control.end is End.STOPPED
    assert len(client.sent) == 3


def test_disconnect_ends_playback(mission_json):
    control, _ = _run(_result(mission_json), 10, {2: Command(CommandKind.DISCONNECT)})
    assert control.end is End.DISCONNECTED


def test_invalid_command_ends_playback_with_error(mission_json):
    bad = Command(CommandKind.INVALID, message="bad speed")
    control, _ = _run(_result(mission_json), 10, {1: bad})
    assert control.end is End.INVALID
    assert control.error == "bad speed"


def test_pause_holds_frames_until_resume(mission_json):
    result = _result(mission_json)
    control, client = _run(result, 10, {2: Command(CommandKind.PAUSE)})
    assert control.end is End.COMPLETED
    # Two frames, then nothing until the resume arrives (real 50 ms later), then the rest.
    assert client.log[:4] == ["frame", "frame", "resume", "frame"]
    assert client.sent[-1]["tSec"] == result.final.t_sec


def test_speed_change_mid_stream_skips_more_frames(mission_json):
    result = _result(mission_json)
    _, client = _run(result, 10, {1: Command(CommandKind.SPEED, speed=50)})
    times = [m["tSec"] for m in client.sent]
    assert times[1] - times[0] == pytest.approx(0.5)  # 10x: every 0.5 s frame
    # After switching to 50x, frames are >= 50 / 20 = 2.5 sim s apart (except the final one).
    later_gaps = [b - a for a, b in zip(times[1:-2], times[2:-1], strict=True)]
    assert later_gaps and min(later_gaps) >= 2.5
