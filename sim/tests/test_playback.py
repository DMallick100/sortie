import pytest

from sortie.playback import (
    MAX_MESSAGES_PER_SEC,
    Control,
    End,
    apply_command,
    next_frame_index,
    wall_delay_sec,
)
from sortie.protocol import Command, CommandKind

TIMES = [i * 0.5 for i in range(101)]  # 0.0 .. 50.0 s, the engine's default 0.5 s step


def test_pause_and_resume_return_new_controls():
    running = Control(speed=10)
    paused = apply_command(running, Command(CommandKind.PAUSE))
    assert paused.paused and not running.paused
    assert not apply_command(paused, Command(CommandKind.RESUME)).paused


def test_speed_command_changes_speed():
    assert apply_command(Control(speed=10), Command(CommandKind.SPEED, speed=50)).speed == 50


@pytest.mark.parametrize(
    ("kind", "end"),
    [(CommandKind.STOP, End.STOPPED), (CommandKind.DISCONNECT, End.DISCONNECTED)],
)
def test_stop_and_disconnect_end_playback(kind, end):
    assert apply_command(Control(speed=10), Command(kind)).end is end


def test_invalid_command_ends_with_its_message():
    control = apply_command(Control(speed=10), Command(CommandKind.INVALID, message="bad"))
    assert control.end is End.INVALID
    assert control.error == "bad"


def test_slow_playback_sends_every_frame():
    # 1x: 20 msgs/s allows a frame every 0.05 sim s; frames are 0.5 s apart, so none skipped.
    assert next_frame_index(TIMES, 0, speed=1) == 1


def test_fast_playback_skips_frames_to_respect_message_cap():
    # 50x: messages must be >= 50 / 20 = 2.5 sim s apart, i.e. every 5th frame.
    assert next_frame_index(TIMES, 0, speed=50) == 5
    assert next_frame_index(TIMES, 5, speed=50) == 10


def test_final_frame_is_never_skipped():
    assert next_frame_index(TIMES, 98, speed=50) == 100


@pytest.mark.parametrize("speed", [1, 10, 50, 1000])
def test_message_rate_never_exceeds_cap(speed):
    index, sent = 0, 1
    while index < len(TIMES) - 1:
        index = next_frame_index(TIMES, index, speed)
        sent += 1
    wall_sec = TIMES[-1] / speed
    # +1 for the final frame, which is always sent even if it comes early.
    assert sent <= wall_sec * MAX_MESSAGES_PER_SEC + 2


def test_wall_delay_is_sim_time_over_speed():
    assert wall_delay_sec(TIMES, 0, 5, speed=10) == pytest.approx(0.25)
