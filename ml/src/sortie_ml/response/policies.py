"""Baseline response policies. Each maps (observation, info) -> action, one episode at a time.

The rule-based ones read ONLY the observation (the detector's alarm flags in it), exactly
what the learned policy gets. `OracleRule` is the exception: it reads the true attack state
from `info`, which no real drone has. It is a reference for "what if detection were perfect
and instant", not a proven upper bound: it applies one fixed rule (dead-reckon while an
attack is truly active) and a cleverer use of the same knowledge could beat it.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from sortie_ml.response.actions import CONTINUE_DR, CONTINUE_GNSS, RETURN_DR
from sortie_ml.response.obs import OBS_NAMES

ALARM_COLUMNS = (OBS_NAMES.index("alarm_jammed"), OBS_NAMES.index("alarm_spoofed"))
DEFAULT_CLEAR_SEC = 10


class Policy(Protocol):
    name: str

    def reset(self) -> None: ...

    def act(self, obs: np.ndarray, info: dict) -> int: ...


def alarm_in(obs: np.ndarray) -> bool:
    return bool(obs[ALARM_COLUMNS[0]] > 0.5 or obs[ALARM_COLUMNS[1]] > 0.5)


class AlwaysGnss:
    """No response at all: keep trusting GNSS."""

    name = "always_gnss"

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict) -> int:
        return CONTINUE_GNSS


class AlwaysDeadReckoning:
    """Never use GNSS after launch."""

    name = "always_dr"

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict) -> int:
        return CONTINUE_DR


class DeadReckonWhileAlarm:
    """Dead-reckon while the detector alarms; back to GNSS after `clear_sec` quiet seconds."""

    def __init__(self, clear_sec: int = DEFAULT_CLEAR_SEC) -> None:
        if clear_sec < 0:
            raise ValueError("clear_sec can't be negative")
        self.name = f"dr_while_alarm_{clear_sec}s"
        self._clear_sec = clear_sec
        self._quiet: int | None = None  # seconds since the last alarm; None = never alarmed

    def reset(self) -> None:
        self._quiet = None

    def act(self, obs: np.ndarray, info: dict) -> int:
        if alarm_in(obs):
            self._quiet = 0
            return CONTINUE_DR
        if self._quiet is None:
            return CONTINUE_GNSS
        self._quiet += 1
        return CONTINUE_GNSS if self._quiet > self._clear_sec else CONTINUE_DR


class ReturnOnAlarm:
    """Fly the mission until the first alarm, then return to launch on dead reckoning."""

    name = "rtl_on_alarm"

    def __init__(self) -> None:
        self._alarmed = False

    def reset(self) -> None:
        self._alarmed = False

    def act(self, obs: np.ndarray, info: dict) -> int:
        self._alarmed = self._alarmed or alarm_in(obs)
        return RETURN_DR if self._alarmed else CONTINUE_GNSS


class OracleRule:
    """Dead-reckon exactly while an attack is truly active (reads truth from `info`)."""

    name = "oracle_rule"

    def reset(self) -> None:
        return None

    def act(self, obs: np.ndarray, info: dict) -> int:
        return CONTINUE_DR if info.get("attack_active", False) else CONTINUE_GNSS


def baseline_policies() -> list[Policy]:
    return [
        AlwaysGnss(),
        DeadReckonWhileAlarm(),
        ReturnOnAlarm(),
        AlwaysDeadReckoning(),
        OracleRule(),
    ]
