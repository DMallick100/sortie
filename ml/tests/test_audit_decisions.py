"""Tests for the standalone decision audit (ml/scripts/audit_decisions.py)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_decisions.py"
spec = importlib.util.spec_from_file_location("audit_decisions", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def ticks(*blocks):
    """blocks of (count, dr_chosen, gnss_valid)."""
    return [(dr, valid) for n, dr, valid in blocks for _ in range(n)]


def test_flight_stats_separates_chosen_dr_from_automatic_fallback():
    flown = ticks((10, False, True), (10, False, False), (10, True, True), (5, True, False))

    stats = audit.flight_stats(
        actions=[0, 0, 1, 1], alarms=[0, 1, 1, 1], attack=[False, True, True, True], flown=flown
    )

    assert stats["gnss_used_ticks"] == 10
    assert stats["auto_fallback_ticks"] == 10
    assert stats["dr_chosen_valid_ticks"] == 10
    assert stats["dr_chosen_invalid_ticks"] == 5
    assert stats["decisions"] == 4
    assert stats["dr_chosen_decisions"] == 2
    assert stats["first_dr_decision"] == 2


def test_alarm_counts_use_what_the_policy_saw_before_deciding():
    # alarms are reported AFTER each step, so decision i saw alarms[i - 1]
    stats = audit.flight_stats(
        actions=[1, 0, 1], alarms=[2, 0, 0], attack=[False] * 3, flown=ticks((30, False, True))
    )

    assert stats["alarm_decisions"] == 1
    assert stats["dr_chosen_alarm_decisions"] == 0


def test_switches_count_from_the_initial_gnss_mode():
    flown = ticks((10, True, True), (10, False, True), (10, True, True))

    stats = audit.flight_stats([1, 0, 1], [0] * 3, [False] * 3, flown)

    assert stats["action_switches"] == 3
    assert stats["nav_source_switches"] == 3


def test_compare_names_every_field_that_differs():
    replayed = {"outcome": "success", "total_reward": 1.0, "duration_sec": 5.0}

    assert audit.mismatches(replayed, {**replayed, "split": "normal"}) == []
    assert audit.mismatches(replayed, {**replayed, "total_reward": 1.5}) == ["total_reward"]


def test_replaying_an_existing_case_records_every_tick_and_leaves_tick_unpatched():
    from sortie.closedloop.episode import TRAIN

    from sortie_ml.response import env as env_module
    from sortie_ml.response.policies import AlwaysDeadReckoning, AlwaysGnss
    from sortie_ml.response.run import SensorChoice

    original = env_module.tick
    env = SensorChoice(config=TRAIN)

    gnss = audit.audit_flight(env, AlwaysGnss(), 2_000_000_000)
    dr = audit.audit_flight(env, AlwaysDeadReckoning(), 2_000_000_000)

    assert env_module.tick is original
    for result, stats in (gnss, dr):
        assert stats["ticks"] == round(result["duration_sec"] * 10)
    assert gnss[1]["dr_chosen_valid_ticks"] + gnss[1]["dr_chosen_invalid_ticks"] == 0
    assert dr[1]["gnss_used_ticks"] + dr[1]["auto_fallback_ticks"] == 0


def test_replay_refuses_an_existing_output_directory(tmp_path):
    with pytest.raises(FileExistsError):
        audit.replay(tmp_path / "no-data", tmp_path)
