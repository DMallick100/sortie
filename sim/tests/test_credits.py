"""OpenSky credit tiers by box area, and the per-UTC-day credit meter."""

import pytest

from sortie.credits import ANONYMOUS_DAILY_CREDITS, CreditMeter, credit_cost

DAY_ONE = 1_797_552_000.0  # 2026-12-18 00:00 UTC
SECONDS_PER_DAY = 86_400


@pytest.mark.parametrize(
    ("area", "credits"),
    [(0.25, 1), (25, 1), (25.01, 2), (100, 2), (100.5, 3), (400, 3), (400.01, 4), (64_800, 4)],
)
def test_credit_cost_follows_opensky_area_tiers(area, credits):
    assert credit_cost(area) == credits


def test_meter_adds_up_today_and_keeps_opensky_remaining_count():
    meter = CreditMeter()
    meter.charge(DAY_ONE + 10, 3, remaining=None)
    meter.charge(DAY_ONE + 20, 1, remaining=396)
    meter.charge(DAY_ONE + 30, 2, remaining=None)  # no header: keep the last known count
    usage = meter.usage(DAY_ONE + 40)
    assert (usage.used_today_estimate, usage.remaining) == (6, 396)
    assert usage.daily_limit == ANONYMOUS_DAILY_CREDITS


def test_meter_starts_over_each_utc_day():
    meter = CreditMeter()
    meter.charge(DAY_ONE + 10, 3, remaining=397)
    usage = meter.usage(DAY_ONE + SECONDS_PER_DAY)
    assert (usage.used_today_estimate, usage.remaining) == (0, None)
