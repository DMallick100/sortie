"""Sim-vs-real statistics: computed from named channels, on valid GNSS samples only."""

import numpy as np
import pytest

from sortie.sensors.channels import CHANNELS
from sortie.sensors.dataset import generate
from sortie.sensors.realism import MIN_SAMPLES, STAT_NAMES, flight_stats, summarize
from sortie.sensors.scenario import NORMAL

FLIGHTS = [f for f in generate(12, seed=6) if f.meta.attack_class == NORMAL]


def test_stats_are_finite_named_and_in_plausible_ranges():
    stats = flight_stats(FLIGHTS[0].series, CHANNELS)
    assert set(stats) == set(STAT_NAMES) and all(np.isfinite(v) for v in stats.values())
    assert 4 <= stats["sats_median"] <= 45 and 0.3 < stats["hdop_median"] < 3.0
    assert 0.0 <= stats["invalid_pct"] < 50.0
    assert stats["resid_p90_mps"] >= stats["resid_p50_mps"] > 0.0


def test_works_on_a_milestone_1_layout_with_gnss_fix_instead_of_gnss_valid():
    renamed = tuple("gnss_fix" if c == "gnss_valid" else c for c in CHANNELS)
    assert flight_stats(FLIGHTS[0].series, renamed) == flight_stats(FLIGHTS[0].series, CHANNELS)


def test_invalid_samples_do_not_pollute_the_statistics():
    series = FLIGHTS[0].series.copy()
    clean = flight_stats(series, CHANNELS)
    bad = slice(300, 330)
    series[bad, CHANNELS.index("gnss_valid")] = 0.0
    series[bad, CHANNELS.index("vel_resid_n")] = 500.0
    series[bad, CHANNELS.index("gnss_num_sats")] = 0.0
    dirty = flight_stats(series, CHANNELS)
    assert dirty["resid_p90_mps"] < clean["resid_p90_mps"] + 1.0
    assert dirty["invalid_pct"] > clean["invalid_pct"]


def test_summary_and_validation():
    rows = [flight_stats(f.series, CHANNELS) for f in FLIGHTS if len(f.series) >= MIN_SAMPLES]
    summary = summarize(rows)
    assert summary["resid_p50_mps"]["p10"] <= summary["resid_p50_mps"]["median"]
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        flight_stats(FLIGHTS[0].series[:50], CHANNELS)
    with pytest.raises(ValueError):
        flight_stats(FLIGHTS[0].series, CHANNELS[:-1])
