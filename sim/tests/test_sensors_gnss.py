"""GNSS receiver: nominal statistics, jamming degrades then denies, spoofing drags off."""

from dataclasses import replace

import numpy as np
import pytest
from sensor_fixtures import rng, straight_truth

from sortie.sensors.attacks import Jammer, Spoofer
from sortie.sensors.flight import label_samples
from sortie.sensors.gnss import NO_FIX_HDOP, GnssSpec, simulate_gnss
from sortie.sensors.scenario import JAMMED, NORMAL, SPOOFED

SPEC = GnssSpec()
SPOOFER = Spoofer(
    on_sec=100.0,
    drift_mps=3.0,
    drift_dir_deg=0.0,
    ramp_sec=10.0,
    cn0_level_dbhz=49.0,
    cn0_spread_db=0.5,
    num_sats=10,
    hdop=0.8,
    noise_scale=0.3,
)


def _jammer_ahead(eirp_dbw: float) -> Jammer:
    """On the ground under the track, 4 km east of the start (the drone flies over it)."""
    return Jammer(north_m=0.0, east_m=4000.0, alt_m=2.0, eirp_dbw=eirp_dbw, on_sec=0.0)


def test_nominal_receiver_always_has_a_fix_with_realistic_signal():
    gnss = simulate_gnss(straight_truth(), SPEC, rng(1))
    assert gnss.fix.all()
    assert gnss.num_sats.min() >= SPEC.sats_in_view[0] - SPEC.masking_max_sats
    assert 38.0 < gnss.cn0_mean.mean() < 50.0
    assert gnss.cn0_std.mean() > 1.0  # real satellites differ in strength
    assert label_samples(gnss).max() == NORMAL


def test_nominal_position_error_is_metre_level():
    truth = straight_truth()
    gnss = simulate_gnss(truth, SPEC, rng(2))
    error = np.hypot(gnss.pos_n - truth.north_m, gnss.pos_e - truth.east_m)
    assert 0.2 < np.sqrt((error**2).mean()) < 5.0


def test_jamming_lowers_cn0_as_the_drone_closes_then_denies_the_fix():
    truth = straight_truth(260.0)  # ends ~100 m short of the jammer
    quiet = replace(SPEC, cn0_wander_db=0.0, masking_rate_per_sec=0.0)  # isolate the jammer
    gnss = simulate_gnss(truth, quiet, rng(3), jammer=_jammer_ahead(-30.0))
    tracked = gnss.fix
    smoothed = np.convolve(gnss.cn0_mean[tracked], np.ones(100) / 100, mode="valid")
    assert np.all(np.diff(smoothed[::100]) < 0)
    assert not gnss.fix[-50:].any()
    assert gnss.hdop[-1] == NO_FIX_HDOP
    labels = label_samples(gnss)
    assert labels[0] == NORMAL and labels[-1] == JAMMED


def test_weak_far_jammer_is_labelled_normal():
    gnss = simulate_gnss(straight_truth(60.0), SPEC, rng(4), jammer=_jammer_ahead(-90.0))
    assert gnss.fix.all() and label_samples(gnss).max() == NORMAL


def test_spoofer_drags_position_at_its_drift_rate_with_uniform_strong_signals():
    truth = straight_truth(200.0)
    gnss = simulate_gnss(truth, SPEC, rng(5), spoofer=SPOOFER)
    t = truth.t_sec
    late = t > SPOOFER.on_sec + SPOOFER.ramp_sec + 5
    offset = gnss.pos_n - truth.north_m
    rate = np.polyfit(t[late], offset[late], 1)[0]
    assert rate == pytest.approx(SPOOFER.drift_mps, rel=0.05)
    assert gnss.num_sats[late] == pytest.approx(10.0)
    assert gnss.cn0_std[late].mean() < 1.0
    labels = label_samples(gnss)
    assert set(labels[t < 100.0]) == {NORMAL} and set(labels[t >= 100.0]) == {SPOOFED}


def test_same_seed_gives_identical_readings():
    a = simulate_gnss(straight_truth(50.0), SPEC, rng(7), spoofer=SPOOFER)
    b = simulate_gnss(straight_truth(50.0), SPEC, rng(7), spoofer=SPOOFER)
    assert np.array_equal(a.pos_n, b.pos_n) and np.array_equal(a.cn0_mean, b.cn0_mean)


def test_spec_validation():
    with pytest.raises(ValueError):
        GnssSpec(sats_in_view=(5, 8))
    with pytest.raises(ValueError):
        GnssSpec(cn0_min_dbhz=20.0)
