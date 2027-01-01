"""GNSS receiver: satellites per receiver class, HDOP, jamming, and the two spoofing scopes."""

from dataclasses import replace

import numpy as np
import pytest
from sensor_fixtures import rng, straight_truth

from sortie.sensors.attacks import SPOOF_ALERT_LIMIT_M, Jammer, Spoofer
from sortie.sensors.constellations import (
    GLONASS,
    GPS,
    HDOP_GAIN,
    RECEIVER_CLASS_NAMES,
    hdop_for_count,
    sample_sky,
    satellite_count_range,
)
from sortie.sensors.flight import label_samples
from sortie.sensors.gnss import NO_FIX_HDOP, GnssSpec, _jammed_cn0, simulate_gnss
from sortie.sensors.scenario import JAMMED, NORMAL, SPOOFED, UNDETERMINED

SPEC = GnssSpec()
STEADY = replace(SPEC, cn0_wander_db=0.0, masking_rate_per_sec=0.0, flicker_frac=0.0)
SPOOFER = Spoofer(on_sec=100.0, drift_mps=3.0, drift_dir_deg=0.0, ramp_sec=10.0, noise_scale=0.3)
LIMITS = SPEC.cn0_limits_dbhz


def _jammer_ahead(eirp_dbw: float) -> Jammer:
    """On the ground under the track, 4 km east of the start (the drone flies over it)."""
    return Jammer(north_m=0.0, east_m=4000.0, alt_m=2.0, eirp_dbw=eirp_dbw, on_sec=0.0)


def test_satellites_in_view_stay_in_each_receiver_class_range():
    assert satellite_count_range("gps_only") == (7, 12)
    assert satellite_count_range("multi") == (18, 45)
    for name in RECEIVER_CLASS_NAMES:
        low, high = satellite_count_range(name)
        counts = {sample_sky(rng(i), name, 44.0, LIMITS).count for i in range(300)}
        assert min(counts) >= low and max(counts) <= high
        assert len(counts) > (high - low) // 2  # the range is actually used
    with pytest.raises(ValueError, match="receiver class"):
        satellite_count_range("l5_only")


def test_reported_satellites_never_exceed_the_sky_and_match_the_class():
    for name in RECEIVER_CLASS_NAMES:
        gnss = simulate_gnss(straight_truth(120.0), replace(SPEC, receiver_class=name), rng(3))
        low, high = satellite_count_range(name)
        assert low <= gnss.sats_in_view <= high
        assert gnss.num_sats.max() <= gnss.sats_in_view and gnss.fix.all()


def test_hdop_follows_the_satellite_count():
    assert hdop_for_count(np.array([27, 31, 45]), 1.0) == pytest.approx(
        [0.55, 0.51, 0.42], abs=0.01
    )
    assert hdop_for_count(np.array(4), 1.0) == pytest.approx(HDOP_GAIN)
    counts = np.arange(4, 46)
    assert np.all(np.diff(hdop_for_count(counts, 1.0)) < 0)  # more satellites, better geometry
    with pytest.raises(ValueError):
        hdop_for_count(counts, 0.0)
    gnss = simulate_gnss(straight_truth(120.0), SPEC, rng(4))
    assert gnss.hdop == pytest.approx(hdop_for_count(gnss.num_sats, SPEC.hdop_geometry))
    median = {
        name: np.median(
            simulate_gnss(straight_truth(60.0), replace(SPEC, receiver_class=name), rng(5)).hdop
        )
        for name in ("gps_only", "multi")
    }
    assert 0.8 < median["gps_only"] < 1.6 and 0.38 < median["multi"] < 0.7


def test_hdop_can_be_reported_in_steps():
    gnss = simulate_gnss(straight_truth(60.0), replace(SPEC, hdop_step=0.1), rng(6))
    assert np.allclose(gnss.hdop * 10, np.round(gnss.hdop * 10)) and gnss.hdop.min() >= 0.1


def test_constellations_have_their_own_cn0_level():
    gaps = []
    for i in range(200):
        sky = sample_sky(rng(i), "dual", 44.0, LIMITS)
        gps, glonass = sky.is_member(GPS.name), sky.is_member(GLONASS.name)
        gaps.append(sky.base_cn0_dbhz[gps].mean() - sky.base_cn0_dbhz[glonass].mean())
    assert np.mean(gaps) == pytest.approx(GPS.cn0_offset_db - GLONASS.cn0_offset_db, abs=0.4)
    gnss = simulate_gnss(straight_truth(60.0), replace(SPEC, receiver_class="gps_only"), rng(1))
    assert not gnss.cn0_gap.any()  # one constellation: no gap to report


def test_satellite_count_flickers_without_any_attack():
    busy = replace(SPEC, flicker_frac=0.25, flicker_dwell_sec=3.0)
    gnss = simulate_gnss(straight_truth(300.0), busy, rng(7))
    changes_per_min = (np.diff(gnss.num_sats) != 0).sum() / 5.0
    assert changes_per_min > 10 and gnss.fix.all() and label_samples(gnss).max() == NORMAL
    steady = simulate_gnss(straight_truth(300.0), STEADY, rng(7))
    assert np.ptp(steady.num_sats) == 0


def test_jamming_hits_every_constellation_and_weaker_signals_harder():
    truth = straight_truth(10.0)
    sky = sample_sky(rng(8), "multi", 44.0, LIMITS)
    nominal = np.full((truth.n, sky.count), 44.0)
    jammer = Jammer(north_m=0.0, east_m=500.0, alt_m=2.0, eirp_dbw=-30.0, on_sec=0.0)
    loss = (nominal - _jammed_cn0(nominal, sky, truth, jammer)).mean(axis=0)
    assert loss.min() > 3.0  # no constellation escapes an L1-band jammer
    by_name = {c.name: loss[sky.is_member(c.name)].mean() for c in sky.constellations}
    assert by_name["glonass"] > by_name["gps"] > by_name["galileo"]
    assert np.array_equal(_jammed_cn0(nominal, sky, truth, None), nominal)


def test_jamming_lowers_cn0_as_the_drone_closes_then_denies_the_fix():
    truth = straight_truth(260.0)  # ends ~100 m short of the jammer
    gnss = simulate_gnss(truth, STEADY, rng(3), jammer=_jammer_ahead(-24.0))
    smoothed = np.convolve(gnss.cn0_mean[gnss.fix], np.ones(100) / 100, mode="valid")
    assert np.all(np.diff(smoothed[::100]) < 0)
    assert not gnss.fix[-50:].any() and gnss.hdop[-1] == NO_FIX_HDOP
    assert gnss.num_sats[0] > gnss.num_sats[-1]
    labels = label_samples(gnss)
    assert labels[0] == NORMAL and labels[-1] == JAMMED


def test_weak_far_jammer_is_labelled_normal():
    gnss = simulate_gnss(straight_truth(60.0), SPEC, rng(4), jammer=_jammer_ahead(-90.0))
    assert gnss.fix.all() and label_samples(gnss).max() == NORMAL


def _drag_rate(gnss, truth, spoofer: Spoofer) -> float:
    late = truth.t_sec > spoofer.on_sec + spoofer.ramp_sec + 5
    return float(np.polyfit(truth.t_sec[late], (gnss.pos_n - truth.north_m)[late], 1)[0])


def test_all_constellation_spoof_drags_the_whole_fix_at_its_drift_rate():
    truth = straight_truth(200.0)
    gnss = simulate_gnss(truth, STEADY, rng(5), spoofer=replace(SPOOFER, sats_dropped=2))
    assert _drag_rate(gnss, truth, SPOOFER) == pytest.approx(SPOOFER.drift_mps, rel=0.05)
    late = truth.t_sec > 120.0
    assert gnss.spoof_weight[late] == pytest.approx(1.0)
    assert gnss.num_sats[late] == pytest.approx(gnss.sats_in_view - 2)  # no tell-tale new count
    assert gnss.hdop[late] == pytest.approx(hdop_for_count(gnss.num_sats[late], 1.0))
    labels = label_samples(gnss)
    assert set(labels[truth.t_sec < 100.0]) == {NORMAL}
    # 3 m/s after a 10 s ramp: 10 m of pull is reached 8.2 s after the capture at t = 100 s
    limit_sec = 100.0 + np.sqrt(2 * SPOOFER.ramp_sec * SPOOF_ALERT_LIMIT_M / SPOOFER.drift_mps)
    assert set(labels[(truth.t_sec >= 100.0) & (truth.t_sec < limit_sec - 0.2)]) == {UNDETERMINED}
    assert set(labels[truth.t_sec > limit_sec + 0.2]) == {SPOOFED}
    assert gnss.spoof_pull_m[labels == SPOOFED].min() >= SPOOF_ALERT_LIMIT_M


def test_a_spoof_too_weak_to_reach_the_alert_limit_is_never_labelled_an_attack():
    truth = straight_truth(150.0)
    feeble = replace(SPOOFER, scope="gps", drift_mps=0.3, ramp_sec=30.0)
    gnss = simulate_gnss(truth, STEADY, rng(5), spoofer=feeble)
    labels = label_samples(gnss)
    assert gnss.spoof_pull_m.max() < SPOOF_ALERT_LIMIT_M
    assert set(labels[truth.t_sec >= 100.0]) == {UNDETERMINED} and SPOOFED not in labels


def test_gps_only_spoof_pulls_a_multi_constellation_fix_by_the_spoofed_share():
    truth = straight_truth(200.0)
    partial = replace(SPOOFER, scope="gps")
    gnss = simulate_gnss(truth, STEADY, rng(5), spoofer=partial)
    weight = gnss.spoof_weight[truth.t_sec > 120.0]
    assert 7 / 45 <= weight.mean() <= 12 / 18  # GPS satellites / all satellites
    assert _drag_rate(gnss, truth, partial) == pytest.approx(
        SPOOFER.drift_mps * weight.mean(), rel=0.1
    )
    legacy = simulate_gnss(
        truth, replace(STEADY, receiver_class="gps_only"), rng(5), spoofer=partial
    )
    assert legacy.spoof_weight[-1] == 1.0  # a GPS-only receiver has nothing authentic left


def test_gps_only_spoof_leaves_a_cross_constellation_inconsistency():
    """Position jumps whenever the satellite mix changes, while Doppler velocity stays smooth."""
    truth = straight_truth(300.0)
    flicker = replace(SPEC, flicker_frac=0.25, flicker_dwell_sec=3.0, cn0_wander_db=0.0)

    def position_jumps(scope: str) -> float:
        spoofer = replace(SPOOFER, scope=scope, cn0_offset_db=6.0, cn0_spread_db=0.5)
        gnss = simulate_gnss(truth, flicker, rng(9), spoofer=spoofer)
        late = truth.t_sec[1:] > 200.0
        step = np.diff(gnss.pos_n) - gnss.vel_n[1:] * 0.1
        return float(np.abs(step[late]).max()), float(np.abs(gnss.cn0_gap[1:][late]).mean())

    gps_jump, gps_gap = position_jumps("gps")
    all_jump, all_gap = position_jumps("all")
    assert gps_jump > 1.0 > all_jump  # metres per sample vs centimetres
    assert gps_gap > 4.0 > all_gap + 1.0  # counterfeit GPS stands out from the authentic rest


def test_careful_spoofer_looks_normal_in_cn0_and_a_crude_one_does_not():
    truth = straight_truth(200.0)
    before, after = truth.t_sec < 95.0, truth.t_sec > 105.0

    def shift(spoofer: Spoofer) -> tuple[float, float]:
        gnss = simulate_gnss(truth, STEADY, rng(11), spoofer=spoofer)
        level = gnss.cn0_mean[after].mean() - gnss.cn0_mean[before].mean()
        return float(level), float(gnss.cn0_std[after].mean() - gnss.cn0_std[before].mean())

    careful = shift(replace(SPOOFER, cn0_offset_db=0.0, cn0_spread_db=3.0))
    crude = shift(replace(SPOOFER, cn0_offset_db=6.0, cn0_spread_db=0.5))
    assert abs(careful[0]) < 1.5 and abs(careful[1]) < 1.5
    assert crude[0] > 4.0 and crude[1] < -1.5


def test_five_hz_receiver_holds_counts_and_interpolates_position():
    gnss = simulate_gnss(straight_truth(60.0), replace(SPEC, rate_hz=5.0), rng(12))
    assert np.array_equal(gnss.num_sats[1::2], gnss.num_sats[0:-1:2])
    midpoints = (gnss.pos_e[0:-2:2] + gnss.pos_e[2::2]) / 2
    assert gnss.pos_e[1:-1:2] == pytest.approx(midpoints)


def test_same_seed_gives_identical_readings():
    a = simulate_gnss(straight_truth(50.0), SPEC, rng(7), spoofer=SPOOFER)
    b = simulate_gnss(straight_truth(50.0), SPEC, rng(7), spoofer=SPOOFER)
    c = simulate_gnss(straight_truth(50.0), SPEC, rng(8), spoofer=SPOOFER)
    assert np.array_equal(a.pos_n, b.pos_n) and np.array_equal(a.cn0_mean, b.cn0_mean)
    assert not np.array_equal(a.pos_n, c.pos_n)


def test_spec_validation():
    for bad in (
        {"receiver_class": "l5_only"},
        {"cn0_limits_dbhz": (20.0, 50.0)},
        {"flicker_frac": 0.9},
        {"rate_hz": 7.0},
        {"hdop_geometry": 0.0},
    ):
        with pytest.raises(ValueError):
            GnssSpec(**bad)


def test_latency_reports_where_the_antenna_was():
    truth = straight_truth(120.0)  # due east at 15 m/s
    exact = replace(STEADY, pos_corr_sigma_m=0.0, pos_white_sigma_m=0.0, vel_sigma_mps=0.0)
    late = simulate_gnss(truth, replace(exact, pos_latency_sec=0.2, vel_latency_sec=0.3), rng(1))
    assert (truth.east_m - late.pos_e)[50:] == pytest.approx(0.2 * 15.0, abs=1e-3)
    assert late.vel_e[50:] == pytest.approx(15.0, abs=1e-3)  # constant velocity: no visible lag
    on_time = simulate_gnss(truth, exact, rng(1))
    assert on_time.pos_e == pytest.approx(truth.east_m, abs=1e-9)
    with pytest.raises(ValueError):
        GnssSpec(pos_latency_sec=-0.1)


def test_late_satellites_make_the_count_rise_on_a_normal_flight():
    truth = straight_truth(300.0)
    gnss = simulate_gnss(truth, replace(STEADY, late_frac=0.3, late_window_sec=200.0), rng(2))
    assert gnss.num_sats[0] < gnss.num_sats[-1] == gnss.sats_in_view
    assert np.all(np.diff(gnss.num_sats) >= 0) and gnss.fix.all()
    assert label_samples(gnss).max() == NORMAL
    legacy = replace(STEADY, receiver_class="gps_only", late_frac=0.4)
    assert simulate_gnss(truth, legacy, rng(3)).num_sats.min() >= 5  # never starts without a fix
    with pytest.raises(ValueError):
        GnssSpec(late_frac=0.9)
