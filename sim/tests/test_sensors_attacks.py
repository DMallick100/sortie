"""Jamming link budget and spoofer drag-off: the physics the detector has to learn."""

import numpy as np
import pytest

from sortie.sensors.attacks import (
    CA_CHIP_RATE_HZ,
    Jammer,
    Spoofer,
    effective_cn0_dbhz,
    free_space_loss_db,
    jam_to_signal_db,
    spoof_offset,
)

JAMMER = Jammer(north_m=0.0, east_m=0.0, alt_m=0.0, eirp_dbw=-40.0, on_sec=10.0)
SPOOFER = Spoofer(
    on_sec=20.0,
    drift_mps=3.0,
    drift_dir_deg=90.0,
    ramp_sec=10.0,
    cn0_offset_db=5.0,
    cn0_spread_db=0.5,
    noise_scale=0.3,
)


def test_free_space_loss_is_96_db_at_one_km_and_6_db_per_doubling():
    loss = free_space_loss_db(np.array([1000.0, 2000.0]))
    assert loss[0] == pytest.approx(96.4, abs=0.1)
    assert loss[1] - loss[0] == pytest.approx(6.02, abs=0.01)


def test_jam_to_signal_grows_monotonically_as_the_drone_approaches():
    ranges = np.linspace(5000.0, 50.0, 200)
    t = np.full_like(ranges, 60.0)
    js = jam_to_signal_db(JAMMER, t, ranges, np.zeros_like(ranges), np.zeros_like(ranges))
    assert np.all(np.diff(js) > 0)


def test_jammer_is_silent_before_switch_on():
    js = jam_to_signal_db(JAMMER, np.array([0.0, 10.0]), np.ones(2), np.zeros(2), np.zeros(2))
    assert js[0] == -np.inf and np.isfinite(js[1])


def test_effective_cn0_falls_with_interference_and_is_unchanged_without():
    assert effective_cn0_dbhz(np.array(45.0), np.array(-np.inf), 2.0) == pytest.approx(45.0)
    js = np.linspace(0.0, 60.0, 50)
    eff = effective_cn0_dbhz(np.full_like(js, 45.0), js, 2.0)
    assert np.all(np.diff(eff) < 0)
    assert eff[-1] < 27.0  # strong jamming pushes C/N0 below the tracking threshold


def test_three_db_loss_when_interference_equals_thermal_noise():
    cn0 = 44.0
    js = 10 * np.log10(10 ** (-cn0 / 10) * 2.0 * CA_CHIP_RATE_HZ)
    effective = effective_cn0_dbhz(np.array(cn0), np.array(js), 2.0)
    assert effective == pytest.approx(cn0 - 3.01, abs=0.01)


def test_spoof_drift_reaches_its_rate_after_the_ramp_and_is_zero_before():
    t = np.arange(0.0, 100.0, 0.1)
    off_n, off_e, vel_n, vel_e = spoof_offset(SPOOFER, t)
    before = t < SPOOFER.on_sec
    assert not off_e[before].any() and not vel_e[before].any()
    after = t > SPOOFER.on_sec + SPOOFER.ramp_sec
    rate = np.gradient(off_e, t)[after]
    assert rate == pytest.approx(SPOOFER.drift_mps, rel=1e-6)
    assert vel_e[after] == pytest.approx(3.0)
    assert np.abs(off_n).max() < 1e-9  # drifting due east
    assert off_e[-1] == pytest.approx(3.0 * (t[-1] - 20.0 - 5.0), rel=1e-6)


def test_attack_parameters_are_validated():
    with pytest.raises(ValueError):
        Jammer(0, 0, 0, -40, 0, q_factor=0)
    with pytest.raises(ValueError):
        Spoofer(on_sec=0, drift_mps=1, drift_dir_deg=0, ramp_sec=0)  # zero ramp
    with pytest.raises(ValueError, match="scope"):
        Spoofer(on_sec=0, drift_mps=1, drift_dir_deg=0, ramp_sec=5, scope="galileo")
    with pytest.raises(ValueError):
        Spoofer(on_sec=0, drift_mps=1, drift_dir_deg=0, ramp_sec=5, sats_dropped=-1)


def test_a_slower_chip_rate_gives_less_protection_against_the_same_interference():
    js = np.array(30.0)
    fast = effective_cn0_dbhz(np.array(44.0), js, 2.0, chip_rate_hz=2.046e6)
    slow = effective_cn0_dbhz(np.array(44.0), js, 2.0, chip_rate_hz=0.511e6)
    assert slow < effective_cn0_dbhz(np.array(44.0), js, 2.0) < fast
