"""Time-varying wind and the air-data sensors it disturbs."""

from dataclasses import replace

import numpy as np
import pytest
from sensor_fixtures import SPEED_MPS, rng, straight_truth

from sortie.disturbance import Wind
from sortie.sensors.air_data import AirDataSpec, simulate_air_data
from sortie.sensors.wind_field import (
    CALM_FIELD_SPEC,
    WindField,
    WindFieldSpec,
    simulate_wind_field,
)

TRUTH = straight_truth(1800.0)
CALM = simulate_wind_field(TRUTH, CALM_FIELD_SPEC, rng(0))
EXACT = AirDataSpec(
    mag_noise_deg=0.0,
    mag_hard_iron_max_deg=0.0,
    heading_wander_deg=0.0,
    baro_noise_m=0.0,
    baro_drift_max_mps=0.0,
    airspeed_noise_mps=0.0,
    airspeed_scale_error_max=0.0,
    airspeed_offset_max_mps=0.0,
    trim_sideslip_max_deg=0.0,
    turn_skid_max_sec=0.0,
    trim_aoa_deg=(0.0, 0.0),
)


def _field(**parts) -> WindField:
    zeros = np.zeros(TRUTH.n)
    return WindField(**{**{k: zeros for k in ("slow_n", "slow_e", "gust_n", "gust_e")}, **parts})


def test_turbulence_has_the_requested_intensity_and_correlation_time():
    spec = WindFieldSpec(
        slow_sigma_mps=0.0,
        front_rate_per_sec=0.0,
        turbulence_sigma_mps=1.2,
        turbulence_length_m=300.0,
    )
    field = simulate_wind_field(TRUTH, spec, rng(1))
    gust = field.gust_n
    assert gust.std() == pytest.approx(1.2, rel=0.15) and abs(gust.mean()) < 0.3
    tau_samples = int(300.0 / SPEED_MPS / 0.1)  # L / V = 20 s
    correlation = np.corrcoef(gust[:-tau_samples], gust[tau_samples:])[0, 1]
    assert correlation == pytest.approx(np.exp(-1.0), abs=0.12)
    assert not field.slow_n.any() and not np.array_equal(field.gust_n, field.gust_e)


def test_slow_wind_wanders_and_fronts_step_it():
    drifting = WindFieldSpec(slow_sigma_mps=1.0, front_rate_per_sec=0.0, turbulence_sigma_mps=0.0)
    slow = simulate_wind_field(TRUTH, drifting, rng(2)).slow_n
    assert 0.4 < slow.std() < 1.6 and np.abs(np.diff(slow)).max() < 0.2  # slow, not jumpy
    fronts = WindFieldSpec(
        slow_sigma_mps=0.0,
        front_rate_per_sec=1.0 / 200.0,
        front_step_mps=(3.0, 3.0),
        front_ramp_sec=(5.0, 5.0),
        turbulence_sigma_mps=0.0,
    )
    stepped = simulate_wind_field(TRUTH, fronts, rng(3)).slow_n
    in_ten_seconds = np.abs(stepped[100:] - stepped[:-100]).max()
    assert in_ten_seconds >= 3.0 - 1e-9 and np.abs(np.diff(stepped)).max() <= 3.0 / 50 * 3 + 1e-9


def test_calm_field_is_zero_and_the_field_is_seeded_and_validated():
    assert not any(v.any() for v in vars(CALM).values())
    a = simulate_wind_field(TRUTH, WindFieldSpec(), rng(4))
    b = simulate_wind_field(TRUTH, WindFieldSpec(), rng(4))
    assert np.array_equal(a.gust_e, b.gust_e) and np.array_equal(a.slow_n, b.slow_n)
    with pytest.raises(ValueError):
        WindFieldSpec(turbulence_sigma_mps=-1.0)
    with pytest.raises(ValueError):
        WindFieldSpec(turbulence_length_m=0.0)


def test_exact_sensors_in_calm_air_read_the_truth():
    air = simulate_air_data(TRUTH, EXACT, CALM, rng(5))
    assert air.airspeed_mps == pytest.approx(SPEED_MPS, abs=1e-3)
    assert air.mag_heading_deg == pytest.approx(90.0, abs=1e-3)
    assert np.abs(air.sideslip_deg).max() < 1e-6
    assert air.baro_alt_m == pytest.approx(TRUTH.alt_m)


def test_headwind_gust_raises_airspeed_and_a_crosswind_gust_becomes_sideslip():
    # Flying east: a gust blowing west (east component -2) is a headwind.
    head = simulate_air_data(TRUTH, EXACT, _field(gust_e=np.full(TRUTH.n, -2.0)), rng(6))
    assert head.airspeed_mps == pytest.approx(SPEED_MPS + 2.0, abs=1e-3)
    cross = simulate_air_data(TRUTH, EXACT, _field(gust_n=np.full(TRUTH.n, 2.0)), rng(6))
    expected = np.degrees(np.arctan2(2.0, SPEED_MPS))
    assert np.abs(cross.sideslip_deg) == pytest.approx(expected, abs=1e-3)
    assert cross.mag_heading_deg == pytest.approx(90.0, abs=1e-3)  # too fast for the nose
    assert cross.airspeed_mps == pytest.approx(SPEED_MPS, abs=1e-3)  # pitot reads along the nose


def test_slow_wind_change_turns_the_nose_instead_of_slipping():
    air = simulate_air_data(TRUTH, EXACT, _field(slow_n=np.full(TRUTH.n, 2.0)), rng(7))
    expected = np.degrees(np.arctan2(SPEED_MPS, -2.0))  # nose swings into the new wind
    assert air.mag_heading_deg == pytest.approx(expected, abs=1e-3)
    assert np.abs(air.sideslip_deg).max() < 1e-6
    assert air.airspeed_mps == pytest.approx(np.hypot(SPEED_MPS, 2.0), abs=1e-3)


def test_calibration_errors_stay_within_spec():
    spec = replace(EXACT, airspeed_scale_error_max=0.1, airspeed_offset_max_mps=0.5)
    means = [simulate_air_data(TRUTH, spec, CALM, rng(i)).airspeed_mps.mean() for i in range(40)]
    errors = np.array(means) - SPEED_MPS
    assert np.abs(errors).max() <= SPEED_MPS * 0.1 + 0.5 and errors.std() > 0.3
    biased = replace(EXACT, mag_hard_iron_max_deg=8.0, heading_wander_deg=3.0)
    heading = simulate_air_data(TRUTH, biased, CALM, rng(8)).mag_heading_deg - 90.0
    assert abs(heading.mean()) <= 8.0 + 1.0 and heading.std() == pytest.approx(3.0, rel=0.35)


def test_angle_of_attack_and_sideslip_make_the_pitot_read_low():
    aoa = simulate_air_data(TRUTH, replace(EXACT, trim_aoa_deg=(8.0, 8.0)), CALM, rng(9))
    assert aoa.airspeed_mps == pytest.approx(SPEED_MPS * np.cos(np.radians(8.0)), abs=1e-3)
    slip = simulate_air_data(TRUTH, replace(EXACT, trim_sideslip_max_deg=4.0), CALM, rng(9))
    assert slip.airspeed_mps.mean() < SPEED_MPS and np.ptp(slip.sideslip_deg) < 1e-6


def test_constant_wind_alone_causes_no_sideslip():
    windy = straight_truth(300.0, wind=Wind(north_mps=4.0, east_mps=0.0))
    field = simulate_wind_field(windy, CALM_FIELD_SPEC, rng(0))
    air = simulate_air_data(windy, EXACT, field, rng(10))
    assert np.abs(air.sideslip_deg).max() < 1e-6


def test_air_data_spec_rejects_bad_terms():
    with pytest.raises(ValueError):
        AirDataSpec(baro_noise_m=-0.1)
    with pytest.raises(ValueError):
        AirDataSpec(trim_aoa_deg=(5.0, 2.0))
