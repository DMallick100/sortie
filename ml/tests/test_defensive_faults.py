"""Benign sensor faults: deterministic, harmless to labels, and harmless to the pipeline."""

import numpy as np
import pytest
from sortie.sensors.channels import RawSensors, build_channels
from sortie.sensors.dataset import generate, generate_one

from sortie_ml.defensive.faults import PROFILES, apply_faults, fault_transform

N = 600


def healthy(n: int = N) -> RawSensors:
    t = np.arange(n) * 0.1
    ones = np.ones(n)
    return RawSensors(
        dt_sec=0.1,
        fix=ones.astype(bool),
        num_sats=20 * ones,
        cn0_mean=44 * ones,
        cn0_std=3 * ones,
        cn0_gap=0 * ones,
        hdop=0.7 * ones,
        pos_n=18 * t,
        pos_e=0 * t,
        alt_gnss=100 * ones,
        vel_n=18 * ones,
        vel_e=0 * ones,
        acc_n=0 * ones,
        acc_e=0 * ones,
        acc_d=-9.81 * ones,
        yaw_rate_dps=0 * ones,
        mag_heading_deg=0 * ones,
        baro_alt=100 * ones,
        airspeed=18 * ones,
    )


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_same_seed_same_flight_gives_identical_readings(profile):
    a = apply_faults(healthy(), PROFILES[profile], seed=5, mission_id=1, flight_id=2)
    b = apply_faults(healthy(), PROFILES[profile], seed=5, mission_id=1, flight_id=2)
    for name, value in vars(a).items():
        assert np.array_equal(value, vars(b)[name]), name


def test_input_is_not_modified_and_clean_profile_is_identity():
    raw = healthy()
    apply_faults(raw, PROFILES["severe"], seed=0, mission_id=0, flight_id=0)
    assert np.array_equal(raw.airspeed, healthy().airspeed)
    assert raw.fix.all()
    same = apply_faults(raw, PROFILES["clean"], seed=0, mission_id=0, flight_id=0)
    assert np.array_equal(build_channels(same), build_channels(raw))


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_faulted_readings_build_finite_channels(profile):
    for flight in range(20):
        raw = apply_faults(healthy(), PROFILES[profile], 3, 0, flight)
        assert np.isfinite(build_channels(raw)).all()


def test_missingness_only_removes_the_fix_for_short_spells():
    lost = [1 - apply_faults(healthy(), PROFILES["missing"], 1, 0, f).fix.mean() for f in range(50)]
    assert 0 < np.mean(lost) < 0.15


def test_families_draw_from_independent_streams():
    only = apply_faults(healthy(), PROFILES["missing"], 9, 4, 7)
    both = apply_faults(healthy(), PROFILES["combined"], 9, 4, 7)
    assert np.array_equal(only.fix, both.fix)


def test_transform_leaves_labels_and_metadata_classes_alone():
    task = (0, 1, "in", 11)
    clean = generate_one(task)
    faulted = generate_one(task, transform=fault_transform(PROFILES["severe"], 11, 0, 1))
    assert np.array_equal(clean.labels, faulted.labels)
    assert clean.meta.attack_class == faulted.meta.attack_class
    assert not np.array_equal(clean.series, faulted.series)


def test_transform_none_matches_the_dataset_generator():
    a = generate(3, seed=2)[2]
    b = generate_one((0, 2, "in", 2))
    assert np.array_equal(a.series, b.series)
