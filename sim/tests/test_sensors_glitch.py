"""Normal-flight receiver hiccups: garbage output that the channel builder must mask."""

from dataclasses import replace

import numpy as np
import pytest
from sensor_fixtures import rng, straight_truth

from sortie.sensors.channels import CHANNEL_INDEX, HDOP_MAX_VALID, RawSensors, build_channels
from sortie.sensors.flight import label_samples
from sortie.sensors.gnss import GnssSpec, simulate_gnss
from sortie.sensors.gnss_glitch import GLITCH_MAX_SATS, GlitchSpec, glitch_masks
from sortie.sensors.scenario import NORMAL

GLITCHY = GlitchSpec(rate_per_sec=1.0 / 30.0, flag_lag_sec=(0.5, 1.0))
SPEC = replace(GnssSpec(), glitch=GLITCHY)


def _channels(gnss, n: int) -> np.ndarray:
    zeros = np.zeros(n)
    raw = RawSensors(
        dt_sec=0.1,
        fix=gnss.fix,
        num_sats=gnss.num_sats,
        cn0_mean=gnss.cn0_mean,
        cn0_std=gnss.cn0_std,
        cn0_gap=gnss.cn0_gap,
        hdop=gnss.hdop,
        pos_n=gnss.pos_n,
        pos_e=gnss.pos_e,
        alt_gnss=gnss.alt_m,
        vel_n=gnss.vel_n,
        vel_e=gnss.vel_e,
        acc_n=zeros,
        acc_e=zeros,
        acc_d=zeros,
        yaw_rate_dps=zeros,
        mag_heading_deg=np.full(n, 90.0),
        baro_alt=np.full(n, 100.0),
        airspeed=np.full(n, 15.0),
    )
    return build_channels(raw)


def test_glitch_outputs_are_garbage_but_the_flight_is_still_labelled_normal():
    truth = straight_truth(600.0)
    gnss = simulate_gnss(truth, SPEC, rng(1))
    assert gnss.glitch.any() and label_samples(gnss).max() == NORMAL
    assert np.all(gnss.hdop[gnss.glitch] == GLITCHY.hdop_sentinel)
    assert gnss.num_sats[gnss.glitch].max() <= GLITCH_MAX_SATS
    assert np.abs(gnss.pos_n - truth.north_m)[gnss.glitch].min() > 1e6
    assert (gnss.fix & gnss.glitch).any()  # HDOP already invalid while the flag still says 3D
    assert not gnss.fix[gnss.glitch].all()  # and later the flag drops too


def test_channel_builder_masks_every_glitch_sample():
    truth = straight_truth(600.0)
    gnss = simulate_gnss(truth, SPEC, rng(2))
    channels = _channels(gnss, truth.n)
    valid = channels[:, CHANNEL_INDEX["gnss_valid"]] > 0.5
    assert not valid[gnss.glitch].any() and valid.mean() > 0.8
    assert channels[:, CHANNEL_INDEX["gnss_hdop"]].max() <= HDOP_MAX_VALID
    assert np.abs(channels[:, CHANNEL_INDEX["gnss_dpos_n"]]).max() < 15.0
    assert np.abs(channels[:, CHANNEL_INDEX["vel_resid_e"]]).max() < 5.0


def test_no_glitches_by_default_and_masks_are_seeded():
    assert not simulate_gnss(straight_truth(300.0), GnssSpec(), rng(3)).glitch.any()
    a, b = glitch_masks(6000, GLITCHY, rng(4)), glitch_masks(6000, GLITCHY, rng(4))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    invalid, no_fix = a
    assert invalid.any() and not (no_fix & ~invalid).any()  # the flag only drops inside a glitch


def test_glitch_spec_validation():
    with pytest.raises(ValueError):
        GlitchSpec(rate_per_sec=-1.0)
    with pytest.raises(ValueError):
        GlitchSpec(duration_sec=(3.0, 1.0))
