"""Stereo / phase detectors: dual mono, polarity, mono compatibility, DC."""

from __future__ import annotations

import numpy as np

from avqc.metrics.phase import measure_phase, mono_sum_loss_db
from avqc.metrics.stereo import measure_stereo, stereo_stats
from tests.conftest import white_noise, sine, stereo


def test_dual_mono_is_flagged(fs):
    noise = white_noise(3.0, fs)
    result = measure_stereo(stereo(noise, noise))
    assert "dual_mono" in result.flags
    assert result.value < -40


def test_independent_stereo_is_not_dual_mono(fs):
    left = white_noise(3.0, fs, seed=1)
    right = white_noise(3.0, fs, seed=2)
    result = measure_stereo(stereo(left, right))
    assert "dual_mono" not in result.flags
    stats = result.details
    assert abs(stats["icc"]) < 0.1
    assert -3.0 < stats["stereo_width_db"] < 3.0


def test_channel_imbalance_is_flagged(fs):
    left = white_noise(2.0, fs, seed=3)
    right = left * 0.1
    result = measure_stereo(stereo(left, right))
    assert "channel_imbalance" in result.flags


def test_polarity_inversion_is_flagged(fs):
    left = white_noise(2.0, fs, seed=4)
    result = measure_phase(stereo(left, -left), fs)
    assert "polarity_inverted" in result.flags
    assert "mono_incompatible" in result.flags


def test_mono_compatibility_of_dual_mono(fs):
    left = white_noise(2.0, fs, seed=5)
    loss = mono_sum_loss_db(left, left)
    assert abs(loss) < 0.1


def test_uncorrelated_mono_sum_loses_three_db(fs):
    left = white_noise(2.0, fs, seed=6)
    right = white_noise(2.0, fs, seed=7)
    loss = mono_sum_loss_db(left, right)
    assert abs(loss + 3.0) < 0.5


def test_dc_offset_is_flagged(fs):
    tone = sine(1000, 2.0, fs, 0.1) + np.float32(0.05)
    result = measure_phase(stereo(tone, tone), fs)
    assert "dc_offset" in result.flags
    assert result.details["dc_offset"][0] > 0.04
