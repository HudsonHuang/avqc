"""Loudness / true-peak correctness against analytic signals."""

from __future__ import annotations

import numpy as np

from avqc.metrics.loudness import (
    integrated_loudness,
    measure_loudness,
    true_peak_dbtp,
)
from tests.conftest import sine, stereo


def test_sine_lufs_matches_bs1770(fs):
    # A 1 kHz sine is the reference signal of BS.1770: at -20 dBFS it should
    # read about -20 LUFS (K-weighting is ~0 dB at 1 kHz).
    audio = stereo(sine(1000, 5.0, fs, 0.1), sine(1000, 5.0, fs, 0.1))
    lufs = integrated_loudness(audio, fs)
    assert abs(lufs - (-20.0)) < 0.5


def test_loudness_scales_with_gain(fs):
    quiet = stereo(sine(1000, 3.0, fs, 0.01), sine(1000, 3.0, fs, 0.01))
    loud = stereo(sine(1000, 3.0, fs, 0.1), sine(1000, 3.0, fs, 0.1))
    assert abs((integrated_loudness(loud, fs) - integrated_loudness(quiet, fs)) - 20.0) < 0.2


def test_silence_is_negative_infinity(fs):
    audio = np.zeros((2, fs), dtype=np.float32)
    assert integrated_loudness(audio, fs) == float("-inf")
    result = measure_loudness(audio, fs)
    assert "silent" in result.flags


def test_true_peak_of_full_scale_sine(fs):
    audio = stereo(sine(1000, 2.0, fs, 1.0), sine(1000, 2.0, fs, 1.0))
    tp = true_peak_dbtp(audio, fs)
    assert -0.3 < tp < 0.3


def test_true_peak_detects_inter_sample_peak(fs):
    # Construct a signal whose sample peak is below 1.0 but whose reconstructed
    # waveform exceeds it: alternating +1, -1 at Nyquist/2 with a phase shift.
    n = 4800
    t = np.arange(n) / fs
    x = 0.99 * np.sin(2 * np.pi * 11025 * t + 0.4)
    audio = stereo(x.astype(np.float32), x.astype(np.float32))
    sample_peak = 20 * np.log10(float(np.max(np.abs(x))))
    tp = true_peak_dbtp(audio, fs)
    assert tp >= sample_peak + 0.01


def test_measure_loudness_flags_true_peak(fs):
    audio = stereo(sine(1000, 2.0, fs, 1.2), sine(1000, 2.0, fs, 1.2))
    result = measure_loudness(audio, fs)
    assert "true_peak_clipping" in result.flags
    assert result.details["true_peak_dbtp"] > 0


def test_absolute_gate_with_sparse_blocks_does_not_raise():
    """Regression: a quiet tail below the -70 LUFS gate used to raise IndexError.

    The gating masks are indexed against the kept-energies array, not against
    the already absolute-gated subset; mixing the two broke on real material
    with a very quiet lead-in (found on a MUSDB reconstruction clip).
    """
    from avqc.metrics.loudness import integrated_loudness, measure_loudness

    fs = 32000
    t = np.arange(int(2.0 * fs), dtype=np.float32) / fs
    loud = 0.25 * np.sin(2 * np.pi * 1000 * t)
    quiet = (1e-5 * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32)
    audio = np.stack([np.concatenate([loud, quiet]), np.concatenate([loud, quiet])])

    value = integrated_loudness(audio, fs)
    assert np.isfinite(value)
    result = measure_loudness(audio, fs)
    assert result.value is not None
    assert "silent" not in result.flags
