"""Effective bandwidth: low-passed signals must be caught, full-band not."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from avqc.metrics.bandwidth import effective_bandwidth, measure_bandwidth
from tests.conftest import sine, stereo, white_noise


def _lowpass(x: np.ndarray, cutoff: float, fs: int, order: int = 8) -> np.ndarray:
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def test_fullband_noise_is_wide(fs):
    noise = white_noise(4.0, fs, amplitude=0.05)
    audio = stereo(noise, np.roll(noise, 7))
    stats = effective_bandwidth(audio, fs)
    assert stats["bandwidth_hz"] > 20000


def test_lowpass_at_8k_is_detected(fs):
    noise = white_noise(4.0, fs, amplitude=0.05)
    filtered = _lowpass(noise, 8000, fs)
    audio = stereo(filtered, filtered)
    result = measure_bandwidth(audio, fs)
    assert 7000 < result.value < 12000
    assert result.flags, "a 8 kHz band-limited signal must raise a flag"


def test_lowpass_at_16k_is_flagged_as_limited(fs):
    noise = white_noise(4.0, fs, amplitude=0.05)
    filtered = _lowpass(noise, 16000, fs)
    audio = stereo(filtered, filtered)
    result = measure_bandwidth(audio, fs)
    assert 14000 < result.value < 19000
    assert "bandwidth_slightly_limited" in result.flags or "bandwidth_limited" in result.flags


def test_tone_only_has_narrow_bandwidth(fs):
    tone = sine(1000, 3.0, fs, 0.1)
    result = measure_bandwidth(stereo(tone, tone), fs)
    assert result.value < 3000
    assert "narrowband" in result.flags
