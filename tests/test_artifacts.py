"""Clipping, dropouts, hum and edge silence."""

from __future__ import annotations

import numpy as np

from avqc.metrics.artifacts import (
    clipping_stats,
    detect_hum,
    detect_spectral_banding,
    detect_spectral_stripes,
    measure_artifacts,
    silence_events,
)
from tests.conftest import sine, stereo, white_noise


def test_clipping_is_detected(fs):
    clipped = np.clip(sine(440, 2.0, fs, 2.0), -1.0, 1.0)
    result = measure_artifacts(stereo(clipped, clipped), fs)
    assert "clipping" in result.flags
    assert result.value > 0.0
    assert result.details["clipping"]["longest_run"] >= 3


def test_clean_sine_is_not_clipped(fs):
    tone = sine(440, 2.0, fs, 0.5)
    result = measure_artifacts(stereo(tone, tone), fs)
    assert "clipping" not in result.flags


def test_internal_dropout_is_detected(fs):
    tone = sine(440, 3.0, fs, 0.3)
    t = np.arange(tone.size) / fs
    silent = (t > 1.0) & (t < 1.2)
    tone[silent] = 0.0
    result = measure_artifacts(stereo(tone, tone), fs)
    assert "internal_dropout" in result.flags
    events = result.details["silence"]["dropouts"]
    assert len(events) == 1
    assert 1.0 <= events[0]["start_s"] <= 1.1


def test_leading_silence_is_reported(fs):
    tone = sine(440, 2.0, fs, 0.3)
    tone[: fs] = 0.0
    result = measure_artifacts(stereo(tone, tone), fs)
    assert "leading_silence" in result.flags
    assert result.details["silence"]["leading_s"] >= 0.9


def test_hum_is_detected(fs):
    t = np.arange(3 * fs) / fs
    hum = 0.01 * np.sin(2 * np.pi * 50 * t) + 0.005 * np.sin(2 * np.pi * 100 * t)
    noise = white_noise(3.0, fs, amplitude=0.002, seed=11)
    signal = (hum + noise).astype(np.float32)
    hum_info = detect_hum(stereo(signal, signal), fs)
    assert hum_info["present"]
    assert hum_info["mains_hz"] == 50.0


def test_silence_events_all_silent(fs):
    audio = stereo(np.zeros(fs, dtype=np.float32), np.zeros(fs, dtype=np.float32))
    info = silence_events(audio, fs)
    assert info["silent"] is True


def test_clipping_stats_counts_runs(fs):
    x = np.zeros(1000, dtype=np.float32)
    x[100:110] = 1.0
    x[500] = 1.0
    stats = clipping_stats(stereo(x, x))
    assert stats["longest_run"] == 10
    assert stats["clip_events"] == 2


def test_spectral_stripe_is_detected(fs):
    t = np.arange(3 * fs) / fs
    rng = np.random.default_rng(21)
    noise = 0.02 * rng.standard_normal(t.size)
    signal = (noise + 0.02 * np.sin(2 * np.pi * 10000 * t)).astype(np.float32)
    result = detect_spectral_stripes(stereo(signal, signal), fs)
    assert result["flag"]
    assert any(abs(p["freq_hz"] - 10000) < 200 for p in result["stripes"])


def test_spectral_banding_flags_periodic_hf_buzz(fs):
    t = np.arange(3 * fs) / fs
    rng = np.random.default_rng(22)
    noise = 0.005 * rng.standard_normal(t.size)
    buzz = 0.08 * np.sin(2 * np.pi * 9000 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
    signal = (noise + buzz).astype(np.float32)
    result = detect_spectral_banding(stereo(signal, signal), fs)
    assert result["flag"]
    assert result["periodic_hf_burst"]["strength"] > 0.3
