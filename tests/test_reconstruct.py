"""Tests for reconstruction (bug-screening) metrics."""
import os
import numpy as np
import soundfile as sf
import pytest

from avqc.metrics.reconstruct import (
    compare_pair,
    measure_correlation,
    measure_mel_distance,
    measure_snr,
    measure_structure,
)


@pytest.fixture
def sine(tmp_path):
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([x, x * 0.9], axis=1).astype(np.float32)
    path = tmp_path / "ref.wav"
    sf.write(path, stereo, sr, subtype="PCM_16")
    return path, stereo, sr


def test_identical_passes(tmp_path, sine):
    ref, data, sr = sine
    rec = tmp_path / "rec.wav"
    sf.write(rec, data, sr, subtype="PCM_16")
    results = compare_pair(str(ref), str(rec))
    assert results["structure"].value == 0
    assert results["snr"].value > 40          # PCM16 round-trip is near-exact
    assert results["correlation"].value > 0.999
    assert results["mel_distance"].value < 1.0


def test_noise_lowers_snr_and_mel(tmp_path, sine):
    ref, data, sr = sine
    rng = np.random.default_rng(0)
    noisy = (data + 0.05 * rng.standard_normal(data.shape)).astype(np.float32)
    rec = tmp_path / "rec_noisy.wav"
    sf.write(rec, noisy, sr, subtype="PCM_16")
    results = compare_pair(str(ref), str(rec))
    assert 0 < results["snr"].value < 40
    assert results["mel_distance"].value > 0


def test_duration_mismatch_flagged(tmp_path, sine):
    ref, data, sr = sine
    rec = tmp_path / "short.wav"
    sf.write(rec, data[: sr // 2], sr, subtype="PCM_16")
    res = measure_structure(str(ref), str(rec))
    assert res.value == 1
    assert "duration_mismatch" in res.flags


def test_channel_mismatch_flagged(tmp_path, sine):
    ref, data, sr = sine
    rec = tmp_path / "mono.wav"
    sf.write(rec, data[:, 0], sr, subtype="PCM_16")
    res = measure_structure(str(ref), str(rec))
    assert "channels_mismatch" in res.flags


def test_metrics_are_metric_results(sine):
    ref, data, sr = sine
    res = measure_snr(data.T, data.T, sr)
    assert res.name == "snr" and res.unit == "dB"
    corr = measure_correlation(data.T, data.T)
    assert corr.name == "correlation"
    mel = measure_mel_distance(data.T, data.T, sr)
    assert mel.name == "mel_distance" and mel.unit == "dB"
