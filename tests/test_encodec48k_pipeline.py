"""Tests for the 48 kHz Encodec round-trip helpers (no weights needed)."""
import numpy as np
import pytest

from scripts.recon_encodec48k import (
    SOURCE_SR,
    TARGET_SR,
    resample_ratio,
    slice_window,
    to_target_rate,
    verify_same_stimulus,
)


def test_resample_ratio_is_the_reduced_129_pair():
    assert resample_ratio(44100, 48000) == (160, 147)
    assert resample_ratio(48000, 44100) == (147, 160)


def test_slice_window_takes_the_requested_window():
    sr = SOURCE_SR
    audio = np.arange(30 * sr, dtype=np.float32).reshape(-1, 1)
    seg = slice_window(audio, sr, 10.0, 10.0)
    assert seg.shape == (10 * sr, 1)
    assert seg[0, 0] == 10 * sr
    with pytest.raises(ValueError):
        slice_window(audio, sr, 25.0, 10.0)


def test_to_target_rate_length_and_channels():
    sr = SOURCE_SR
    rng = np.random.default_rng(0)
    stereo = rng.standard_normal((10 * sr, 2)).astype(np.float32)
    out = to_target_rate(stereo, sr, TARGET_SR)
    assert out.shape == (10 * TARGET_SR, 2)
    assert out.dtype == np.float32


def test_stimulus_check_rejects_a_different_window(tmp_path, monkeypatch):
    import scripts.recon_encodec48k as mod

    track = "trackA"
    ref_dir = tmp_path / track
    ref_dir.mkdir(parents=True)
    import soundfile as sf

    good = (0.1 * np.random.default_rng(1).standard_normal((SOURCE_SR, 2))).astype(np.float32)
    sf.write(ref_dir / "ref.wav", good, SOURCE_SR, subtype="FLOAT")
    monkeypatch.setattr(mod, "RECON_REF", str(tmp_path))

    assert verify_same_stimulus(good, track)["maxabs_diff"] == pytest.approx(0.0)

    shifted = np.roll(good, 17, axis=0)
    with pytest.raises(SystemExit):
        verify_same_stimulus(shifted, track)
