"""Tests for the mature-codec and mono-codec reconstruction helpers."""
import numpy as np
import pytest
import soundfile as sf

from scripts.recon_codecs import measure_lag, slice_window
from scripts.recon_encodec32k import resample_441_to_32, verify_same_stimulus


def test_measure_lag_handles_stereo_arrays_without_allocating_terabytes():
    # regression: rfft on a 2-D array pads the *channel* axis to the FFT size
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((16000, 2)).astype(np.float32)
    shifted = np.concatenate([np.zeros((37, 2), np.float32), ref[:-37]])
    assert measure_lag(ref, shifted) == 37


def test_measure_lag_is_zero_for_identical_arrays():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((8000, 2)).astype(np.float32)
    assert measure_lag(ref, ref.copy()) == 0


def test_slice_window_rejects_out_of_range():
    sr = 44100
    audio = np.zeros((30 * sr, 2), np.float32)
    assert slice_window(audio, sr, 10.0, 10.0).shape == (10 * sr, 2)
    with pytest.raises(ValueError):
        slice_window(audio, sr, 25.0, 10.0)


def test_resample_441_to_32_length_and_channels():
    rng = np.random.default_rng(2)
    stereo = rng.standard_normal((44100, 2)).astype(np.float32)
    out = resample_441_to_32(stereo)
    assert out.shape == (32000, 2)
    assert out.dtype == np.float32


def test_encodec32k_stimulus_rejects_a_different_window(tmp_path, monkeypatch):
    import scripts.recon_encodec32k as mod

    track = "T"
    d = tmp_path / track
    d.mkdir()
    sf.write(d / "ref.wav", np.zeros((2000, 2), dtype=np.float32), mod.SOURCE_SR)
    monkeypatch.setattr(mod, "CANONICAL_REF", str(tmp_path))
    good = np.zeros((2000, 2), dtype=np.float32)
    mod.verify_same_stimulus(good, track)  # no raise
    bad = np.full((2000, 2), 0.25, dtype=np.float32)
    with pytest.raises(SystemExit):
        mod.verify_same_stimulus(bad, track)
