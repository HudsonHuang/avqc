"""Tests for the DAC 44.1 kHz round-trip helpers (no weights needed)."""
import numpy as np
import pytest
import torch

from scripts.recon_dac44k import (
    SOURCE_SR,
    channel_evidence,
    slice_window,
    verify_same_stimulus,
)


class _FakeConv:
    def __init__(self, shape):
        self.weight = torch.zeros(shape)


def _fake_model(enc_shape, dec_shape):
    return type("M", (), {
        "encoder": type("E", (), {"conv1": _FakeConv(enc_shape)})(),
        "decoder": type("D", (), {"conv2": _FakeConv(dec_shape)})(),
    })()


def test_slice_window_takes_the_requested_window():
    sr = SOURCE_SR
    audio = np.arange(30 * sr, dtype=np.float32).reshape(-1, 1)
    seg = slice_window(audio, sr, 10.0, 10.0)
    assert seg.shape == (10 * sr, 1)
    assert seg[0, 0] == 10 * sr
    with pytest.raises(ValueError):
        slice_window(audio, sr, 25.0, 10.0)


def test_channel_evidence_reads_a_mono_codec_from_the_weights():
    model = _fake_model((64, 1, 7), (1, 96, 7))
    ev = channel_evidence(model)
    assert ev["io_channels"] == 1
    assert ev["encoder_first_conv_shape"] == [64, 1, 7]
    assert "mono" in ev["stereo_structure"]


def test_channel_evidence_would_show_a_joint_stereo_codec():
    model = _fake_model((32, 2, 7), (2, 96, 7))
    ev = channel_evidence(model)
    assert ev["io_channels"] == 2
    assert "joint" in ev["stereo_structure"]


def test_stimulus_check_rejects_a_different_window(tmp_path, monkeypatch):
    import scripts.recon_dac44k as mod
    import soundfile as sf

    track = "T"
    d = tmp_path / track
    d.mkdir()
    sf.write(d / "ref.wav", np.zeros((1000, 2), dtype=np.float32), mod.SOURCE_SR)
    monkeypatch.setattr(mod, "CANONICAL_REF", str(tmp_path))
    good = np.zeros((1000, 2), dtype=np.float32)
    mod.verify_same_stimulus(good, track)  # no raise
    bad = np.ones((1000, 2), dtype=np.float32) * 0.5
    with pytest.raises(SystemExit):
        mod.verify_same_stimulus(bad, track)
