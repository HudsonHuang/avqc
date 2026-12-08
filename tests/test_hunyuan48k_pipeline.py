"""Tests for the Hunyuan DAC-VAE 48k pipeline helpers (no weights needed)."""
import numpy as np
import pytest

from scripts.recon_hunyuan48k import (
    channel_evidence,
    downmix_stereo,
    duplicate_mono,
)


class _FakeConv:
    def __init__(self, shape):
        self.weight_v = np.zeros(shape, dtype=np.float32)


class _FakeSequential(list):
    pass


class _FakeModel:
    """Minimal stand-in exposing only the two tensors channel_evidence reads."""

    def __init__(self, enc_shape, dec_shape):
        self.encoder = type("E", (), {"block": [_FakeConv(enc_shape)]})()
        # real decoder ends with [Snake1d, WNConv1d, Tanh]; [-2] is the conv
        self.decoder = type("D", (), {"model": [None, _FakeConv(dec_shape), None]})()


def test_downmix_is_the_average_of_both_channels():
    stereo = np.array([[1.0, 3.0], [-1.0, 1.0]])
    assert np.allclose(downmix_stereo(stereo), [2.0, 0.0])


def test_duplicate_mono_makes_dual_mono():
    mono = np.array([0.5, -0.25])
    out = duplicate_mono(mono)
    assert out.shape == (2, 2)
    assert np.array_equal(out[:, 0], mono)
    assert np.array_equal(out[:, 1], mono)


def test_channel_evidence_reads_channels_from_weights():
    model = _FakeModel(enc_shape=(128, 1, 7), dec_shape=(1, 1, 7))
    ev = channel_evidence(model)
    assert ev["in_channels"] == 1
    assert ev["out_channels"] == 1
    assert ev["io_channels"] == 1
    assert ev["encoder_first_conv_shape"] == [128, 1, 7]


def test_channel_evidence_would_show_a_stereo_codec():
    model = _FakeModel(enc_shape=(32, 2, 7), dec_shape=(2, 1, 7))
    ev = channel_evidence(model)
    assert ev["io_channels"] == 2


def test_downmix_rejects_bad_shape():
    with pytest.raises(ValueError):
        downmix_stereo(np.zeros((10,)))
    with pytest.raises(ValueError):
        duplicate_mono(np.zeros((10, 2)))
