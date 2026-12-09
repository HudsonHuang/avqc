"""Phase-preservation gate: three correlations and the N/A verdict.

The gate exists because waveform metrics (SNR / side SNR / coherence / IPD)
silently produce meaningless numbers on a decoder that keeps content but not
phase — the WavTokenizer 40 Hz case (sample correlation 0.04, envelope 0.77,
spectrum 0.79 on MUSDB).  These tests pin the three regimes and the alignment.
"""

import numpy as np
import pytest

from avqc.metrics import measure_phase_fidelity


SR = 24000


def _music_like(n=SR * 2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * t)
    x = env * (0.4 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 437 * t))
    x += 0.02 * rng.standard_normal(n)
    return np.stack([x, 0.9 * x])


def test_preserved_signal_is_preserved():
    ref = _music_like()
    rng = np.random.default_rng(1)
    rec = ref + 0.01 * rng.standard_normal(ref.shape)
    res = measure_phase_fidelity(ref, rec, SR)
    assert res.details["status"] == "preserved"
    assert res.value > 0.95
    assert "phase_unreliable" not in res.flags
    assert len(res.details["per_channel"]) == 2


def test_phase_randomized_content_kept_is_phase_unreliable():
    """Magnitude spectrum kept frame by frame, phase randomized -> gate fires."""
    from scipy.signal import istft, stft

    ref = _music_like(seed=2)
    rec = np.empty_like(ref)
    rng = np.random.default_rng(3)
    for c in range(ref.shape[0]):
        _, _, z = stft(ref[c], fs=SR, nperseg=1024, noverlap=1024 - 256)
        phase = rng.uniform(-np.pi, np.pi, z.shape)
        _, y = istft(np.abs(z) * np.exp(1j * phase), fs=SR,
                     nperseg=1024, noverlap=1024 - 256)
        rec[c] = y[: ref.shape[1]] if y.shape[0] >= ref.shape[1] else np.pad(
            y, (0, ref.shape[1] - y.shape[0]))
    res = measure_phase_fidelity(ref, rec, SR)
    d = res.details
    assert d["status"] == "phase_unreliable"
    assert abs(d["sample_corr"]) < 0.2
    assert max(d["envelope_corr"], d["spectrum_corr"]) >= 0.3
    assert "phase_unreliable" in res.flags


def test_unrelated_noise_is_content_lost_not_phase_unreliable():
    ref = _music_like(seed=4)
    rng = np.random.default_rng(5)
    rec = 0.1 * rng.standard_normal(ref.shape)
    res = measure_phase_fidelity(ref, rec, SR)
    assert res.details["status"] == "content_lost"
    assert "content_lost" in res.flags


def test_lag_is_aligned_before_correlating():
    ref = _music_like(seed=6)
    delay = 123
    rec = np.concatenate([np.zeros((ref.shape[0], delay)), ref], axis=1)
    res = measure_phase_fidelity(ref, rec, SR)
    assert res.details["lag_samples"] == delay
    assert res.details["status"] == "preserved"
    assert res.value > 0.99


def test_channel_mismatch_raises():
    with pytest.raises(ValueError):
        measure_phase_fidelity(np.zeros((2, 100)), np.zeros((1, 100)), SR)
