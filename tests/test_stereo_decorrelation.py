"""Tests for the stereo-collapse flag (reference-based)."""
import numpy as np
import pytest
import soundfile as sf

from avqc.metrics.reconstruct import compare_pair
from avqc.metrics.stereo import integrated_band_coherence, stereo_decorrelation

SR = 32000


def noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


def make_stereo(n=5 * SR, seed=0):
    """A stereo pair with a real, coherent image in every band."""
    base = noise(n, seed)
    indep = noise(n, seed + 1)
    left = base
    right = 0.8 * base + 0.4 * indep
    return np.stack([left, right])


def decorrelate_above(right, sr, cutoff_hz=2000.0, seed=7):
    """Replace the content above the cutoff with independent noise of equal power."""
    n = right.shape[0]
    spec = np.fft.rfft(right)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = freqs >= cutoff_hz
    scrambled = np.fft.rfft(noise(n, seed))
    magnitude_ratio = np.abs(spec) / np.maximum(np.abs(scrambled), 1e-12)
    high = np.zeros_like(spec)
    high[mask] = scrambled[mask] * magnitude_ratio[mask]
    low = spec.copy()
    low[mask] = 0.0
    return np.fft.irfft(low + high, n)


def test_clean_round_trip_does_not_flag():
    ref = make_stereo()
    out = stereo_decorrelation(ref, ref, SR)
    assert out["flag"] is False
    assert out["bands_evaluated"] >= 2


def test_high_frequency_decorrelation_flags():
    ref = make_stereo()
    rec = ref.copy()
    rec[1] = decorrelate_above(ref[1], SR)
    out = stereo_decorrelation(ref, rec, SR)
    assert out["flag"] is True
    assert any(r.startswith("coherence_ratio") for r in out["reasons"])
    band = out["bands"]["4000-8000"]
    assert band["ratio"] is not None and band["ratio"] < 0.5


def test_relative_criterion_ignores_plain_gain_change():
    """A gain change moves ILD but not coherence; it must not trigger collapse."""
    ref = make_stereo()
    rec = ref.copy()
    rec[1] = 0.6 * ref[1]
    out = stereo_decorrelation(ref, rec, SR)
    assert out["flag"] is False


def test_mono_input_does_not_flag():
    base = noise(4 * SR, 3)
    mono = np.stack([base, base])
    out = stereo_decorrelation(mono, mono, SR)
    assert out["status"] == "ok"
    assert out["flag"] is False
    assert out["min_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_single_channel_input_is_reported_as_mono():
    one = np.zeros((1, SR))
    out = stereo_decorrelation(one, one, SR)
    assert out["status"] == "mono"
    assert out["flag"] is False


def test_no_image_in_reference_means_no_evaluation():
    """Independent channels: the reference has no image, so collapse is undefined."""
    ref = np.stack([noise(4 * SR, 11), noise(4 * SR, 12)])
    rec = np.stack([noise(4 * SR, 13), noise(4 * SR, 14)])
    out = stereo_decorrelation(ref, rec, SR)
    # only bands where the reference happens to look coherent may be evaluated
    assert out["bands_evaluated"] <= 2
    # no image in the reference means no evidence of collapse, so no flag; the
    # low-coherence bands still expose raw IPD diagnostics (labelled as such),
    # but they are not allowed to fire the side condition
    assert out["flag"] is False


def test_integrated_coherence_matches_definition():
    sig = make_stereo(2 * SR)
    coh = integrated_band_coherence(sig, SR)
    assert 0.0 < coh["4000-8000"] <= 1.0 + 1e-9


def test_compare_pair_reports_the_flag(tmp_path):
    ref = make_stereo(2 * SR)
    rec = ref.copy()
    rec[1] = decorrelate_above(ref[1], SR)
    ref_path = tmp_path / "ref.wav"
    rec_path = tmp_path / "rec.wav"
    sf.write(ref_path, ref.T.astype(np.float32), SR)
    sf.write(rec_path, rec.T.astype(np.float32), SR)
    results = compare_pair(str(ref_path), str(rec_path))
    assert "stereo_decorrelation" in results
    assert "stereo_decorrelated" in results["stereo_decorrelation"].flags

    clean_path = tmp_path / "clean.wav"
    sf.write(clean_path, ref.T.astype(np.float32), SR)
    clean = compare_pair(str(ref_path), str(clean_path))["stereo_decorrelation"]
    assert "stereo_decorrelated" not in clean.flags


def test_flag_is_in_the_penalty_table():
    """The flag must cost points like any other audio defect (same tier as telephone_band)."""
    from avqc.pipeline import AV_FLAGS, PENALTIES

    assert PENALTIES["stereo_decorrelated"] == 15
    assert "stereo_decorrelated" not in AV_FLAGS
