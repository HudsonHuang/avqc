"""Tests for band-resolved stereo metrics: ILD, IPD, coherence, mid/side, ITD.

Each test builds a stereo pair with a known inter-channel relationship so the
expected number is analytical, not a snapshot.
"""
import numpy as np
import pytest

from avqc.metrics.stereo import (
    align_pair,
    band_label,
    duplex_group,
    ild_per_band,
    interchannel_coherence_per_band,
    ipd_per_band,
    itd_lag,
    mid_side_snr,
    side_energy_ratio,
)

SR = 32000


def noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


def stereo(left, right):
    return np.stack([left, right])


def rotate_phase(x, deg):
    """Rotate the phase of a real signal's positive-frequency spectrum."""
    n = x.shape[0]
    f = np.fft.rfft(x)
    f = f * np.exp(1j * np.deg2rad(deg))
    return np.fft.irfft(f, n)


@pytest.mark.parametrize("dup", [0.5, 2.0])
def test_ild_detects_known_gain_difference(dup):
    n = 4 * SR
    left = noise(n, 0)
    right = noise(n, 1)
    ref = stereo(left, right)
    rec = stereo(left, dup * right)
    out = ild_per_band(ref, rec, SR)
    expected = 10.0 * np.log10(1.0 / dup**2)
    for label, band in out.items():
        assert band["status"] == "ok", label
        assert band["bias_db"] == pytest.approx(expected, abs=0.05), label


def test_ipd_detects_constant_phase_shift():
    n = 4 * SR
    left = noise(n, 2)
    # a coherent reference (L == R) so the reference IPD is well defined
    ref = stereo(left, left)
    rec = stereo(left, rotate_phase(left, 30.0))
    out = ipd_per_band(ref, rec, SR)
    for label, band in out.items():
        assert band["status"] == "ok", label
        assert abs(band["bias_deg"]) == pytest.approx(30.0, abs=2.0), label
        assert band["coherence_ref"] > 0.5


def test_ipd_is_nan_when_coherence_is_low():
    n = 4 * SR
    ref = stereo(noise(n, 4), noise(n, 5))          # independent channels
    rec = stereo(noise(n, 6), noise(n, 7))
    out = ipd_per_band(ref, rec, SR)
    assert out, "expected bands"
    low = 0
    for label, band in out.items():
        # invariant: a band below the coherence floor must not report an angle
        if band["coherence_ref"] < 0.5:
            assert band["status"] == "low_coherence", label
            assert np.isnan(band["bias_deg"]), label
            assert np.isnan(band["mae_deg"]), label
            assert np.isfinite(band["raw_bias_deg"]), label  # diagnostic only
            assert np.isfinite(band["raw_std_ratio"]), label  # diagnostics survive too
            low += 1
    # independent channels leave almost every band incoherent (the 62.5-125 Hz
    # band has only 4 bins, where even independent noise looks ~0.5 coherent)
    assert low >= 6, f"only {low} bands flagged low-coherence"


def test_mono_input_gives_zero_ipd_and_unit_coherence():
    n = 3 * SR
    x = noise(n, 8)
    sig = stereo(x, x)
    out = ipd_per_band(sig, sig, SR)
    for label, band in out.items():
        assert band["status"] == "ok", label
        assert abs(band["bias_deg"]) < 1e-6, label
        assert band["coherence_ref"] == pytest.approx(1.0, abs=1e-6), label
    coh = interchannel_coherence_per_band(sig, SR)
    for label, band in coh.items():
        assert band["coherence"] == pytest.approx(1.0, abs=1e-6), label


def test_silent_frames_are_gated_out():
    n = 3 * SR
    music = noise(n, 9)
    ref_loud = stereo(music, music)
    rec_loud = stereo(music, music)
    pad = np.zeros(SR)
    ref_padded = stereo(np.concatenate([pad, music]), np.concatenate([pad, music]))
    rec_padded = stereo(np.concatenate([pad, music]), np.concatenate([pad, music]))

    loud = ild_per_band(ref_loud, rec_loud, SR)
    padded = ild_per_band(ref_padded, rec_padded, SR)
    label = band_label(1000.0, 2000.0)
    total_frames = 1 + (len(ref_padded[0]) - 2048) // 512
    # the gate must drop the silence, so the usable frame count stays close to
    # the unpadded run and well below the raw frame count
    assert padded[label]["frames"] < total_frames * 0.85
    assert padded[label]["frames"] == pytest.approx(loud[label]["frames"], rel=0.1)
    assert padded[label]["bias_db"] == pytest.approx(loud[label]["bias_db"], abs=0.05)


def test_mid_side_snr_catches_side_degradation():
    n = 4 * SR
    mid = noise(n, 10)
    side = noise(n, 11)
    ref = stereo(mid + side, mid - side)
    rec = stereo(mid + 0.5 * side, mid - 0.5 * side)
    out = mid_side_snr(ref, rec)
    # side_ref = 2*side, side_rec = side -> signal power 4x, error power 1x
    assert out["side_snr_db"] == pytest.approx(10 * np.log10(4.0), abs=0.1)
    assert out["mid_snr_db"] > 30.0
    assert out["gap_db"] > 25.0


def test_side_energy_ratio_separates_narrowing_from_decorrelation():
    n = 4 * SR
    rng = np.random.default_rng(20)
    mid = rng.standard_normal(n)
    side = rng.standard_normal(n)
    ref = stereo(mid + side, mid - side)
    # narrowing: side kept, energy halved -> -6.02 dB, correlation stays high
    narrowed = stereo(mid + 0.5 * side, mid - 0.5 * side)
    out = side_energy_ratio(ref, narrowed)
    assert out["status"] == "ok"
    assert out["side_energy_ratio_db"] == pytest.approx(10 * np.log10(0.25), abs=0.1)
    assert out["side_corr"] > 0.99
    # decorrelation: side energy preserved, waveform unrelated -> ~0 dB, low corr
    other = np.random.default_rng(21).standard_normal(n)
    spread = stereo(mid + other, mid - other)
    out2 = side_energy_ratio(ref, spread)
    assert abs(out2["side_energy_ratio_db"]) < 1.0
    assert abs(out2["side_corr"]) < 0.1


def test_side_energy_ratio_is_unavailable_for_dual_mono_and_mono_refs():
    n = 2 * SR
    mid = noise(n, 22)
    side = noise(n, 23)
    ref = stereo(mid + side, mid - side)
    dual = stereo(mid, mid)
    out = side_energy_ratio(ref, dual)
    assert out["status"] == "side_removed"
    assert out["side_energy_ratio_db"] is None
    # reference itself has no side content -> ratio would be noise, not a number
    mono_ref = stereo(mid, mid)
    out2 = side_energy_ratio(mono_ref, mono_ref)
    assert out2["status"] == "no_side_content"
    assert out2["side_energy_ratio_db"] is None


def test_itd_lag_measures_channel_delay():
    n = 2 * SR
    left = noise(n, 12)
    ref = stereo(left, np.roll(left, 3))
    rec = stereo(left, np.roll(left, 6))
    out = itd_lag(ref, rec, SR)
    sample_us = 1e6 / SR
    assert out["lag_ref_samples"] == 3
    assert out["lag_rec_samples"] == 6
    assert out["delta_us"] == pytest.approx(3 * sample_us, abs=1e-6)
    assert out["status"] == "ok"


def test_align_pair_removes_known_delay():
    n = 2 * SR
    ref = stereo(noise(n, 13), noise(n, 14))
    rec = stereo(np.concatenate([np.zeros(7), ref[0][:-7]]),
                 np.concatenate([np.zeros(7), ref[1][:-7]]))
    ref_a, rec_a, info = align_pair(ref, rec, SR)
    assert info["lag_samples"] == 7
    assert ref_a.shape[1] == rec_a.shape[1]
    # after alignment the two stereo signals are identical again
    assert np.mean(np.abs(ref_a - rec_a)) < 1e-9


def test_band_labels_and_duplex_groups():
    assert band_label(62.5, 125) == "62.5-125"
    assert duplex_group(62.5, 125.0) == "itd"
    assert duplex_group(500.0, 1000.0) == "itd"
    assert duplex_group(1000.0, 2000.0) == "transition"
    assert duplex_group(2000.0, 4000.0) == "ild"
    assert duplex_group(8000.0, 14000.0) == "ild"


def test_mono_signal_raises_for_band_metrics():
    mono = np.zeros((1, SR))
    with pytest.raises(ValueError):
        ild_per_band(mono, mono, SR)
    with pytest.raises(ValueError):
        interchannel_coherence_per_band(mono, SR)
