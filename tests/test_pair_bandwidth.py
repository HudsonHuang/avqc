"""Reference-relative bandwidth: the reconstruction is never judged more
leniently than its own reference, and ref-vs-ref is an identity."""
import numpy as np
import pytest
import soundfile as sf

from avqc.flags import PAIR_REPLACED_FLAGS
from avqc.metrics.bandwidth import measure_bandwidth_pair
from avqc.pipeline import analyze_file, analyze_pair

SR = 44100


def noise(n=2 * SR, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def lowpass(x, cutoff_hz, sr=SR):
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    spec[freqs > cutoff_hz] = 0.0
    return np.fft.irfft(spec, len(x))


def stereo(sig, seed=1):
    return np.stack([sig, sig * 0.9 + 0.01 * noise(len(sig), seed)])


def write(path, audio):
    sf.write(path, audio.T.astype(np.float32), SR, subtype="FLOAT")
    return str(path)


def test_relative_flags_replace_absolute_bandwidth_flags():
    assert {"bandwidth_limited", "bandwidth_slightly_limited", "narrowband",
            "telephone_band"} <= set(PAIR_REPLACED_FLAGS)
    assert "bandwidth_loss" in __import__("avqc.pipeline", fromlist=["PENALTIES"]).PENALTIES


def test_identical_band_limited_pair_is_an_identity(tmp_path):
    ref = stereo(lowpass(noise(), 8000.0))
    ref_path = write(tmp_path / "ref.wav", ref)
    report = analyze_pair(ref_path, ref_path)
    assert report.score_audio_pair == report.score_audio
    assert "bandwidth_loss" not in report.pair_flags
    assert "bandwidth_loss_severe" not in report.pair_flags


def test_rec_never_judged_more_leniently_than_its_reference(tmp_path):
    """A decode that looks wider than a band-limited reference must not become
    a milder verdict: the reference's own severity is a floor."""
    ref = stereo(lowpass(noise(), 8000.0))            # reference: telephone band
    rec = stereo(noise(seed=3))                        # decode: full band (estimator artefact)
    ref_path = write(tmp_path / "ref.wav", ref)
    rec_path = write(tmp_path / "rec.wav", rec)
    ref_single = analyze_file(ref_path)
    pair = analyze_pair(ref_path, rec_path)
    assert "telephone_band" in ref_single.flags
    assert {"telephone_band", "narrowband"} & set(pair.pair_flags)
    assert pair.score_audio_pair <= ref_single.score_audio


def test_genuine_relative_loss_is_flagged(tmp_path):
    ref = stereo(noise())
    rec = stereo(lowpass(noise(seed=2), 12000.0))
    ref_path = write(tmp_path / "ref.wav", ref)
    rec_path = write(tmp_path / "rec.wav", rec)
    metric = measure_bandwidth_pair(ref, rec, SR)
    assert metric.value < 0.90
    assert {"bandwidth_loss", "bandwidth_loss_severe"} & set(metric.flags)
    pair = analyze_pair(ref_path, rec_path)
    assert pair.score_audio_pair <= pair.score_audio


def test_clean_identical_pair_has_no_bandwidth_penalty(tmp_path):
    ref = stereo(noise())
    ref_path = write(tmp_path / "ref.wav", ref)
    pair = analyze_pair(ref_path, ref_path)
    assert pair.score_audio_pair == pair.score_audio
    assert not {"bandwidth_loss", "bandwidth_loss_severe",
                "bandwidth_limited", "bandwidth_slightly_limited"} & set(pair.pair_flags)
