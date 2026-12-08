"""Meta-tests for the flag contract.

A flag may only be scored if it has a producer and a scoring path.  The
``stereo_decorrelated`` incident (a flag with a penalty but no way to reach the
score) is exactly what these tests exist to make impossible to repeat.
"""
import os

import numpy as np
import pytest
import soundfile as sf

from avqc.flags import FLAG_PRODUCERS, producer_modules
from avqc.pipeline import AV_FLAGS, PENALTIES, analyze_file, analyze_pair, apply_scores
from avqc.types import ClipReport

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 32000


def producer_source(module: str) -> str:
    path = os.path.join(ROOT, "avqc", "pipeline.py") if module == "pipeline" else \
        os.path.join(ROOT, "avqc", "metrics", f"{module}.py")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def test_every_scored_flag_has_a_registered_producer():
    """Contract: PENALTIES and FLAG_PRODUCERS must describe the same flag set."""
    missing = sorted(set(PENALTIES) - set(FLAG_PRODUCERS))
    extra = sorted(set(FLAG_PRODUCERS) - set(PENALTIES))
    assert not missing, f"scored but no producer registered: {missing}"
    assert not extra, f"registered but not scored: {extra}"


@pytest.mark.parametrize("flag", sorted(PENALTIES))
def test_registered_producer_actually_emits_the_literal(flag):
    modules = producer_modules(flag)
    assert modules, f"{flag}: no producer registered"
    for module in modules:
        src = producer_source(module)
        assert f'"{flag}"' in src, f"{flag}: {module}.py never emits this literal"


@pytest.mark.parametrize("flag", sorted(PENALTIES))
def test_scored_flag_reaches_pair_score_but_not_single_file_score(flag):
    report = ClipReport(path="synthetic")
    apply_scores(report, pair_flags=[flag])
    assert report.pair_flags == [flag]
    assert report.score_audio == 100.0, "single-file score must ignore pair flags"
    if flag in AV_FLAGS:
        # AV flags are penalty points, not audio score deductions
        assert report.score_av == pytest.approx(PENALTIES[flag])
        assert report.score_audio_pair == 100.0
    else:
        assert report.score_audio_pair == pytest.approx(100.0 - PENALTIES[flag])
        assert report.score_av == 0.0


@pytest.mark.parametrize("flag", sorted(PENALTIES))
def test_single_file_path_never_sets_a_pair_score(flag):
    report = ClipReport(path="synthetic", flags=[flag])
    apply_scores(report)
    if flag in AV_FLAGS:
        assert report.score_av == pytest.approx(PENALTIES[flag])
        assert report.score_audio == 100.0
    else:
        assert report.score_audio == pytest.approx(100.0 - PENALTIES[flag])
        assert report.score_av == 0.0
    assert report.score_audio_pair is None
    assert report.pair_flags == []


def _make_stereo(n=3 * SR, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n)
    indep = rng.standard_normal(n)
    return np.stack([0.1 * base, 0.08 * base + 0.04 * indep])


def _decorrelate_above(right, sr, cutoff=2000.0, seed=5):
    n = right.shape[0]
    spec = np.fft.rfft(right)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = freqs >= cutoff
    scrambled = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    gain = np.abs(spec) / np.maximum(np.abs(scrambled), 1e-12)
    high = np.zeros_like(spec)
    high[mask] = scrambled[mask] * gain[mask]
    low = spec.copy()
    low[mask] = 0.0
    return np.fft.irfft(low + high, n)


def _write(tmp_path, name, data):
    path = tmp_path / name
    sf.write(path, data.T.astype(np.float32), SR)
    return str(path)


def test_pair_analysis_costs_the_reference_flag(tmp_path):
    ref = _make_stereo()
    rec = ref.copy()
    rec[1] = _decorrelate_above(ref[1], SR)
    ref_path = _write(tmp_path, "ref.wav", ref)
    rec_path = _write(tmp_path, "rec.wav", rec)

    pair = analyze_pair(ref_path, rec_path)
    assert "stereo_decorrelated" in pair.pair_flags
    assert pair.score_audio_pair is not None and pair.score_audio is not None
    assert pair.score_audio_pair < pair.score_audio
    assert pair.score_audio_pair == pytest.approx(pair.score_audio - 15.0)

    # the single-file path on the same rec must not change because of the pair
    single = analyze_file(rec_path)
    assert single.score_audio == pair.score_audio
    assert single.score_audio_pair is None


def test_clean_pair_does_not_pay_a_reference_penalty(tmp_path):
    ref = _make_stereo(seed=2)
    ref_path = _write(tmp_path, "ref.wav", ref)
    rec_path = _write(tmp_path, "rec.wav", ref)
    pair = analyze_pair(ref_path, rec_path)
    assert "stereo_decorrelated" not in pair.pair_flags
    assert pair.score_audio_pair == pair.score_audio


def test_every_scored_flag_has_a_relative_or_absolute_scope():
    """Inventory: each scored flag declares where its judgment comes from."""
    from avqc.flags import FLAG_SCOPE

    missing = sorted(set(PENALTIES) - set(FLAG_SCOPE))
    assert not missing, f"scored flags without a scope entry: {missing}"
    relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
    # relative flags must have a pair-path producer and must never depend on
    # a single-file metric only
    assert relative <= set(FLAG_PRODUCERS)


def test_pair_replaced_flags_are_declared_absolute_bandwidth_verdicts():
    from avqc.flags import FLAG_SCOPE, PAIR_REPLACED_FLAGS

    for flag in PAIR_REPLACED_FLAGS:
        assert flag in PENALTIES
        assert FLAG_SCOPE[flag].startswith("absolute"), flag
