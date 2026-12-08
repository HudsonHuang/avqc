"""The screening score is split into an audio part and an AV penalty."""
from avqc.pipeline import apply_scores, audio_score, av_penalty
from avqc.types import ClipReport


def _scored(flags):
    rep = ClipReport(path="x.wav")
    rep.flags = list(flags)
    apply_scores(rep)
    return rep


def test_av_only_flag():
    rep = _scored(["sync_offset_severe"])
    assert rep.score_audio == 100      # no audio penalty
    assert rep.score_av == 15          # AV penalty points
    assert rep.score == 85             # 100 - 15


def test_audio_only_flag():
    rep = _scored(["clipping"])
    assert rep.score_audio == 80
    assert rep.score_av == 0
    assert rep.score == 80


def test_mixed_flags_split_correctly():
    rep = _scored(["sync_offset_large", "near_dual_mono"])
    assert rep.score_audio == 94       # 100 - 6
    assert rep.score_av == 8
    assert rep.score == 86


def test_zero_weight_av_flags():
    rep = _scored(["no_video", "sync_low_confidence"])
    assert rep.score_audio == 100
    assert rep.score_av == 0
    assert rep.score == 100


def test_helpers_match_report():
    flags = ["clipping", "sync_offset_severe", "dual_mono"]
    rep = _scored(flags)
    assert rep.score_audio == audio_score(flags)
    assert rep.score_av == av_penalty(flags)
