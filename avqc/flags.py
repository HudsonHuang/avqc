"""Flag contract: every scored flag must have a producer and a scoring path.

This module exists because of a real defect: ``stereo_decorrelated`` was added
to ``PENALTIES`` but nothing could ever put it into a score, so a report could
show "flagged 9/10" next to an unchanged ``score_audio``.  The table below is
the contract that prevents a repeat: a flag may only appear in ``PENALTIES`` if
it is listed here with the module that emits it, and
``tests/test_flag_reachability.py`` checks both directions mechanically.

Producer names are module stems: ``avqc/metrics/<name>.py`` or ``pipeline`` for
flags the pipeline itself appends.
"""

from __future__ import annotations

from typing import Dict, Tuple

FLAG_PRODUCERS: Dict[str, Tuple[str, ...]] = {
    # pipeline-level (file cannot be probed / decoded / no video track)
    "audio_missing": ("pipeline",),
    "decode_error": ("pipeline",),
    "no_video": ("pipeline",),
    # per-file metrics
    "silent": ("loudness",),
    "very_quiet": ("loudness",),
    "too_loud": ("loudness",),
    "true_peak_clipping": ("loudness",),
    "true_peak_over": ("loudness",),
    "no_spectral_content": ("bandwidth",),
    "narrowband": ("bandwidth",),
    "telephone_band": ("bandwidth",),
    "bandwidth_limited": ("bandwidth",),
    "bandwidth_slightly_limited": ("bandwidth",),
    "codec_bandwidth_ceiling": ("bandwidth",),
    "bandwidth_unverified": ("bandwidth",),
    "bandwidth_loss": ("bandwidth",),
    "bandwidth_loss_severe": ("bandwidth",),
    "clipping": ("artifacts",),
    "internal_dropout": ("artifacts",),
    "leading_silence": ("artifacts",),
    "trailing_silence": ("artifacts",),
    "mains_hum": ("artifacts",),
    "transient_artifacts": ("artifacts",),
    "spectral_stripe": ("artifacts",),
    "dc_offset": ("phase",),
    "polarity_inverted": ("phase",),
    "mono_incompatible": ("phase",),
    "mono_compatibility_loss": ("phase",),
    "mono_source": ("phase", "stereo"),
    "dual_mono": ("stereo",),
    "near_dual_mono": ("stereo",),
    "channel_imbalance": ("stereo",),
    "anti_correlated_channels": ("stereo",),
    "sync_offset_severe": ("sync",),
    "sync_offset_large": ("sync",),
    "sync_low_confidence": ("sync",),
    # reference-based (only produced on the pair path)
    "stereo_decorrelated": ("stereo",),
}


#: Absolute bandwidth verdicts are replaced on the pair path by
#: ``bandwidth_pair`` (reference-relative).  They stay in the single-file score.
PAIR_REPLACED_FLAGS = frozenset({
    "bandwidth_limited",
    "bandwidth_slightly_limited",
    "narrowband",
    "telephone_band",
    "no_spectral_content",
    "codec_bandwidth_ceiling",
    "bandwidth_unverified",
})

#: Where each flag's judgment comes from.  "relative" flags need a reference
#: and only exist on the pair path; "absolute" flags describe a property of the
#: file itself and remain valid with or without a reference.
FLAG_SCOPE = {
    "bandwidth_loss": "relative",
    "bandwidth_loss_severe": "relative",
    "stereo_decorrelated": "relative",
    "bandwidth_limited": "absolute (replaced on pair path by bandwidth_pair)",
    "bandwidth_slightly_limited": "absolute (replaced on pair path by bandwidth_pair)",
    "narrowband": "absolute (replaced on pair path by bandwidth_pair)",
    "telephone_band": "absolute (replaced on pair path by bandwidth_pair)",
    "no_spectral_content": "absolute (replaced on pair path by bandwidth_pair)",
    "codec_bandwidth_ceiling": "absolute (replaced on pair path by bandwidth_pair)",
    "bandwidth_unverified": "absolute (replaced on pair path by bandwidth_pair)",
    "silent": "absolute (a silent file is silent regardless of the reference)",
    "very_quiet": "absolute (deliverable loudness is a property of the file)",
    "too_loud": "absolute (deliverable loudness is a property of the file)",
    "true_peak_clipping": "absolute (physical clipping, reference-independent)",
    "true_peak_over": "absolute (physical headroom, reference-independent)",
    "clipping": "absolute (physical clipping, reference-independent)",
    "dc_offset": "absolute (physical offset, reference-independent)",
    "polarity_inverted": "absolute (checked against the reference in phase metric; the flag is physical)",
    "mono_incompatible": "absolute (how the file folds down is a property of the file)",
    "mono_compatibility_loss": "absolute (how the file folds down is a property of the file)",
    "mono_source": "absolute (channel count is a property of the file)",
    "dual_mono": "absolute (sample-identical channels are a property of the file)",
    "near_dual_mono": "absolute (stereo width of the file; narrowing needs its own relative metric)",
    "channel_imbalance": "absolute (balance is a property of the file)",
    "anti_correlated_channels": "absolute (polarity relationship is a property of the file)",
    "internal_dropout": "absolute (missing audio is missing regardless of the reference)",
    "leading_silence": "absolute (a property of the deliverable)",
    "trailing_silence": "absolute (a property of the deliverable)",
    "mains_hum": "absolute (physical interference, reference-independent)",
    "transient_artifacts": "absolute (physical artifacts, reference-independent)",
    "spectral_stripe": "absolute (physical artifact, reference-independent)",
    "audio_missing": "absolute (no audio track)",
    "decode_error": "absolute (cannot decode)",
    "no_video": "absolute (no video track)",
    "sync_offset_severe": "absolute (AV sync is measured against the video track)",
    "sync_offset_large": "absolute (AV sync is measured against the video track)",
    "sync_low_confidence": "absolute (confidence gate, weight 0)",
}


def producer_modules(flag: str) -> Tuple[str, ...]:
    """Modules that can emit ``flag`` (empty when the flag is unregistered)."""
    return FLAG_PRODUCERS.get(flag, ())
