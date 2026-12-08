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


def producer_modules(flag: str) -> Tuple[str, ...]:
    """Modules that can emit ``flag`` (empty when the flag is unregistered)."""
    return FLAG_PRODUCERS.get(flag, ())
