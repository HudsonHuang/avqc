"""Stereophony: channel balance, inter-channel correlation, fake stereo.

A lot of "stereo" generated audio is actually dual mono: L == R sample for
sample.  It is not a codec bug -- it is the model never learning a stereo
field -- and it cannot be detected by listening on a phone speaker.  The same
applies to one-sided channels and wildly unbalanced mixes.

Definitions:
* ILD (inter-channel level difference) = 20 log10(rms_L / rms_R), dB.
* ICC (inter-channel coherence) = zero-lag Pearson correlation of L and R.
* stereo width = 20 log10(rms_side / rms_mid), dB, where
  mid=(L+R)/2, side=(L-R)/2.  Dual mono gives -inf.
* fake/mono-collapsed = side energy below -60 dB relative to mid.

Failure modes:
* True wide/natural stereo can have low ICC when sources are uncorrelated;
  low ICC alone is not a defect.  The defect flags here are *collapse* and
  *imbalance*, not "narrow".
* A perfectly centred mono recording delivered on two channels will be flagged
  as dual mono; that is intentional for this screening use case.
* For ambisonic / binaural content the stereo model is wrong; do not run it.
"""

from __future__ import annotations

import numpy as np

from ..types import MetricResult

__all__ = ["stereo_stats", "measure_stereo"]


def stereo_stats(audio: np.ndarray) -> dict:
    if audio.shape[0] < 2:
        return {}
    left = audio[0].astype(np.float64)
    right = audio[1].astype(np.float64)
    rms_l = float(np.sqrt(np.mean(left ** 2)) + 1e-12)
    rms_r = float(np.sqrt(np.mean(right ** 2)) + 1e-12)
    ild_db = 20.0 * np.log10(rms_l / rms_r)

    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        icc = 0.0
    else:
        icc = float(np.corrcoef(left, right)[0, 1])

    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    rms_mid = float(np.sqrt(np.mean(mid ** 2)) + 1e-12)
    rms_side = float(np.sqrt(np.mean(side ** 2)) + 1e-12)
    width_db = 20.0 * np.log10(rms_side / rms_mid)

    diff = left - right
    diff_ratio_db = 20.0 * np.log10(
        (float(np.sqrt(np.mean(diff ** 2))) + 1e-12) / (rms_l + rms_r) * 2.0
    )
    # "Dual mono" (sample-identical) is rare after lossy coding; the practical
    # failure is *near* dual mono: ICC > 0.99 and a side signal 20+ dB under mid.
    near_dual = bool(diff_ratio_db < -20.0 or (icc > 0.99 and width_db < -20.0))
    return {
        "ild_db": round(ild_db, 2),
        "icc": round(icc, 4),
        "stereo_width_db": round(width_db, 2),
        "dual_mono": bool(diff_ratio_db < -60.0),
        "near_dual_mono": near_dual,
        "diff_ratio_db": round(diff_ratio_db, 2),
        "rms_left": round(rms_l, 6),
        "rms_right": round(rms_r, 6),
    }


def measure_stereo(audio: np.ndarray, fs: int = 0, **_) -> MetricResult:
    """Stereo width / balance / dual-mono check.

    ``fs`` is accepted for a uniform metric signature but not needed.
    """
    if audio.shape[0] < 2:
        return MetricResult(
            name="stereo",
            value=None,
            unit="dB",
            details={"note": "mono source (<2 channels)"},
        ).flag("mono_source")
    stats = stereo_stats(audio)
    result = MetricResult(
        name="stereo",
        value=stats["stereo_width_db"],
        unit="dB",
        details=stats,
    )
    if stats["dual_mono"]:
        result.flag("dual_mono")
    elif stats["near_dual_mono"]:
        result.flag("near_dual_mono")
    if abs(stats["ild_db"]) > 6.0:
        result.flag("channel_imbalance")
    if stats["icc"] < -0.3:
        result.flag("anti_correlated_channels")
    return result
