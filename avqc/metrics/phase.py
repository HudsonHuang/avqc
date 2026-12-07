"""Polarity, DC offset and mono compatibility.

Phase is the invisible half of audio quality.  Amplitude/envelope metrics are
structurally blind to it: a signal and its all-pass-distorted version have the
same magnitude spectrum, the same envelope, the same loudness.  Yet phase
errors are audible (hollow / "underwater" / lost transients) and, for stereo,
they collapse the image when summed to mono.

This module measures the three phase problems that a screening tool can
actually prove from the waveform:

* **polarity inversion** -- one channel is the negative of the other;
* **mono compatibility** -- energy lost when L and R are summed, i.e. how much
  of the mix disappears on a mono speaker;
* **DC offset** -- a constant bias, which wastes headroom and can thump.

It deliberately does *not* try to estimate "phase distortion" per se: without a
reference there is no unique answer.  The failure mode is documented:
a legitimately very wide, decorrelated stereo mix can lose up to ~3 dB when
summed to mono; that is normal physics, not a defect.  We only flag loss
beyond 6 dB.

Tooling note: the K-weighted loudness block and this block are independent;
do not average their flags into one "audio score" without keeping the
evidence.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, csd, sosfilt

from ..types import MetricResult

__all__ = ["mono_sum_loss_db", "ipd_stats", "measure_phase"]


def mono_sum_loss_db(left: np.ndarray, right: np.ndarray) -> float:
    """Energy change when summing to mono, in dB.

    Reference is the incoherent-sum power ``sqrt((P_L + P_R)/2)``; two
    uncorrelated channels therefore give about -3 dB, perfectly correlated
    identical channels 0 dB, anti-phase -inf dB.
    """
    l = left.astype(np.float64)
    r = right.astype(np.float64)
    mono = (l + r) / 2.0
    p_mono = float(np.mean(mono ** 2))
    p_ref = (float(np.mean(l ** 2)) + float(np.mean(r ** 2))) / 2.0
    if p_ref <= 0:
        return 0.0
    if p_mono <= 0:
        return float("-inf")
    return float(10.0 * np.log10(p_mono / p_ref))


def _band_vector_strength(left: np.ndarray, right: np.ndarray, fs: int, lo: float, hi: float) -> dict:
    """Mean inter-channel phase difference and its vector strength in a band."""
    nperseg = min(4096, left.size)
    freqs, pxy = csd(left, right, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    sel = (freqs >= lo) & (freqs <= hi)
    if not np.any(sel):
        return {"mean_ipd_deg": 0.0, "vector_strength": 0.0, "band": [lo, hi]}
    phase = np.exp(1j * np.angle(pxy[sel]))
    strength = float(abs(np.mean(phase)))
    mean_deg = float(np.degrees(np.angle(np.mean(phase))))
    return {
        "mean_ipd_deg": round(mean_deg, 1),
        "vector_strength": round(strength, 3),
        "band": [lo, hi],
    }


def ipd_stats(audio: np.ndarray, fs: int) -> dict:
    if audio.shape[0] < 2:
        return {}
    left, right = audio[0], audio[1]
    return {
        "low_100_500": _band_vector_strength(left, right, fs, 100, 500),
        "mid_500_2000": _band_vector_strength(left, right, fs, 500, 2000),
        "high_2000_8000": _band_vector_strength(left, right, fs, 2000, 8000),
    }


def measure_phase(audio: np.ndarray, fs: int, **_) -> MetricResult:
    n_ch = audio.shape[0]
    dc = [float(np.mean(audio[ch])) for ch in range(n_ch)]
    details: dict = {"dc_offset": [round(v, 6) for v in dc]}
    result = MetricResult(name="phase", value=None, unit="dB", details=details)

    if max(abs(v) for v in dc) > 0.01:
        result.flag("dc_offset")

    if n_ch < 2:
        result.value = None
        result.flag("mono_source")
        return result

    left, right = audio[0], audio[1]
    loss = mono_sum_loss_db(left, right)
    details["mono_sum_loss_db"] = None if loss == float("-inf") else round(loss, 2)
    details["polarity_inverted"] = False
    if np.std(left) > 1e-9 and np.std(right) > 1e-9:
        icc = float(np.corrcoef(left, right)[0, 1])
        details["broadband_icc"] = round(icc, 4)
        if icc < -0.3:
            details["polarity_inverted"] = True
            result.flag("polarity_inverted")
    details["ipd"] = ipd_stats(audio, fs)

    result.value = None if loss == float("-inf") else round(loss, 2)
    if loss == float("-inf") or loss < -10.0:
        result.flag("mono_incompatible")
    elif loss < -6.0:
        result.flag("mono_compatibility_loss")
    return result
