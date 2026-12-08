"""Programme loudness, true peak and dynamics.

Definitions follow ITU-R BS.1770-4 (integrated loudness / gating), EBU R128
(loudness range), and ITU-R BS.1770-4 Annex 2 (true peak, 4x oversampling).

Failure modes (documented on purpose):
* BS.1770 is calibrated for broadcast-style programme material. A 5 s clip that
  is mostly a single impact will report a very low integrated loudness even if
  the impact is loud; the gating removes silence but not sparse content.
* True peak from 4x polyphase oversampling underestimates inter-sample peaks
  above ~20 kHz content and for heavily clipped masters; it is a screening
  value, not a compliance meter.
* Channel weights are only defined for mono/stereo here. For >2 channels the
  standard 5.1 weights are applied in stream order, which is a heuristic.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import lfilter, resample_poly

from ..types import MetricResult

__all__ = [
    "k_weighting_coeffs",
    "apply_k_weighting",
    "integrated_loudness",
    "loudness_range",
    "true_peak_dbtp",
    "sample_peak_dbfs",
    "measure_loudness",
]

_ABSOLUTE_GATE_LUFS = -70.0
_RELATIVE_GATE_LU = -10.0
_BLOCK_S = 0.400
_STEP_S = 0.100
_SHORT_TERM_S = 3.0


def k_weighting_coeffs(fs: int) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Return the two cascaded biquads of the BS.1770 K-weighting filter.

    Stage 1 is the high-shelf (+4 dB above ~1.7 kHz), stage 2 the 38 Hz
    high-pass.  Coefficients are derived from the analogue prototypes in the
    recommendation so that any sample rate works.
    """
    # Stage 1: high shelf.
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    k = np.tan(np.pi * f0 / fs)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ]
    )
    a1 = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    )
    # Stage 2: high pass.
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = np.tan(np.pi * f0 / fs)
    a0 = 1.0 + k / q + k * k
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array(
        [
            1.0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0,
        ]
    )
    return (b1, a1), (b2, a2)


def apply_k_weighting(audio: np.ndarray, fs: int) -> np.ndarray:
    """Apply K-weighting to ``(channels, samples)`` audio."""
    (b1, a1), (b2, a2) = k_weighting_coeffs(fs)
    out = np.empty_like(audio, dtype=np.float64)
    for ch in range(audio.shape[0]):
        y = lfilter(b1, a1, audio[ch].astype(np.float64))
        out[ch] = lfilter(b2, a2, y)
    return out


def _channel_weights(n_channels: int) -> np.ndarray:
    if n_channels <= 2:
        return np.ones(n_channels)
    # 5.1 in stream order: L R C LFE Ls Rs (LFE excluded by standard).
    weights = np.ones(n_channels)
    if n_channels >= 6:
        weights[3] = 0.0
        weights[4] = weights[5] = 1.41
    return weights


def _block_energies(
    weighted: np.ndarray, fs: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-block weighted mean-square energies and block start times."""
    n = weighted.shape[1]
    block = max(1, int(round(_BLOCK_S * fs)))
    step = max(1, int(round(_STEP_S * fs)))
    weights = _channel_weights(weighted.shape[0])
    starts = np.arange(0, max(1, n - block + 1), step)
    energies = np.empty(len(starts), dtype=np.float64)
    for i, s in enumerate(starts):
        seg = weighted[:, s : s + block]
        ms = np.mean(seg * seg, axis=1)
        # BS.1770 sums the weighted channel powers; it does NOT average them.
        # Two identical channels are 3 dB louder than one, by design.
        energies[i] = float(np.sum(weights * ms))
    return energies, starts / float(fs)


def integrated_loudness(audio: np.ndarray, fs: int) -> float:
    """Integrated loudness in LUFS (BS.1770-4 with absolute + relative gating).

    Returns ``-inf`` for digital silence.
    """
    weighted = apply_k_weighting(audio, fs)
    energies, _ = _block_energies(weighted, fs)
    keep = energies > 0
    if not np.any(keep):
        return float("-inf")
    kept = energies[keep]
    loudness = -0.691 + 10.0 * np.log10(kept)
    abs_gated = loudness > _ABSOLUTE_GATE_LUFS
    if not np.any(abs_gated):
        return float("-inf")
    relative_gate = (
        -0.691
        + 10.0 * np.log10(np.mean(kept[abs_gated]))
        + _RELATIVE_GATE_LU
    )
    # ``final`` and ``abs_gated`` are indexed against ``kept``; mixing them with
    # the already-gated subset (as an earlier version did) raises IndexError as
    # soon as one block falls below the absolute gate.
    final = (loudness > relative_gate) & abs_gated
    if not np.any(final):
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(np.mean(kept[final])))


def loudness_range(audio: np.ndarray, fs: int) -> float:
    """EBU R128 loudness range (LRA) in LU.

    Uses 3 s short-term windows with 1 s hop; returns ``0.0`` when fewer than
    two windows are available or the material is silent.
    """
    weighted = apply_k_weighting(audio, fs)
    n = weighted.shape[1]
    win = int(round(_SHORT_TERM_S * fs))
    hop = int(round(1.0 * fs))
    if n < win:
        return 0.0
    weights = _channel_weights(weighted.shape[0])
    vals: List[float] = []
    for s in range(0, n - win + 1, hop):
        seg = weighted[:, s : s + win]
        ms = np.mean(seg * seg, axis=1)
        e = float(np.sum(weights * ms))
        if e > 0:
            vals.append(-0.691 + 10.0 * np.log10(e))
    if len(vals) < 2:
        return 0.0
    vals_arr = np.array(vals)
    vals_arr = vals_arr[vals_arr > _ABSOLUTE_GATE_LUFS]
    if vals_arr.size < 2:
        return 0.0
    return float(np.percentile(vals_arr, 95) - np.percentile(vals_arr, 10))


def true_peak_dbtp(audio: np.ndarray, fs: int, oversample: int = 4) -> float:
    """True peak in dBTP via polyphase oversampling (BS.1770-4 Annex 2)."""
    peak = 0.0
    for ch in range(audio.shape[0]):
        x = audio[ch].astype(np.float64)
        if x.size == 0:
            continue
        up = resample_poly(x, oversample, 1)
        peak = max(peak, float(np.max(np.abs(up))))
    if peak <= 0:
        return float("-inf")
    return float(20.0 * np.log10(peak))


def sample_peak_dbfs(audio: np.ndarray) -> float:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 0:
        return float("-inf")
    return float(20.0 * np.log10(peak))


def measure_loudness(audio: np.ndarray, fs: int, **_) -> MetricResult:
    """Integrated loudness + true peak + LRA, with screening flags."""
    lufs = integrated_loudness(audio, fs)
    tp = true_peak_dbtp(audio, fs)
    sp = sample_peak_dbfs(audio)
    lra = loudness_range(audio, fs)
    result = MetricResult(
        name="loudness",
        value=None if lufs == float("-inf") else round(lufs, 2),
        unit="LUFS",
        details={
            "integrated_lufs": None if lufs == float("-inf") else round(lufs, 2),
            "true_peak_dbtp": None if tp == float("-inf") else round(tp, 2),
            "sample_peak_dbfs": None if sp == float("-inf") else round(sp, 2),
            "loudness_range_lu": round(lra, 2),
            "channel_weights": _channel_weights(audio.shape[0]).tolist(),
        },
    )
    if lufs == float("-inf"):
        result.flag("silent")
    elif lufs < -45.0:
        result.flag("very_quiet")
    elif lufs > -10.0:
        result.flag("too_loud")
    if tp > 0.0:
        result.flag("true_peak_clipping")
    elif tp > -1.0:
        result.flag("true_peak_over")
    return result
