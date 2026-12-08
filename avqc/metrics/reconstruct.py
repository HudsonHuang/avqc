"""Reconstruction metrics: structure, waveform SNR, log-mel distance.

Purpose: **bug screening** for codec/VAE round-trip evaluation, not a quality
verdict.  These are cheap checks that catch the common mistakes (wrong sample
rate, truncated output, channel flip, silent decode) before any expensive
perceptual metric is trusted.

Every function returns a :class:`~avqc.types.MetricResult` so it follows the
same output contract as the rest of the package (``value`` + ``flags`` +
``details`` explaining the number).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..io import decode_audio, probe
from ..types import MetricResult
from .bandwidth import measure_bandwidth_pair
from .stereo import measure_stereo_decorrelation

MEL_FLOOR_DB = -100.0


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: float = 30.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2.0
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
        if mid == lo:
            mid = min(lo + 1, fb.shape[1] - 1)
        if hi == mid:
            hi = min(mid + 1, fb.shape[1] - 1)
        for k in range(lo, mid):
            fb[i, k] = (k - lo) / max(mid - lo, 1)
        for k in range(mid, hi):
            fb[i, k] = (hi - k) / max(hi - mid, 1)
    return fb


def log_mel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 64) -> np.ndarray:
    """Log-mel spectrogram of one channel, in dB."""
    x = np.asarray(x, dtype=np.float64)
    win = np.hanning(n_fft).astype(np.float64)
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    fb = _mel_filterbank(sr, n_fft, n_mels).astype(np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        mel = spec @ fb.T
    mel = np.nan_to_num(mel, nan=0.0, posinf=0.0, neginf=0.0)
    return 10.0 * np.log10(np.maximum(mel, 1e-12))


def _align(ref: np.ndarray, rec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(ref.shape[-1], rec.shape[-1])
    return ref[..., :n], rec[..., :n]


def measure_structure(ref_path: str, rec_path: str) -> MetricResult:
    """Duration / sample-rate / channel consistency between reference and decode."""
    ri, ci = probe(ref_path), probe(rec_path)
    mismatches = []
    if abs(ri.duration_s - ci.duration_s) > 0.05:
        mismatches.append("duration")
    if ri.sample_rate != ci.sample_rate:
        mismatches.append("sample_rate")
    if ri.channels != ci.channels:
        mismatches.append("channels")
    res = MetricResult("structure", value=float(len(mismatches)), unit="mismatches")
    res.details = {
        "ref": {"duration_s": round(ri.duration_s, 4), "sample_rate": ri.sample_rate, "channels": ri.channels},
        "rec": {"duration_s": round(ci.duration_s, 4), "sample_rate": ci.sample_rate, "channels": ci.channels},
        "mismatches": mismatches,
    }
    for m in mismatches:
        res.flags.append(f"{m}_mismatch")
    return res


def measure_snr(ref: np.ndarray, rec: np.ndarray, sr: int) -> MetricResult:
    """Waveform SNR (dB) per channel; headline value is the channel mean."""
    ref, rec = _align(ref, rec)
    per_ch = []
    for c in range(ref.shape[0]):
        r = ref[c].astype(np.float64)
        e = rec[c].astype(np.float64)
        sig = float(np.sum(r * r))
        noise = float(np.sum((r - e) ** 2))
        per_ch.append(10.0 * np.log10((sig + 1e-12) / (noise + 1e-12)))
    res = MetricResult("snr", value=float(np.mean(per_ch)), unit="dB")
    res.details = {"per_channel_db": [round(v, 3) for v in per_ch], "sample_rate": sr}
    if res.value < 0:
        res.flag("rec_below_signal")
    return res


def measure_correlation(ref: np.ndarray, rec: np.ndarray) -> MetricResult:
    """Zero-lag Pearson correlation per channel."""
    ref, rec = _align(ref, rec)
    per_ch = []
    for c in range(ref.shape[0]):
        r = ref[c].astype(np.float64)
        e = rec[c].astype(np.float64)
        r = r - r.mean()
        e = e - e.mean()
        denom = np.sqrt(np.sum(r * r) * np.sum(e * e))
        per_ch.append(float(np.sum(r * e) / denom) if denom > 0 else 0.0)
    res = MetricResult("correlation", value=float(np.mean(per_ch)), unit="r")
    res.details = {"per_channel": [round(v, 4) for v in per_ch]}
    if res.value < 0.5:
        res.flag("low_correlation")
    return res


def _frame_rms(x: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """Frame RMS with the same framing as :func:`log_mel`."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    return np.sqrt(np.mean(frames**2, axis=1))


SILENCE_GATE_DB = -60.0


def measure_mel_distance(ref: np.ndarray, rec: np.ndarray, sr: int) -> MetricResult:
    """Mean absolute log-mel difference (dB) over non-silent reference frames.

    Frames whose reference energy is more than ``SILENCE_GATE_DB`` below the
    loudest reference frame are excluded.  Without that gate, a digital-silence
    section makes the metric explode: ``log_mel`` floors the reference at
    -120 dB while any decoder noise floor lands at -100 dB, so 6 s of silence
    can dominate a 10 s clip (found on a real MUSDB reconstruction).
    """
    ref, rec = _align(ref, rec)
    per_ch = []
    masked_frac = []
    for c in range(ref.shape[0]):
        m_ref = log_mel(ref[c], sr)
        m_rec = log_mel(rec[c], sr)
        n = min(m_ref.shape[0], m_rec.shape[0])
        rms = _frame_rms(ref[c])
        n = min(n, rms.shape[0])
        peak = float(rms.max()) if rms.size else 0.0
        if peak > 0:
            gate = peak * 10.0 ** (SILENCE_GATE_DB / 20.0)
            mask = rms[:n] >= gate
        else:
            mask = np.ones(n, dtype=bool)
        if mask.sum() < max(1, int(0.1 * n)):
            mask = np.ones(n, dtype=bool)  # too little non-silent audio: keep all
        per_ch.append(float(np.mean(np.abs(m_ref[:n][mask] - m_rec[:n][mask]))))
        masked_frac.append(float(1.0 - mask.mean()))
    res = MetricResult("mel_distance", value=float(np.mean(per_ch)), unit="dB")
    res.details = {
        "per_channel_db": [round(v, 3) for v in per_ch],
        "n_mels": 64,
        "floor_db": MEL_FLOOR_DB,
        "silence_gate_db": SILENCE_GATE_DB,
        "silent_frames_fraction": round(float(np.mean(masked_frac)), 4),
    }
    if float(np.mean(masked_frac)) > 0.2:
        res.flag("ref_mostly_silent")
    return res


def compare_pair(ref_path: str, rec_path: str) -> Dict[str, MetricResult]:
    """Run all reconstruction checks for one (reference, decode) pair."""
    structure = measure_structure(ref_path, rec_path)
    ref, sr = decode_audio(ref_path, channels=probe(ref_path).channels or 2)
    rec, _ = decode_audio(rec_path, channels=ref.shape[0])
    results = {
        "structure": structure,
        "snr": measure_snr(ref, rec, sr),
        "correlation": measure_correlation(ref, rec),
        "mel_distance": measure_mel_distance(ref, rec, sr),
        "bandwidth_pair": measure_bandwidth_pair(ref, rec, sr),
        "stereo_decorrelation": measure_stereo_decorrelation(ref, rec, sr),
    }
    return results
