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
from .stereo import align_pair, measure_stereo_decorrelation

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

#: Phase-preservation gate (methodology v0.6).  The thresholds are not tuned
#: to a perceptual scale; they only separate "waveform tracks the reference"
#: from "waveform is unrelated but content survives".  Measured on MUSDB:
#: sample correlation 0.78-1.00 for codecs that keep phase, 0.04 for the
#: 480 bps tokenizer; envelope/spectrum correlation 0.77-1.00 vs 0.04.
PHASE_SAMPLE_CORR_MAX = 0.20
PHASE_CONTENT_CORR_MIN = 0.30


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / denom) if denom > 0 else 0.0


def measure_phase_fidelity(ref: np.ndarray, rec: np.ndarray, sr: int,
                           max_lag_ms: float = 150.0) -> MetricResult:
    """Waveform / envelope / magnitude-spectrum correlation and the phase verdict.

    Waveform SNR, inter-channel coherence and IPD all assume the decoder keeps
    sample-level phase.  A coarse tokenizer can keep the *content* (envelope,
    magnitude spectrum) while the waveform is unrelated to the reference; those
    metrics then produce plausible-looking numbers that mean nothing.  This
    metric measures the three correlations that tell the two cases apart, and
    returns a machine-readable verdict so callers cannot silently report
    waveform metrics on a phase-unreliable product.

    Inputs are ``[channels, samples]``.  ``rec`` is aligned to ``ref`` by the
    cross-correlation lag of the mono sums before any correlation is taken, so
    codec latency is not read as phase damage.

    Correlations, per channel then averaged:

    * **sample** — zero-lag Pearson on the waveform (phase fidelity);
    * **envelope** — Pearson of frame RMS (1024/256 framing), frames where the
      reference is more than ``SILENCE_GATE_DB`` below its peak;
    * **spectrum** — Pearson of the flattened 64-band log-mel frame stack,
      same non-silent frames.

    Verdict (``details["status"]``):

    * ``preserved`` — sample correlation > ``PHASE_SAMPLE_CORR_MAX``;
    * ``phase_unreliable`` — sample near zero **and** content clearly positive
      (``max(envelope, spectrum) >= PHASE_CONTENT_CORR_MIN``): waveform
      metrics are N/A, mel/bandwidth stay reportable;
    * ``content_lost`` — neither waveform nor content survives: the decode is
      broken, not merely phase-blind.

    The gate is empirical and deliberately coarse: on measured products the
    separation is huge (sample 0.04 vs 0.78-1.00), so no fine tuning is needed
    and none is claimed.
    """
    ref = np.asarray(ref, dtype=np.float64)
    rec = np.asarray(rec, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[None, :]
    if rec.ndim == 1:
        rec = rec[None, :]
    if ref.shape[0] != rec.shape[0]:
        raise ValueError(f"channel mismatch: ref {ref.shape[0]} vs rec {rec.shape[0]}")
    ref_al, rec_al, lag = align_pair(ref, rec, sr, max_lag_ms=max_lag_ms)

    per_ch = []
    for c in range(ref_al.shape[0]):
        r, e = ref_al[c], rec_al[c]
        sample = _pearson(r, e)
        rms_r, rms_e = _frame_rms(r), _frame_rms(e)
        n = min(rms_r.shape[0], rms_e.shape[0])
        rms_r, rms_e = rms_r[:n], rms_e[:n]
        peak = float(rms_r.max()) if rms_r.size else 0.0
        if peak > 0:
            mask = rms_r >= peak * 10.0 ** (SILENCE_GATE_DB / 20.0)
        else:
            mask = np.ones(n, dtype=bool)
        if mask.sum() < max(1, int(0.1 * n)):
            mask = np.ones(n, dtype=bool)
        envelope = _pearson(rms_r[mask], rms_e[mask])
        m_r, m_e = log_mel(r, sr), log_mel(e, sr)
        n2 = min(m_r.shape[0], m_e.shape[0])
        m_r, m_e = m_r[:n2], m_e[:n2]
        mask2 = mask[:n2]
        spectrum = _pearson(m_r[mask2].ravel(), m_e[mask2].ravel())
        per_ch.append({"sample": sample, "envelope": envelope, "spectrum": spectrum})

    mean_of = lambda key: float(np.mean([p[key] for p in per_ch]))  # noqa: E731
    sample_c = mean_of("sample")
    envelope_c = mean_of("envelope")
    spectrum_c = mean_of("spectrum")
    content_c = max(envelope_c, spectrum_c)
    if sample_c > PHASE_SAMPLE_CORR_MAX:
        status = "preserved"
    elif content_c >= PHASE_CONTENT_CORR_MIN:
        status = "phase_unreliable"
    else:
        status = "content_lost"

    res = MetricResult("phase_fidelity", value=sample_c, unit="r")
    res.details = {
        "status": status,
        "sample_corr": round(sample_c, 4),
        "envelope_corr": round(envelope_c, 4),
        "spectrum_corr": round(spectrum_c, 4),
        "per_channel": [{k: round(v, 4) for k, v in p.items()} for p in per_ch],
        "lag_samples": lag["lag_samples"],
        "thresholds": {"sample_max": PHASE_SAMPLE_CORR_MAX,
                       "content_min": PHASE_CONTENT_CORR_MIN},
        "framing": {"n_fft": 1024, "hop": 256, "n_mels": 64,
                    "silence_gate_db": SILENCE_GATE_DB},
        "interpretation": ("waveform metrics (SNR / side SNR / coherence / IPD) "
                           "are N/A when status is phase_unreliable or content_lost"),
    }
    if status != "preserved":
        res.flag(status)
    return res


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
        "phase_fidelity": measure_phase_fidelity(ref, rec, sr),
        "mel_distance": measure_mel_distance(ref, rec, sr),
        "bandwidth_pair": measure_bandwidth_pair(ref, rec, sr),
        "stereo_decorrelation": measure_stereo_decorrelation(ref, rec, sr),
    }
    return results
