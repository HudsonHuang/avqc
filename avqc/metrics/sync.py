"""Audio-visual synchronisation from the waveform and the pixels.

The v0.1 estimator is reference-free and model-free: it cross-correlates an
audio onset envelope (spectral flux) with a visual motion-energy signal
(mean absolute frame difference) and reports the lag that maximises their
correlation, in milliseconds.

Sign convention: ``offset_ms > 0`` means the **audio is late** relative to the
picture by that many milliseconds (the audio event that belongs with a visual
event arrives after it).

What this measures / what it cannot:
* It measures *coarse event alignment* (impacts, footsteps, cuts, gestures,
  lip motion on a talking head).  It works surprisingly well for foley and
  speech at 20-100 ms resolution.
* It is **not** a lip-sync metric.  A talking head at 25 fps has ~40 ms of
  temporal quantisation, and the motion energy of a face is weak compared with
  a cut.  For lip-sync use a face-crop SyncNet-style model (v0.2).
* It assumes the visual motion is caused by the audible events.  A whip pan,
  a cut, or a crowd can dominate motion energy without any sound; those cases
  are reported with low confidence rather than a bogus offset.
* The audio and video clocks are assumed to be the same clock (no drift).
  Long clips with drift need a sliding-window estimate (v0.2).

Confidence is the Pearson correlation at the best lag plus a z-score against
all lags in +-500 ms.  A confident estimate needs BOTH: corr >= 0.25 and
z >= 5, otherwise ``sync_low_confidence`` is raised and the offset should not
be used as a hard label.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..backend import stft_magnitude
from ..types import MetricResult

__all__ = [
    "audio_onset_envelope",
    "visual_motion_energy",
    "estimate_offset",
    "measure_sync",
]

_ENV_FPS = 100.0


def audio_onset_envelope(
    mono: np.ndarray,
    fs: int,
    n_fft: int = 1024,
    backend: str = "auto",
    device: str = "cpu",
) -> np.ndarray:
    """Spectral-flux onset envelope at a fixed 100 Hz frame rate."""
    hop = max(1, int(round(fs / _ENV_FPS)))
    mag = stft_magnitude(mono, n_fft, hop, backend=backend, device=device)
    # Compress before differencing so that a loud low-frequency source does not
    # dominate the flux (log-like compression, as in common onset detectors).
    mag = np.log1p(mag)
    flux = np.diff(mag, axis=0)
    flux = np.maximum(flux, 0.0).sum(axis=1)
    flux = np.concatenate(([0.0], flux))
    return flux.astype(np.float64)


def visual_motion_energy(frames: np.ndarray, fps: float, target_fps: float = _ENV_FPS) -> np.ndarray:
    """Mean absolute inter-frame difference resampled to ``target_fps``."""
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("frames must be (T, H, W) with T >= 2")
    diff = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    src_t = (np.arange(diff.size) + 0.5) / max(fps, 1e-6)
    duration = frames.shape[0] / max(fps, 1e-6)
    grid = np.arange(0.0, duration, 1.0 / target_fps)
    return np.interp(grid, src_t, diff, left=float(diff[0]), right=float(diff[-1]))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 8 or b.size < 8:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def estimate_offset(
    audio_env: np.ndarray,
    video_env: np.ndarray,
    env_fps: float = _ENV_FPS,
    max_lag_ms: float = 500.0,
) -> Dict[str, object]:
    """Search lags in ``+-max_lag_ms`` and return the best offset + confidence."""
    n = min(audio_env.size, video_env.size)
    a = np.asarray(audio_env[:n], dtype=np.float64)
    v = np.asarray(video_env[:n], dtype=np.float64)
    max_lag = int(round(max_lag_ms / 1000.0 * env_fps))
    if n < 4 * max_lag:
        max_lag = max(1, (n - 1) // 4)
    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.zeros(lags.size, dtype=np.float64)
    for i, lag in enumerate(lags):
        if lag >= 0:
            aa, vv = a[lag:], v[: a.size - lag]
        else:
            aa, vv = a[: a.size + lag], v[-lag:]
        corrs[i] = _pearson(aa, vv)
    best = int(np.argmax(corrs))
    peak = float(corrs[best])
    if peak <= 1e-9:
        # No usable correlation at all (flat / silent / static input).  Do not
        # invent an offset from the first lag index.
        return {
            "offset_ms": 0.0,
            "confidence": 0.0,
            "z_score": 0.0,
            "lag_ms": [],
            "corr": [],
        }
    # Parabolic interpolation around the discrete peak (sub-frame accuracy).
    frac = 0.0
    if 0 < best < corrs.size - 1:
        y0, y1, y2 = corrs[best - 1], corrs[best], corrs[best + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
    offset_ms = float((lags[best] + frac) * 1000.0 / env_fps)
    mean, std = float(np.mean(corrs)), float(np.std(corrs))
    z = float((peak - mean) / std) if std > 1e-9 else 0.0
    return {
        "offset_ms": round(offset_ms, 1),
        "confidence": round(peak, 3),
        "z_score": round(z, 2),
        "lag_ms": [round(float(l * 1000.0 / env_fps), 1) for l in lags[:: max(1, lags.size // 41)]],
        "corr": [round(float(c), 3) for c in corrs[:: max(1, lags.size // 41)]],
    }


def measure_sync(
    audio_mono: np.ndarray,
    fs: int,
    frames: np.ndarray,
    video_fps: float,
    max_lag_ms: float = 500.0,
    offset_warn_ms: float = 100.0,
    offset_bad_ms: float = 250.0,
    backend: str = "auto",
    device: str = "cpu",
) -> MetricResult:
    audio_env = audio_onset_envelope(audio_mono, fs, backend=backend, device=device)
    video_env = visual_motion_energy(frames, video_fps)
    est = estimate_offset(audio_env, video_env, max_lag_ms=max_lag_ms)

    audio_activity = float(np.std(audio_env))
    video_activity = float(np.std(video_env))
    result = MetricResult(
        name="sync",
        value=est["offset_ms"],
        unit="ms",
        details={
            **est,
            "sign_convention": "positive = audio late relative to picture",
            "audio_activity": round(audio_activity, 4),
            "video_activity": round(video_activity, 4),
            "audio_env_fps": _ENV_FPS,
            "video_fps": round(float(video_fps), 3),
        },
    )
    reliable = (
        est["confidence"] >= 0.25
        and est["z_score"] >= 5.0
        and audio_activity >= 1e-3
        and video_activity >= 1e-3
    )
    result.details["reliable"] = reliable
    if not reliable:
        # A lag estimate with no correlation support must not be reported as a
        # measured offset; it is an artifact of the scene, not a defect label.
        result.flag("sync_low_confidence")
        return result
    offset = float(est["offset_ms"])
    if abs(offset) >= offset_bad_ms:
        result.flag("sync_offset_severe")
    elif abs(offset) >= offset_warn_ms:
        result.flag("sync_offset_large")
    return result
