"""Latent-geometry statistics for audio VAE / tokenizer evaluation.

Why this module exists
----------------------
A diffusion or flow-matching model has to pick one assumption about the latent
space it generates in:

* **spherical / equimodular** — every latent vector has (nearly) the same L2
  norm, so a flow constrained to the hypersphere is appropriate;
* **anisotropic Gaussian** — the latent covariance has strongly unequal
  eigenvalues, so a full-covariance Gaussian (or an explicit whitening step)
  is appropriate.

Both choices are decided from the *statistics of the encoder output*, not from
taste.  This module fixes the definitions in one place so that every report
quotes the same formula instead of a one-off notebook calculation.

Conventions (must not drift between reports)
--------------------------------------------
``z`` is ``[C, T]``: ``C`` latent channels, ``T`` frames, one frame per
``hop_length`` audio samples.  A single clip encoded as ``[1, C, T]`` is
accepted and squeezed.

* frame vector: ``z[:, t]`` (one column)
* per-frame L2 norm: ``||z[:, t]||_2``
* covariance: ``Sigma = Zc @ Zc.T / T`` with ``Zc = z - mean(z, axis=1)``
  (per-channel mean removed *over time*, frame axis is the sample axis)
* eigenvalues ``lam_1 >= ... >= lam_C`` of ``Sigma``

Derived quantities:

* **PR (participation ratio)** ``= (sum lam)^2 / sum lam^2``.  ``PR = C`` for an
  isotropic covariance, ``PR = 1`` for rank 1.  It is the number of dimensions
  that actually carry variance.
* **effective rank** ``= exp(-sum p log p)`` with ``p = lam / sum lam``.  Same
  idea, entropy-based, less sensitive to one dominant direction.
* **condition number** ``kappa = lam_max / lam_min``.  Large ``kappa`` means the
  distribution is a thin ellipsoid; ``kappa ~ 1`` means it is round.
* **norm CV** ``= std(||z||) / mean(||z||)``.  This alone is *not* a
  sphericity test: any Gaussian concentrates its radius in high dimensions.
  The test is the ratio to what the fitted covariance predicts,
  ``norm_cv_ratio = observed / expected`` with
  ``expected = sqrt(sum lam^2) / (sqrt(2) * sum lam)`` (delta-method result
  for ``x ~ N(0, Sigma)``).  ``ratio < 1`` means the radii are *more*
  constant than a Gaussian with the same covariance (sphere-like);
  ``ratio ~ 1`` means plain anisotropic Gaussian.
* **temporal PSD** — mean power spectral density of the centred channels along
  the frame axis, reported as the share of power in 8 log-spaced temporal
  bands.  Low-frequency dominance means slow envelopes; flat means frame-wise
  noise.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

#: Bump when a definition above changes; reports must quote it.
LATENT_STATS_SCHEMA = 2

#: Band edges along the frame axis, in cycles per frame (0 = DC, 0.5 = Nyquist).
TEMPORAL_PSD_BAND_EDGES_CPF: Sequence[float] = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5)


def _as_latent_matrix(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"latent must be [C, T] or [1, C, T], got shape {arr.shape}")
    if arr.shape[1] < 2:
        raise ValueError("latent needs at least 2 frames to estimate a covariance")
    if not np.all(np.isfinite(arr)):
        raise ValueError("latent contains non-finite values")
    return arr


def _norm_stats(norms: np.ndarray, ddof: int = 0) -> Dict[str, float]:
    mean = float(norms.mean())
    std = float(norms.std(ddof=ddof))
    return {
        "mean": mean,
        "std": std,
        "cv": float(std / mean) if mean > 0 else float("nan"),
        "min": float(norms.min()),
        "max": float(norms.max()),
        "median": float(np.median(norms)),
        "p05": float(np.percentile(norms, 5)),
        "p95": float(np.percentile(norms, 95)),
    }


def latent_geometry(z: np.ndarray, frame_rate_hz: float | None = None, ddof: int = 0) -> Dict:
    """Full geometry report for one encoded clip of shape ``[C, T]``.

    ``frame_rate_hz`` only annotates the temporal bands; every statistic is
    computed in cycles-per-frame so the number itself does not depend on it.
    ``ddof`` selects the covariance denominator ``T - ddof`` and the norm-std
    correction; the ratio statistics (PR, kappa, shares) are scale-invariant,
    so ``ddof`` only shifts the norm std and the absolute eigenvalues.
    """
    arr = _as_latent_matrix(z)
    channels, frames = arr.shape

    if frames - ddof < 1:
        raise ValueError(f"ddof={ddof} leaves no degrees of freedom for {frames} frames")
    norms = np.linalg.norm(arr, axis=0)
    norm_stats = _norm_stats(norms, ddof=ddof)

    centred = arr - arr.mean(axis=1, keepdims=True)
    cov = centred @ centred.T / (frames - ddof)
    lam = np.linalg.eigvalsh(cov)[::-1]  # descending
    lam = np.maximum(lam, 0.0)
    lam_sum = float(lam.sum())

    if lam_sum <= 0:
        pr = float("nan")
        eff_rank = float("nan")
        kappa = float("nan")
        shares: List[float] = [float("nan")] * channels
    else:
        pr = float(lam_sum**2 / float(np.sum(lam**2)))
        p = lam / lam_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = float(-np.sum(np.where(p > 0, p * np.log(p), 0.0)))
        eff_rank = float(np.exp(entropy))
        floor = max(lam_sum * 1e-12, 1e-30)
        kappa = float(lam[0] / max(lam[-1], floor))
        shares = [float(v) for v in (lam / lam_sum)]

    top_shares = {
        "top1": float(shares[0]) if channels >= 1 else float("nan"),
        "top4": float(sum(shares[:4])),
        "top8": float(sum(shares[:8])),
        "top16": float(sum(shares[:16])),
    }

    # Sphericity residual: a Gaussian with covariance Sigma still concentrates
    # its radius, so raw norm CV says nothing on its own.  Compare the observed
    # CV to the value implied by the fitted eigenvalues.
    if lam_sum > 0:
        expected_cv = float(np.sqrt(float(np.sum(lam**2))) / (np.sqrt(2.0) * lam_sum))
        observed_cv = norm_stats["cv"]
        norm_cv_ratio = float(observed_cv / expected_cv) if expected_cv > 0 else float("nan")
    else:
        expected_cv = float("nan")
        norm_cv_ratio = float("nan")

    psd = np.mean(np.abs(np.fft.rfft(centred, axis=1)) ** 2, axis=0)
    band_edges = np.asarray(TEMPORAL_PSD_BAND_EDGES_CPF, dtype=np.float64)
    freqs = np.fft.rfftfreq(frames)  # cycles per frame, 0..0.5
    total = float(psd.sum())
    if total <= 0:
        band_shares = [float("nan")] * (len(band_edges) - 1)
    else:
        band_shares = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            if hi >= 0.5:
                mask = (freqs >= lo) & (freqs <= hi)
            else:
                mask = (freqs >= lo) & (freqs < hi)
            band_shares.append(float(psd[mask].sum() / total))

    return {
        "frames": int(frames),
        "channels": int(channels),
        "frame_rate_hz": float(frame_rate_hz) if frame_rate_hz else None,
        "l2_norm": norm_stats,
        "participation_ratio": pr,
        "participation_ratio_frac_of_channels": float(pr / channels) if channels else float("nan"),
        "effective_rank": eff_rank,
        "condition_number": kappa,
        "eigenvalue_share_top": top_shares,
        "sphericity": {
            "norm_cv_observed": norm_stats["cv"],
            "norm_cv_expected_gaussian": expected_cv,
            "ratio": norm_cv_ratio,
            "reading": "ratio < 1: radii more constant than Gaussian (sphere-like); ratio ~ 1: anisotropic Gaussian",
        },
        "eigenvalue_spectrum": shares,
        "per_channel_mean": [float(v) for v in arr.mean(axis=1)],
        "per_channel_std": [float(v) for v in arr.std(axis=1)],
        "temporal_psd": {
            "band_edges_cycles_per_frame": [float(v) for v in band_edges],
            "band_shares": band_shares,
            "nyquist_hz": float(frame_rate_hz / 2.0) if frame_rate_hz else None,
        },
    }


def pooled_geometry(
    latents: Iterable[np.ndarray], frame_rate_hz: float | None = None, ddof: int = 0
) -> Dict:
    """Geometry of all frames pooled across clips (concatenate along frames).

    Use this for the distribution-level answer; use :func:`latent_geometry`
    per clip to see whether the answer is stable across clips.
    """
    mats = [_as_latent_matrix(z) for z in latents]
    if not mats:
        raise ValueError("pooled_geometry needs at least one latent")
    channels = {m.shape[0] for m in mats}
    if len(channels) != 1:
        raise ValueError(f"all latents must share the channel count, got {sorted(channels)}")
    return latent_geometry(
        np.concatenate(mats, axis=1), frame_rate_hz=frame_rate_hz, ddof=ddof
    )


def zscore_channels(z: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Apply a checkpoint's per-channel ``latents_mean`` / ``latents_std``.

    This is the normalization a diffusion model usually applies before it sees
    the latent, so it is the distribution that actually matters for the
    spherical-vs-Gaussian question.  The mean/std must come from the checkpoint
    config, not from the data being measured (otherwise the test is circular).
    """
    arr = np.asarray(z, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64).reshape(-1, 1)
    sd = np.asarray(std, dtype=np.float64).reshape(-1, 1)
    if mu.shape[0] != arr.shape[0] or sd.shape[0] != arr.shape[0]:
        raise ValueError(
            f"latents_mean/std need {arr.shape[0]} channels, got {mu.shape[0]} and {sd.shape[0]}"
        )
    if np.any(sd <= 0) or not np.all(np.isfinite(sd)):
        raise ValueError("latents_std must be finite and positive")
    return (arr - mu) / sd
