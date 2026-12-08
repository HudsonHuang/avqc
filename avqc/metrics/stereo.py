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

__all__ = [
    "stereo_stats",
    "measure_stereo",
    "ild_per_band",
    "ipd_per_band",
    "interchannel_coherence_per_band",
    "mid_side_snr",
    "itd_lag",
    "align_pair",
    "band_label",
    "duplex_group",
    "integrated_band_coherence",
    "stereo_decorrelation",
    "measure_stereo_decorrelation",
]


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


# ---------------------------------------------------------------------------
# Band-resolved inter-channel analysis (ILD / IPD / coherence / mid-side / ITD)
# ---------------------------------------------------------------------------
#
# Definitions are frozen here so every report quotes the same numbers:
#
# * STFT: NFFT=2048, Hann, hop=512, per channel -> X[c, frame, bin].
# * Frame gate: only reference frames whose full-band energy is within 50 dB of
#   the loudest reference frame are used.  The gate comes from the *reference*
#   alone, so reference and reconstruction are scored on the same frames even
#   when the reconstruction is silent somewhere.
# * Band set: eight octave-ish bands from 62.5 Hz to 14 kHz.
# * ILD per frame/band: 10*log10(PL/PR) in dB, PL/PR being the band powers of
#   left and right.
# * IPD per frame/band: angle of the band-summed cross-spectrum L*conj(R).
#   This is a *single complex number per frame per band*, so it is only
#   meaningful where the two channels are coherent.  Coherence is
#   |C| / sqrt(PL*PR); IPD statistics are coherence-weighted, and when the
#   mean coherence over the gated frames is below ``min_coherence`` (0.5) the
#   angle fields are returned as NaN with status "low_coherence".  A low
#   coherence means the two channels are nearly independent in that band and
#   the angle is noise: reporting a plausible-looking mean here would be a
#   fabricated measurement (H3's 4-8 kHz band sits at coherence 0.42).
# * ITD: relative delay between the left and right channel, from the peak of
#   the cross-correlation, in microseconds.  A change in ITD between reference
#   and reconstruction is a stereo-image shift.
# * mid/side SNR: mid=(L+R), side=(L-R), SNR of each against its own
#   reference.  The side channel carries the stereo content, so a mid/side
#   gap is the signature of a codec that models the mono sum well and the
#   difference poorly.

STFT_NFFT = 2048
STFT_HOP = 512
FRAME_GATE_DB = -50.0
BANDS = (
    (62.5, 125.0),
    (125.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 8000.0),
    (8000.0, 14000.0),
)
MIN_FRAMES = 8
MIN_COHERENCE = 0.5


def band_label(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}"


def duplex_group(lo: float, hi: float) -> str:
    """Classify a band by which cue dominates (duplex theory).

    Below ~1.5 kHz interaural time differences dominate localisation; above it
    interaural level differences dominate.  The 1-2 kHz band straddles the
    crossover, so it is reported separately instead of being forced into one
    group -- mixing the two cues into one "phase error" number is exactly the
    mistake this split exists to prevent.
    """
    center = (lo + hi) / 2.0
    if center < 1000.0:
        return "itd"
    if center > 2000.0:
        return "ild"
    return "transition"


def _stft_stereo(audio: np.ndarray) -> np.ndarray:
    """[2, N] time-domain -> [2, T, F] complex STFT."""
    x = np.asarray(audio, dtype=np.float64)
    if x.shape[0] < 2:
        raise ValueError("band stereo metrics need at least 2 channels")
    window = np.hanning(STFT_NFFT)
    frames = 1 + (x.shape[1] - STFT_NFFT) // STFT_HOP
    if frames < 1:
        raise ValueError("audio shorter than one STFT frame")
    idx = np.arange(STFT_NFFT)[None, :] + STFT_HOP * np.arange(frames)[:, None]
    return np.fft.rfft(x[:2, idx] * window, axis=-1)


def _frame_gate(X_ref: np.ndarray) -> np.ndarray:
    energy = np.sum(np.abs(X_ref) ** 2, axis=(0, 2))
    if energy.size == 0 or energy.max() <= 0:
        return np.zeros(energy.shape, dtype=bool)
    return energy > energy.max() * 10.0 ** (FRAME_GATE_DB / 10.0)


def _band_frames(X: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> tuple:
    m = (freqs >= lo) & (freqs < hi)
    if m.sum() < 2:
        return None
    L = X[0][:, m]
    R = X[1][:, m]
    pl = np.sum(np.abs(L) ** 2, axis=1)
    pr = np.sum(np.abs(R) ** 2, axis=1)
    cross = np.sum(L * np.conj(R), axis=1)
    coh = np.abs(cross) / np.sqrt(pl * pr + 1e-30)
    ild = 10.0 * np.log10((pl + 1e-30) / (pr + 1e-30))
    ipd = np.angle(cross)
    return ild, ipd, coh


def _weighted_circ_mean(angle: np.ndarray, weight: np.ndarray) -> float:
    z = np.sum(weight * np.exp(1j * angle))
    return float(np.angle(z))


def _weighted_circ_std_deg(angle: np.ndarray, weight: np.ndarray) -> float:
    r = np.abs(np.sum(weight * np.exp(1j * angle))) / max(float(np.sum(weight)), 1e-30)
    r = float(min(max(r, 1e-12), 1.0))
    return float(np.degrees(np.sqrt(-2.0 * np.log(r))))


def _wrap_deg(angle_rad: np.ndarray) -> np.ndarray:
    return np.degrees(np.angle(np.exp(1j * angle_rad)))


def _ipd_tv(ipd_ref: np.ndarray, ipd_rec: np.ndarray, weight: np.ndarray) -> float:
    bins = np.linspace(-180.0, 180.0, 37)
    h_ref, _ = np.histogram(np.degrees(ipd_ref), bins=bins, weights=weight)
    h_rec, _ = np.histogram(np.degrees(ipd_rec), bins=bins, weights=weight)
    if h_ref.sum() <= 0 or h_rec.sum() <= 0:
        return float("nan")
    return float(0.5 * np.abs(h_ref / h_ref.sum() - h_rec / h_rec.sum()).sum())


def _prepare_pair(ref: np.ndarray, rec: np.ndarray) -> tuple:
    ref = np.asarray(ref, dtype=np.float64)
    rec = np.asarray(rec, dtype=np.float64)
    if ref.ndim != 2 or rec.ndim != 2:
        raise ValueError("ref/rec must be [channels, samples]")
    if ref.shape[0] < 2 or rec.shape[0] < 2:
        raise ValueError("ref/rec need 2 channels; band stereo metrics are undefined for mono")
    n = min(ref.shape[1], rec.shape[1])
    return ref[:, :n], rec[:, :n]


def ild_per_band(ref: np.ndarray, rec: np.ndarray, sr: int, bands=BANDS) -> dict:
    """Per-band inter-channel level difference (dB), reference vs reconstruction.

    ``bias`` is mean(ILD_rec) - mean(ILD_ref) in dB (positive = reconstruction
    makes the left side louder); ``mae`` is the mean absolute frame error;
    ``std_ratio`` is the frame-to-frame standard deviation ratio (dynamics of
    the level difference: 1.0 keeps it, < 1 flattens it).
    """
    ref, rec = _prepare_pair(ref, rec)
    X_ref, X_rec = _stft_stereo(ref), _stft_stereo(rec)
    frames = min(X_ref.shape[1], X_rec.shape[1])
    X_ref, X_rec = X_ref[:, :frames], X_rec[:, :frames]
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / sr)
    gate = _frame_gate(X_ref)
    out = {}
    for lo, hi in bands:
        rf = _band_frames(X_ref, freqs, lo, hi)
        cf = _band_frames(X_rec, freqs, lo, hi)
        if rf is None or cf is None:
            continue
        ild_r, _, _ = rf
        ild_c, _, _ = cf
        g = gate & np.isfinite(ild_r) & np.isfinite(ild_c)
        if int(g.sum()) < MIN_FRAMES:
            out[band_label(lo, hi)] = {
                "bias_db": float("nan"), "mae_db": float("nan"),
                "std_ref_db": float("nan"), "std_rec_db": float("nan"),
                "std_ratio": float("nan"), "frames": int(g.sum()),
                "status": "insufficient_frames", "duplex": duplex_group(lo, hi),
            }
            continue
        bias = float(np.mean(ild_c[g]) - np.mean(ild_r[g]))
        mae = float(np.mean(np.abs(ild_c[g] - ild_r[g])))
        std_r = float(np.std(ild_r[g]))
        std_c = float(np.std(ild_c[g]))
        std_ratio = float(std_c / std_r) if std_r > 0.01 else float("nan")
        out[band_label(lo, hi)] = {
            "bias_db": bias, "mae_db": mae, "std_ref_db": std_r,
            "std_rec_db": std_c, "std_ratio": std_ratio, "frames": int(g.sum()),
            "status": "ok", "duplex": duplex_group(lo, hi),
        }
    return out


def ipd_per_band(ref: np.ndarray, rec: np.ndarray, sr: int, bands=BANDS,
                 min_coherence: float = MIN_COHERENCE) -> dict:
    """Per-band inter-channel phase difference (degrees), coherence weighted.

    The per-frame IPD is ``angle(sum L*conj(R))`` over the band; its statistics
    are only meaningful when the channels are coherent.  When the mean
    reference coherence over the gated frames is below ``min_coherence`` the
    angle fields are NaN and ``status`` is ``"low_coherence"``; the raw
    unwrapped diagnostics are still returned under ``raw_bias_deg`` /
    ``raw_mae_deg`` so a report can say "unavailable, coherence 0.42" instead
    of printing a fake angle.  ``tv`` is the total-variation distance between
    the coherence-weighted IPD histograms of reference and reconstruction.
    """
    ref, rec = _prepare_pair(ref, rec)
    X_ref, X_rec = _stft_stereo(ref), _stft_stereo(rec)
    frames = min(X_ref.shape[1], X_rec.shape[1])
    X_ref, X_rec = X_ref[:, :frames], X_rec[:, :frames]
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / sr)
    gate = _frame_gate(X_ref)
    out = {}
    for lo, hi in bands:
        rf = _band_frames(X_ref, freqs, lo, hi)
        cf = _band_frames(X_rec, freqs, lo, hi)
        if rf is None or cf is None:
            continue
        _, ipd_r, coh_r = rf
        _, ipd_c, coh_c = cf
        g = gate & np.isfinite(ipd_r) & np.isfinite(ipd_c) & np.isfinite(coh_r)
        n = int(g.sum())
        base = {"frames": n, "duplex": duplex_group(lo, hi)}
        if n < MIN_FRAMES:
            out[band_label(lo, hi)] = {**base, "status": "insufficient_frames",
                                       "coherence_ref": float("nan"),
                                       "coherence_rec": float("nan"),
                                       "bias_deg": float("nan"), "mae_deg": float("nan"),
                                       "std_ref_deg": float("nan"), "std_rec_deg": float("nan"),
                                       "std_ratio": float("nan"), "tv": float("nan"),
                                       "raw_bias_deg": float("nan"), "raw_mae_deg": float("nan"),
                                       "raw_std_ref_deg": float("nan"), "raw_std_rec_deg": float("nan"),
                                       "raw_std_ratio": float("nan"), "raw_tv": float("nan")}
            continue
        w = np.maximum(coh_r[g], 1e-6)
        mean_coh_ref = float(np.mean(coh_r[g]))
        mean_coh_rec = float(np.mean(coh_c[g]))
        bias = _weighted_circ_mean(ipd_c[g], w) - _weighted_circ_mean(ipd_r[g], w)
        bias_wrapped = np.degrees(np.angle(np.exp(1j * bias)))
        dphi = np.abs(_wrap_deg(ipd_c[g] - ipd_r[g]))
        mae = float(np.sum(dphi * w) / w.sum())
        std_r = _weighted_circ_std_deg(ipd_r[g], w)
        std_c = _weighted_circ_std_deg(ipd_c[g], w)
        std_ratio = float(std_c / std_r) if std_r > 1.0 else float("nan")
        tv = _ipd_tv(ipd_r[g], ipd_c[g], w)
        reliable = bool(mean_coh_ref >= min_coherence and mean_coh_rec >= min_coherence)
        raw = {"raw_bias_deg": bias_wrapped, "raw_mae_deg": mae,
               "raw_std_ref_deg": std_r, "raw_std_rec_deg": std_c,
               "raw_std_ratio": std_ratio, "raw_tv": tv}
        if reliable:
            entry = {**base, **raw, "status": "ok", "coherence_ref": mean_coh_ref,
                     "coherence_rec": mean_coh_rec, "bias_deg": bias_wrapped,
                     "mae_deg": mae, "std_ref_deg": std_r, "std_rec_deg": std_c,
                     "std_ratio": std_ratio, "tv": tv}
        else:
            entry = {**base, **raw, "status": "low_coherence", "coherence_ref": mean_coh_ref,
                     "coherence_rec": mean_coh_rec, "bias_deg": float("nan"),
                     "mae_deg": float("nan"), "std_ref_deg": float("nan"),
                     "std_rec_deg": float("nan"), "std_ratio": float("nan"),
                     "tv": float("nan")}
        out[band_label(lo, hi)] = entry
    return out


def interchannel_coherence_per_band(audio: np.ndarray, sr: int, bands=BANDS) -> dict:
    """Mean magnitude-squared inter-channel coherence per band for one signal.

    Coherence is ``|L*conj(R)| / sqrt(PL*PR)`` per frame, averaged over frames
    within 50 dB of the loudest frame.  ``1.0`` means the channels are
    identical in that band; near ``0`` means two independent signals, where
    IPD carries no information.
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[0] < 2:
        raise ValueError("coherence needs a stereo signal")
    X = _stft_stereo(audio)
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / sr)
    gate = _frame_gate(X)
    out = {}
    for lo, hi in bands:
        bf = _band_frames(X, freqs, lo, hi)
        if bf is None:
            continue
        _, _, coh = bf
        g = gate & np.isfinite(coh)
        out[band_label(lo, hi)] = {
            "coherence": float(np.mean(coh[g])) if g.sum() else float("nan"),
            "frames": int(g.sum()),
        }
    return out


def mid_side_snr(ref: np.ndarray, rec: np.ndarray) -> dict:
    """SNR of the mid (L+R) and side (L-R) signals, plus their gap.

    The side signal is where stereo content lives.  A codec that preserves the
    mono sum but not the difference shows a large ``gap_db`` even when the
    waveform SNR of the individual channels looks acceptable.
    """
    ref, rec = _prepare_pair(ref, rec)
    mid_ref, mid_rec = ref[0] + ref[1], rec[0] + rec[1]
    side_ref, side_rec = ref[0] - ref[1], rec[0] - rec[1]

    def snr(a: np.ndarray, b: np.ndarray) -> float:
        signal = float(np.sum(a * a))
        noise = float(np.sum((a - b) ** 2))
        return float(10.0 * np.log10((signal + 1e-30) / (noise + 1e-30)))

    mid = snr(mid_ref, mid_rec)
    side = snr(side_ref, side_rec)
    return {
        "mid_snr_db": round(mid, 4),
        "side_snr_db": round(side, 4),
        "gap_db": round(mid - side, 4),
        "n_samples": int(ref.shape[1]),
    }


def side_energy_ratio(ref: np.ndarray, rec: np.ndarray, floor_db: float = -60.0) -> dict:
    """Side-signal energy change from reference to reconstruction, in dB.

    This is the reference-relative quantity that separates **narrowing** from
    **decorrelation**: a narrowed stereo image keeps the side waveform
    correlated with the reference but shrinks its energy
    (``side_energy_ratio_db`` negative, ``side_corr`` high), while a
    decorrelated image keeps the energy but loses the correlation.

    ``status`` distinguishes the two cases where a ratio is not meaningful:

    * ``no_side_content`` — the reference itself is (near) dual mono, i.e. its
      side energy is more than ``floor_db`` below its mid energy.  A ratio
      against almost no side signal would only report the noise floor.
    * ``side_removed`` — the reference has a side signal but the decode has
      none at all (mono duplicated to stereo).  The ratio is returned as
      ``None`` instead of ``-inf``.
    * ``ok`` — both signals carry side information.

    The gap between mid and side SNR is *not* used here on purpose: it depends
    on how much stereo content the material has (corr(gap, side content)
    ≈ −0.74 on the 40-pair calibration set), so it cannot be compared across
    tracks; the energy ratio has corr ≈ 0.04.
    """
    ref, rec = _prepare_pair(ref, rec)
    mid_ref, side_ref = ref[0] + ref[1], ref[0] - ref[1]
    mid_rec, side_rec = rec[0] + rec[1], rec[0] - rec[1]

    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x * x)) + 1e-30)

    side_content_db = 10.0 * np.log10((rms(side_ref) ** 2) / (rms(mid_ref) ** 2))
    out = {
        "mid_ref_rms": round(rms(mid_ref), 6),
        "side_ref_rms": round(rms(side_ref), 6),
        "side_content_db": round(side_content_db, 4),
        "side_energy_ratio_db": None,
        "side_corr": None,
        "status": "ok",
    }
    if side_content_db < floor_db:
        out["status"] = "no_side_content"
        return out
    if rms(side_rec) <= 1e-12:
        out["status"] = "side_removed"
        return out
    out["side_energy_ratio_db"] = round(10.0 * np.log10((rms(side_rec) ** 2) / (rms(side_ref) ** 2)), 4)
    if float(np.std(side_ref)) > 1e-12 and float(np.std(side_rec)) > 1e-12:
        out["side_corr"] = round(float(np.corrcoef(side_ref, side_rec)[0, 1]), 4)
    return out


def _channel_lag(a: np.ndarray, b: np.ndarray, max_lag_samples: int) -> dict:
    n = 1 << int(np.ceil(np.log2(a.shape[0] + b.shape[0])))
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.concatenate([np.arange(max_lag_samples + 1),
                           np.arange(-max_lag_samples, 0)])
    vals = np.concatenate([corr[: max_lag_samples + 1], corr[-max_lag_samples:]])
    if vals.size == 0:
        return {"lag_samples": 0, "confidence": 0.0}
    k = int(np.argmax(vals))
    peak = float(vals[k])
    energy = float(np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-30)
    return {"lag_samples": int(lags[k]), "confidence": float(peak / energy)}


def itd_lag(ref: np.ndarray, rec: np.ndarray, sr: int, max_lag_ms: float = 20.0) -> dict:
    """Left/right relative delay in microseconds, reference vs reconstruction.

    Sign: positive means the right channel lags the left.  ``delta_us`` is
    reconstruction minus reference; a non-zero delta is a stereo-image shift
    (the sound source moved).  Resolution is one sample (``1/sr``); the
    ``confidence`` is the normalised cross-correlation peak, and ``status`` is
    ``"weak"`` below 0.2 where the delay should not be trusted.
    """
    ref, rec = _prepare_pair(ref, rec)
    max_lag = int(round(max_lag_ms * 1e-3 * sr)) + 1
    lag_ref = _channel_lag(ref[0], ref[1], max_lag)
    lag_rec = _channel_lag(rec[0], rec[1], max_lag)
    to_us = 1e6 / float(sr)
    delta = lag_rec["lag_samples"] - lag_ref["lag_samples"]
    status = "ok" if min(lag_ref["confidence"], lag_rec["confidence"]) >= 0.2 else "weak"
    return {
        "lag_ref_us": round(lag_ref["lag_samples"] * to_us, 2),
        "lag_rec_us": round(lag_rec["lag_samples"] * to_us, 2),
        "delta_us": round(delta * to_us, 2),
        "lag_ref_samples": lag_ref["lag_samples"],
        "lag_rec_samples": lag_rec["lag_samples"],
        "confidence_ref": round(lag_ref["confidence"], 4),
        "confidence_rec": round(lag_rec["confidence"], 4),
        "status": status,
    }


def align_pair(ref: np.ndarray, rec: np.ndarray, sr: int, max_lag_ms: float = 150.0):
    """Align ``rec`` to ``ref`` by the lag of their mono sums.

    Returns ``(ref_aligned, rec_aligned, info)``.  Round-trip decoders can add
    a few samples of latency (analysis/synthesis filterbank delay); comparing
    IPD without removing it would read a pure delay as a frequency-dependent
    phase error.  ``info["lag_samples"]`` is positive when ``rec`` was late.
    """
    ref = np.asarray(ref, dtype=np.float64)
    rec = np.asarray(rec, dtype=np.float64)
    n = min(ref.shape[1], rec.shape[1])
    ref, rec = ref[:, :n], rec[:, :n]
    max_lag = int(round(max_lag_ms * 1e-3 * sr)) + 1
    lag = _channel_lag(ref.mean(axis=0), rec.mean(axis=0), max_lag)["lag_samples"]
    if lag > 0:
        rec_aligned = rec[:, lag:]
        ref_aligned = ref[:, : rec.shape[1] - lag]
    elif lag < 0:
        ref_aligned = ref[:, -lag:]
        rec_aligned = rec[:, : ref.shape[1] + lag]
    else:
        ref_aligned, rec_aligned = ref, rec
    n = min(ref_aligned.shape[1], rec_aligned.shape[1])
    return ref_aligned[:, :n], rec_aligned[:, :n], {"lag_samples": int(lag)}


# ---------------------------------------------------------------------------
# Stereo-collapse detection (reference-based only)
# ---------------------------------------------------------------------------
#
# A mono-per-channel codec (each side encoded independently) can keep the
# waveform close and the *level* difference right while destroying the
# inter-channel relationship above a few kHz: the two decoded channels end up
# carrying the same music with unrelated high-frequency detail.
#
# The detector must be **relative**, never absolute: a clip with little stereo
# image to begin with has low reference coherence, and an absolute threshold
# cannot tell "never had stereo" from "stereo was destroyed".  So the criterion
# is the ratio coherence_rec / coherence_ref inside bands where the reference
# actually has an image, plus a phase-instability side condition.
#
# Calibration (2026-12-08, 3 codecs x 10 MUSDB clips, reconstruction only):
# min band ratio < 0.82 above 2 kHz, with reference-coherence floors 0.30
# (2-8 kHz) and 0.50 (8-14 kHz, where 32 kHz material is near Nyquist), plus an
# IPD sigma ratio > 5.0 side condition.  This separates H3 (9/10 flagged) from
# SAO (0/10) and SA3 (1/10).  The threshold is a preliminary calibration on 30
# clips, not a universal constant.

DECORR_MIN_RATIO = 0.82
DECORR_REF_COHERENCE_FLOOR = {
    "2000-4000": 0.30,
    "4000-8000": 0.30,
    "8000-14000": 0.50,
}
DECORR_IPD_SIGMA_RATIO = 5.0
DECORR_IPD_MIN_COHERENCE = 0.5


def integrated_band_coherence(audio: np.ndarray, sr: int, bands=BANDS) -> dict:
    """Coherence from the time-integrated cross-spectrum, per band.

    ``coh(bin) = |sum_t L_t conj(R_t)| / sqrt(sum_t|L_t|^2 sum_t|R_t|^2)`` over
    frames inside the reference gate, averaged over the bins of the band.
    This is a different estimator from :func:`interchannel_coherence_per_band`
    (which averages per-frame coherence): integrating first keeps coherent
    content and suppresses frame-wise noise, and it is the estimator the
    stereo-collapse thresholds were calibrated on.  Use it for the relative
    comparison, and the per-frame one for the dynamics.
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[0] < 2:
        raise ValueError("coherence needs a stereo signal")
    X = _stft_stereo(audio)
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / sr)
    gate = _frame_gate(X)
    out = {}
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() < 2:
            continue
        left = X[0][gate][:, m]
        right = X[1][gate][:, m]
        pl = np.mean(np.abs(left) ** 2, axis=0)
        pr = np.mean(np.abs(right) ** 2, axis=0)
        cross = np.mean(left * np.conj(right), axis=0)
        coh = np.abs(cross) / np.sqrt(pl * pr + 1e-30)
        out[band_label(lo, hi)] = float(np.mean(coh))
    return out


def stereo_decorrelation(ref: np.ndarray, rec: np.ndarray, sr: int,
                         min_ratio: float = DECORR_MIN_RATIO,
                         ipd_sigma_ratio: float = DECORR_IPD_SIGMA_RATIO) -> dict:
    """Relative inter-channel coherence loss above 2 kHz (stereo collapse).

    Reference-based only: the ratio needs a reference to be meaningful, so it
    cannot be computed on a demo clip without one.  A band is evaluated only
    when the reference itself has an image there (coherence above the floor),
    otherwise the ratio is noise.  Flag fires when either

    * any evaluated band has ``coh_rec / coh_ref < min_ratio`` (primary), or
    * any evaluated band has IPD circular-sigma ratio > ``ipd_sigma_ratio``
      and reference coherence >= 0.5 (phase instability side condition).
    """
    ref = np.asarray(ref, dtype=np.float64)
    rec = np.asarray(rec, dtype=np.float64)
    if ref.ndim != 2 or rec.ndim != 2 or ref.shape[0] < 2 or rec.shape[0] < 2:
        return {
            "status": "mono",
            "flag": False,
            "reasons": [],
            "min_ratio": None,
            "bands_evaluated": 0,
            "bands": {},
            "criteria": {"scope": "reference-based; needs two channels"},
        }
    ref, rec = _prepare_pair(ref, rec)
    X_ref, X_rec = _stft_stereo(ref), _stft_stereo(rec)
    frames = min(X_ref.shape[1], X_rec.shape[1])
    X_ref, X_rec = X_ref[:, :frames], X_rec[:, :frames]
    freqs = np.fft.rfftfreq(STFT_NFFT, 1.0 / sr)
    gate = _frame_gate(X_ref)
    ipd_stats = ipd_per_band(ref, rec, sr)

    bands_out = {}
    ratios = []
    reasons = []
    for lo, hi in BANDS:
        label = band_label(lo, hi)
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() < 2:
            continue
        left = X_ref[0][gate][:, m]
        right = X_ref[1][gate][:, m]
        pl = np.mean(np.abs(left) ** 2, axis=0)
        pr = np.mean(np.abs(right) ** 2, axis=0)
        cross = np.mean(left * np.conj(right), axis=0)
        coh_ref = float(np.mean(np.abs(cross) / np.sqrt(pl * pr + 1e-30)))
        # coherence of rec on the same gated frames (gate comes from ref)
        left_c = X_rec[0][gate][:, m]
        right_c = X_rec[1][gate][:, m]
        pl_c = np.mean(np.abs(left_c) ** 2, axis=0)
        pr_c = np.mean(np.abs(right_c) ** 2, axis=0)
        cross_c = np.mean(left_c * np.conj(right_c), axis=0)
        coh_rec = float(np.mean(np.abs(cross_c) / np.sqrt(pl_c * pr_c + 1e-30)))
        ratio = coh_rec / coh_ref if coh_ref > 0 else float("nan")
        floor = DECORR_REF_COHERENCE_FLOOR.get(label)
        evaluated = bool(floor is not None and np.isfinite(ratio) and coh_ref >= floor)
        ipd = ipd_stats.get(label, {})
        sigma_ratio = ipd.get("raw_std_ratio", float("nan"))
        bands_out[label] = {
            "coherence_ref": round(coh_ref, 4),
            "coherence_rec": round(coh_rec, 4),
            "ratio": round(ratio, 4) if np.isfinite(ratio) else None,
            "ref_coherence_floor": floor,
            "evaluated": evaluated,
            "ipd_sigma_ratio": round(float(sigma_ratio), 4) if np.isfinite(sigma_ratio) else None,
            "duplex": duplex_group(lo, hi),
        }
        if not evaluated:
            continue
        ratios.append(ratio)
        if ratio < min_ratio:
            reasons.append(f"coherence_ratio:{label}")
        if (ipd.get("coherence_ref", 0.0) >= DECORR_IPD_MIN_COHERENCE
                and np.isfinite(sigma_ratio) and sigma_ratio > ipd_sigma_ratio):
            reasons.append(f"ipd_instability:{label}")

    flag = bool(reasons)
    return {
        "status": "ok",
        "flag": flag,
        "reasons": reasons,
        "min_ratio": round(float(min(ratios)), 4) if ratios else None,
        "bands_evaluated": len(ratios),
        "bands": bands_out,
        "criteria": {
            "min_coherence_ratio": min_ratio,
            "ref_coherence_floors": dict(DECORR_REF_COHERENCE_FLOOR),
            "ipd_sigma_ratio": ipd_sigma_ratio,
            "scope": "reference-based; not applicable to reference-free demo evaluation",
        },
    }


def measure_stereo_decorrelation(ref: np.ndarray, rec: np.ndarray, sr: int) -> MetricResult:
    """MetricResult wrapper for :func:`stereo_decorrelation`."""
    report = stereo_decorrelation(ref, rec, sr)
    result = MetricResult(
        name="stereo_decorrelation",
        value=report["min_ratio"],
        unit="ratio",
        details=report,
    )
    if report["flag"]:
        result.flag("stereo_decorrelated")
    return result
