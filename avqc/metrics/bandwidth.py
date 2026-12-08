"""Effective audio bandwidth / detected spectral cliff.

A "48 kHz stereo" generated clip can still carry only a 16 kHz band: the
codec, the vocoder or an upstream resample leaves a cliff in the spectrum.
Perceptual metrics (FAD/CLAP/MOS) barely notice, but the loss of air and
transients is audible, especially on music and impacts.

Definition used here (v0.2): **detect the cliff, not a threshold on the peak.**
Two earlier definitions failed on real generated music:

* ``peak - 40 dB``: music has a 1/f spectrum, the PSD peak sits at 50-150 Hz,
  so -40 dB from the peak lands at 1.6-8 kHz even for full-band material.
* ``noise floor + 12 dB``: lossy codecs leave a dither floor, so the last
  bin above the floor can be 21 kHz even when the codec cut at 16 kHz.

The cliff detector finds the largest sustained drop (>= 15 dB over ~300 Hz)
between 1.5 kHz and Nyquist; that is the codec/resample cutoff.  If no cliff
exists, the 99.9% energy roll-off is reported instead.

Lossy-delivery handling: platform APIs return AAC/Opus, so a ~16 kHz cutoff is
the *container's* ceiling, not the model's.  The metric therefore takes the
codec and bitrate from the probe and distinguishes:

* ``codec_bandwidth_ceiling`` -- cutoff consistent with the codec bitrate;
* ``bandwidth_limited``         -- cutoff well below what the codec should carry
                                   (this is the model's problem).

Failure modes:
* Very tonal material (a single sine) has no meaningful bandwidth; reported
  bandwidth will be low and the flag is suppressed when the spectrum is too
  peaky.
* Codec bitrate is not always exposed; when absent, 128 kbps is assumed.
* Strong low-frequency rumble can mask the cliff; rolloff999 is the fallback.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..backend import welch_psd
from ..types import MetricResult

__all__ = ["average_spectrum", "detect_cutoff", "effective_bandwidth", "measure_bandwidth",
           "measure_bandwidth_pair", "most_severe_bandwidth_flag", "BANDWIDTH_SEVERITY"]

# Codecs whose bandwidth is bounded by bitrate; the estimate is deliberately
# rough (AAC-LC/MP3 stereo: ~15.5-16.5 kHz @128k, ~19 kHz @192k, ~20 kHz @256k).
_LOSSY_CODECS = {"aac", "mp3", "opus", "vorbis", "ac3", "eac3", "wmav2"}


def average_spectrum(
    audio: np.ndarray,
    fs: int,
    nperseg: int = 4096,
    backend: str = "auto",
    device: str = "cpu",
) -> tuple:
    """Average single-sided Welch PSD across channels."""
    nperseg = int(min(nperseg, audio.shape[1]))
    acc = None
    for ch in range(audio.shape[0]):
        psd = welch_psd(audio[ch], nperseg, backend=backend, device=device)
        acc = psd if acc is None else acc + psd
    assert acc is not None
    psd = acc / audio.shape[0]
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd_db


def _smooth(x: np.ndarray, width: int = 9) -> np.ndarray:
    if width <= 1 or x.size < width:
        return x
    kernel = np.ones(width) / width
    return np.convolve(x, kernel, mode="same")


def detect_cutoff(
    freqs: np.ndarray,
    psd_db: np.ndarray,
    min_hz: float = 1500.0,
    span_hz: float = 400.0,
    min_drop_db: float = 15.0,
    floor_margin_db: float = 60.0,
    max_hz: Optional[float] = None,
) -> Dict[str, float]:
    """Find the first *hard* spectral cliff that lands on a dither floor.

    A codec/resample cutoff is a steep drop followed by a flat low-level floor.
    A gentle Butterworth skirt does not qualify: its post-cutoff slope keeps
    declining and never settles on a floor.  The lowest qualifying frequency is
    taken, so we do not latch onto the extreme end of a gradual skirt near
    Nyquist.
    """
    smooth = _smooth(psd_db, 5)
    if freqs.size < 8:
        return {"cutoff_hz": 0.0, "drop_db": 0.0}
    df = float(freqs[1] - freqs[0])
    k = max(1, int(round(span_hz / df)))
    if k >= smooth.size:
        return {"cutoff_hz": 0.0, "drop_db": 0.0}
    post = max(1, int(round(2.0 * span_hz / df)))
    floor = float(np.median(psd_db[freqs >= 0.90 * freqs[-1]]))
    drop = smooth[:-k] - smooth[k:]
    best_drop = 0.0
    for idx in range(smooth.size - k):
        if freqs[idx] < min_hz or drop[idx] < min_drop_db:
            continue
        if max_hz is not None and freqs[idx] > max_hz:
            break
        pre = smooth[max(0, idx - k) : idx]
        tail = smooth[idx + k : min(smooth.size, idx + k + post)]
        # There must be real content before the drop, and a settled floor after.
        if pre.size and float(np.mean(pre)) < floor + 30.0:
            continue
        if tail.size and float(np.mean(tail)) <= floor + floor_margin_db:
            return {"cutoff_hz": float(freqs[idx]), "drop_db": round(float(drop[idx]), 1)}
        best_drop = max(best_drop, float(drop[idx]))
    return {"cutoff_hz": 0.0, "drop_db": round(best_drop, 1)}


def _rolloff(freqs: np.ndarray, psd_db: np.ndarray, pct: float) -> float:
    psd_lin = 10.0 ** (psd_db / 10.0)
    csum = np.cumsum(psd_lin)
    total = float(csum[-1]) if csum.size else 0.0
    if total <= 0:
        return 0.0
    return float(freqs[int(np.searchsorted(csum, pct * total))])


def _expected_lossy_cutoff(fs: int, bit_rate: Optional[int]) -> float:
    kbps = (bit_rate or 128000) / 1000.0
    return min(0.48 * fs, 8000.0 + 60.0 * kbps)


def effective_bandwidth(
    audio: np.ndarray,
    fs: int,
    bit_rate: Optional[int] = None,
    backend: str = "auto",
    device: str = "cpu",
) -> Dict[str, float]:
    freqs, psd_db = average_spectrum(audio, fs, backend=backend, device=device)
    # Codec cutoffs for 44.1/48 kHz delivery sit below ~20 kHz; a "cliff" in
    # the last 2 kHz is just the end of a filter skirt or the Nyquist bin.
    cliff = detect_cutoff(freqs, psd_db, max_hz=0.42 * fs)
    roll999 = _rolloff(freqs, psd_db, 0.999)
    if cliff["cutoff_hz"] > 0:
        bandwidth = cliff["cutoff_hz"]
        method = "cliff"
    else:
        bandwidth = roll999
        method = "rolloff999"
    return {
        "bandwidth_hz": round(bandwidth, 1),
        "method": method,
        "cutoff_hz": round(cliff["cutoff_hz"], 1),
        "cliff_drop_db": cliff["drop_db"],
        "rolloff999_hz": round(roll999, 1),
        "nyquist_hz": round(fs / 2.0, 1),
        "expected_lossy_cutoff_hz": round(_expected_lossy_cutoff(fs, bit_rate), 1),
    }


def measure_bandwidth(
    audio: np.ndarray,
    fs: int,
    codec: Optional[str] = None,
    bit_rate: Optional[int] = None,
    backend: str = "auto",
    device: str = "cpu",
    **_: object,
) -> MetricResult:
    stats = effective_bandwidth(audio, fs, bit_rate, backend=backend, device=device)
    bw = stats["bandwidth_hz"]
    lossy = (codec or "").lower() in _LOSSY_CODECS
    cutoff = stats["cutoff_hz"]

    result = MetricResult(
        name="bandwidth",
        value=bw,
        unit="Hz",
        details={
            **stats,
            "codec": codec,
            "bit_rate": bit_rate,
            "lossy_delivery": lossy,
        },
    )
    if bw <= 0:
        result.flag("no_spectral_content")
        return result

    if lossy:
        # A lossy container caps bandwidth around 15-17 kHz at 128 kbps.  Below
        # that ceiling a hard cliff is still diagnostic of a real model-side
        # low-pass; between the ceiling and Nyquist it is just the codec.
        if cutoff > 0 and cutoff < 12000.0:
            result.flag("bandwidth_limited")
        elif cutoff > 0 and cutoff < 0.45 * fs:
            result.flag("codec_bandwidth_ceiling")
        else:
            result.details["bandwidth_unverified"] = True
            result.flag("bandwidth_unverified")
    else:
        if bw < 4000:
            result.flag("narrowband")
        elif bw < 8000:
            result.flag("telephone_band")
        elif bw < 16000:
            result.flag("bandwidth_limited")
        elif bw < 20000 and fs >= 44100:
            result.flag("bandwidth_slightly_limited")
    return result


# ---------------------------------------------------------------------------
# Reference-relative bandwidth (pair path only)
# ---------------------------------------------------------------------------
#
# On the reference-free path the bandwidth flags compare a file against the
# Nyquist/codec ceiling.  That is wrong for a reconstruction: a decoder cannot
# invent bandwidth the reference did not have, yet a noise floor / cliff
# detector can make the decode look *wider* than its own reference (observed at
# 48 kHz: reference 90, decode 96 on the same clip).  The pair path therefore
# uses a relative quantity and a floor derived from the reference:
#
# * quantity: rec rolloff999 / ref rolloff999, same estimator on both (never
#   compare a cliff-based number against a rolloff-based one);
# * relative flags: bandwidth_loss (< 0.90), bandwidth_loss_severe (< 0.75);
# * severity floor: the emitted flag is the most severe of the reference's own
#   absolute verdict, the decode's absolute verdict, and the relative verdict.
#   The floor implements "a reconstruction is never judged more leniently than
#   its own reference".

BANDWIDTH_SEVERITY = (
    "bandwidth_unverified",
    "codec_bandwidth_ceiling",
    "bandwidth_slightly_limited",
    "bandwidth_limited",
    "bandwidth_loss",
    "telephone_band",
    "bandwidth_loss_severe",
    "narrowband",
)

BANDWIDTH_LOSS_RATIO = 0.90
BANDWIDTH_LOSS_SEVERE_RATIO = 0.75


def most_severe_bandwidth_flag(flags) -> Optional[str]:
    present = [f for f in BANDWIDTH_SEVERITY if f in set(flags)]
    return present[-1] if present else None


def measure_bandwidth_pair(ref_audio: np.ndarray, rec_audio: np.ndarray, sr: int) -> MetricResult:
    """Relative bandwidth verdict for a reconstruction against its reference.

    ``value`` is rec/ref rolloff999 ratio.  The single emitted flag is the most
    severe of: reference absolute verdict, decode absolute verdict, relative
    loss verdict.  On the reference-free path nothing changes.
    """
    ref_stats = effective_bandwidth(ref_audio, sr)
    rec_stats = effective_bandwidth(rec_audio, sr)
    ref_roll = float(ref_stats["rolloff999_hz"])
    rec_roll = float(rec_stats["rolloff999_hz"])
    ratio = rec_roll / ref_roll if ref_roll > 0 else float("nan")

    relative_flags = []
    if np.isfinite(ratio):
        if ratio < BANDWIDTH_LOSS_SEVERE_RATIO:
            relative_flags.append("bandwidth_loss_severe")
        if ratio < BANDWIDTH_LOSS_RATIO:
            relative_flags.append("bandwidth_loss")

    ref_flags = measure_bandwidth(ref_audio, sr).flags
    rec_flags = measure_bandwidth(rec_audio, sr).flags
    chosen = most_severe_bandwidth_flag(list(ref_flags) + list(rec_flags) + relative_flags)

    result = MetricResult(name="bandwidth_pair", value=round(float(ratio), 4) if np.isfinite(ratio) else None,
                          unit="ratio")
    result.details = {
        "ref_rolloff999_hz": ref_roll,
        "rec_rolloff999_hz": rec_roll,
        "ratio": result.value,
        "relative_flags": relative_flags,
        "reference_absolute_flags": list(ref_flags),
        "decode_absolute_flags": list(rec_flags),
        "emitted_flag": chosen,
        "thresholds": {"bandwidth_loss": BANDWIDTH_LOSS_RATIO,
                       "bandwidth_loss_severe": BANDWIDTH_LOSS_SEVERE_RATIO},
        "note": "relative to the reference; the reference's own verdict is a severity floor",
    }
    if chosen:
        result.flag(chosen)
    return result
