"""Clicks, clipping, dropouts, hum and edge silence.

These are the defects that survive every "does it sound good?" review because
nobody listens frame by frame.  They are also the ones that data pipelines
propagate: a clipped or dropped-out segment teaches the model the wrong
waveform.

Implementations are deliberately simple and auditable.  Each detector returns
event timestamps so the report can point at the damage.

Failure modes:
* ``transient_artifacts`` (click detector) fires on legitimate dense percussion
  and on plosives; treat it as a hint, not a verdict.
* ``dropout`` uses an absolute -50 dBFS floor, so very quiet ambient material
  can produce false positives.  The threshold is exposed in the details.
* Hum detection needs at least a few seconds of material to resolve 50/60 Hz.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

from ..backend import stft_magnitude
from ..types import MetricResult
from .bandwidth import average_spectrum

__all__ = [
    "clipping_stats",
    "silence_events",
    "detect_hum",
    "detect_transients",
    "measure_artifacts",
]

_CLIP_LEVEL = 0.999
_FRAME_S = 0.020
_HOP_S = 0.010


def clipping_stats(audio: np.ndarray) -> dict:
    """Sample-domain clipping: ratio of flat-topped samples and longest run."""
    total = int(audio.size)
    if total == 0:
        return {"clip_ratio": 0.0, "longest_run": 0, "clip_events": 0}
    hit = np.abs(audio) >= _CLIP_LEVEL
    ratio = float(np.count_nonzero(hit)) / total
    longest = 0
    events = 0
    for ch in range(audio.shape[0]):
        row = hit[ch]
        if not np.any(row):
            continue
        # Run-length encode the boolean row.
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        runs = ends - starts
        longest = max(longest, int(runs.max()) if runs.size else 0)
        events += int(np.count_nonzero(runs >= 3))
    return {
        "clip_ratio": round(ratio, 8),
        "longest_run": longest,
        "clip_events": events,
    }


def _frame_rms_db(mono: np.ndarray, fs: int) -> tuple:
    frame = max(1, int(_FRAME_S * fs))
    hop = max(1, int(_HOP_S * fs))
    n = 1 + max(0, (mono.size - frame) // hop)
    if n <= 0:
        return np.array([]), np.array([])
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = mono[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-20)
    db = 20.0 * np.log10(rms)
    times = (np.arange(n) * hop) / float(fs)
    return db, times


def silence_events(audio: np.ndarray, fs: int, threshold_db: float = -50.0, min_s: float = 0.15) -> dict:
    mono = audio.mean(axis=0) if audio.shape[0] > 1 else audio[0]
    db, times = _frame_rms_db(mono, fs)
    if db.size == 0:
        return {"silent": True, "dropouts": [], "leading_s": 0.0, "trailing_s": 0.0}
    silent = db < threshold_db
    if np.all(silent):
        return {
            "silent": True,
            "dropouts": [],
            "leading_s": round(float(times[-1] + _FRAME_S), 3),
            "trailing_s": 0.0,
            "threshold_db": threshold_db,
        }
    active = np.where(~silent)[0]
    first, last = int(active[0]), int(active[-1])
    dropouts = []
    gaps = []
    i = 0
    min_frames = max(1, int(round(min_s / _HOP_S)))
    while i < silent.size:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < silent.size and silent[j]:
            j += 1
        if first < i and j <= last and (j - i) >= min_frames:
            event = {
                "start_s": round(float(times[i]), 3),
                "end_s": round(float(times[min(j, times.size - 1)] + _FRAME_S), 3),
                "duration_s": round((j - i) * _HOP_S, 3),
                "min_db": round(float(np.min(db[i:j])), 1),
                "pre_db": round(float(np.max(db[max(0, i - 3) : i])), 1) if i > 0 else -120.0,
                "post_db": round(float(np.max(db[j : min(j + 3, db.size)])), 1)
                if j < db.size
                else -120.0,
            }
            # A dropout is a SHORT hole punched into otherwise continuous
            # content.  A quiet passage between musical phrases has gradual or
            # long silence and must not be flagged as damage.
            sharp = (
                event["duration_s"] <= 0.25
                and event["min_db"] < -55.0
                and event["pre_db"] > -40.0
                and event["post_db"] > -40.0
            )
            (dropouts if sharp else gaps).append(event)
        i = j
    return {
        "silent": False,
        "dropouts": dropouts,
        "silence_gaps": gaps,
        "leading_s": round(float(times[first]), 3),
        "trailing_s": round(float(max(0.0, times[-1] + _FRAME_S - times[last])), 3),
        "threshold_db": threshold_db,
    }


def detect_hum(audio: np.ndarray, fs: int) -> dict:
    freqs, psd_db = average_spectrum(audio, fs)
    best = {"present": False, "mains_hz": None, "snr_db": 0.0}
    for mains in (50.0, 60.0):
        if mains >= freqs[-1]:
            continue
        idx = int(np.argmin(np.abs(freqs - mains)))
        lo = max(0, idx - 20)  # +-~230 Hz around the mains peak
        hi = min(freqs.size, idx + 21)
        neighbours = np.concatenate([psd_db[lo:max(lo, idx - 3)], psd_db[idx + 4 : hi]])
        if neighbours.size < 5:
            continue
        floor = float(np.median(neighbours))
        snr = float(psd_db[idx] - floor)
        # Require a harmonic too, otherwise it is just bass content.
        h2 = int(np.argmin(np.abs(freqs - 2 * mains)))
        h2_floor = float(np.median(psd_db[max(0, h2 - 20) : h2 + 21]))
        h2_snr = float(psd_db[h2] - h2_floor) if h2 < freqs.size else 0.0
        if snr > 15.0 and h2_snr > 8.0 and snr > best["snr_db"]:
            best = {
                "present": True,
                "mains_hz": mains,
                "snr_db": round(snr, 1),
                "harmonic_snr_db": round(h2_snr, 1),
            }
    return best


def detect_transients(audio: np.ndarray, fs: int, rate_threshold: float = 20.0) -> dict:
    mono = audio.mean(axis=0).astype(np.float64) if audio.shape[0] > 1 else audio[0].astype(np.float64)
    sos = butter(4, min(6000.0, fs / 2.0 - 100.0), btype="highpass", fs=fs, output="sos")
    high = sosfilt(sos, mono)
    frame = max(1, int(0.005 * fs))
    hop = max(1, int(0.0025 * fs))
    n = 1 + max(0, (high.size - frame) // hop)
    if n <= 3:
        return {"events": 0, "rate_per_s": 0.0}
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    env = np.sqrt(np.mean(high[idx] ** 2, axis=1))
    med = float(np.median(env))
    mad = float(np.median(np.abs(env - med))) + 1e-12
    thresh = med + 8.0 * mad
    peaks = np.where(env > thresh)[0]
    # Collapse peaks that belong to the same transient (50 ms window).
    events = 0
    last = -10 ** 9
    min_gap = int(0.05 / 0.0025)
    for p in peaks:
        if p - last >= min_gap:
            events += 1
            last = p
    duration = max(1e-6, mono.size / fs)
    return {
        "events": events,
        "rate_per_s": round(events / duration, 2),
        "threshold_db": round(20.0 * np.log10(thresh + 1e-12), 1),
        "flag": bool(events / duration > rate_threshold),
    }


def detect_spectral_stripes(
    audio: np.ndarray,
    fs: int,
    n_fft: int = 2048,
    hop: int = 512,
    min_hz: float = 5000.0,
    min_excess_db: float = 8.0,
    min_persistence: float = 0.6,
    max_width_hz: float = 400.0,
    backend: str = "auto",
    device: str = "cpu",
) -> dict:
    """Detect narrowband stripes: fixed-frequency tones/buzz that persist.

    A "stripe" is a narrow spectral peak that is (a) far above its immediate
    spectral neighbourhood in the long-term average, (b) present for most of
    the clip at the same frequency, and (c) not a harmonic of a lower musical
    fundamental.  Typical sources: electronic whine, codec/aliasing artefacts,
    a stuck oscillator in a generative model.

    Failure modes:
    * a deliberately held drone note will be flagged -- that is a warning, not
      proof of damage;
    * frequency modulation / vibrato spreads the peak, so a slow vibrato may
      dodge the width test;
    * harmonic check only tests f/2 and f/3, so an isolated overtone with no
      recorded fundamental can still be flagged.
    """
    mono = audio.mean(axis=0) if audio.shape[0] > 1 else audio[0]
    mag = stft_magnitude(mono, n_fft, hop, backend=backend, device=device)
    if mag.shape[0] < 4:
        return {"stripes": [], "flag": False}
    power = mag ** 2
    psd = power.mean(axis=0) + 1e-20
    psd_db = 10.0 * np.log10(psd)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    baseline = median_filter(psd_db, size=21, mode="nearest")
    excess = psd_db - baseline

    max_bin = int(np.searchsorted(freqs, 0.45 * fs))
    candidates = [
        i for i in range(max(1, int(np.searchsorted(freqs, min_hz))), max_bin)
        if excess[i] >= min_excess_db and excess[i] >= excess[i - 1] and excess[i] >= excess[i + 1]
    ]
    # group adjacent candidate bins, keep the strongest per group
    groups = []
    for idx in candidates:
        if groups and idx - groups[-1][-1] <= 2:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    stripes = []
    for group in groups:
        center = max(group, key=lambda i: excess[i])
        width_bins = 0
        i = center
        while i >= 0 and excess[i] > 3.0:
            width_bins += 1
            i -= 1
        i = center + 1
        while i < excess.size and excess[i] > 3.0:
            width_bins += 1
            i += 1
        width_hz = width_bins * (freqs[1] - freqs[0])
        if width_hz > max_width_hz:
            continue
        # harmonic test: if f/2 or f/3 is also a strong peak, treat as music
        is_harmonic = False
        for div in (2, 3):
            f0 = freqs[center] / div
            if f0 < 500:
                continue
            j = int(np.searchsorted(freqs, f0))
            lo, hi = max(0, j - 2), min(excess.size, j + 3)
            if float(np.max(excess[lo:hi])) >= 6.0:
                is_harmonic = True
                break
        if is_harmonic:
            continue
        # persistence: per-frame contrast between the stripe band and neighbours
        lo, hi = max(0, center - 1), min(power.shape[1], center + 2)
        nlo1, nhi1 = max(0, center - 20), max(0, center - 5)
        nlo2, nhi2 = min(power.shape[1], center + 5), min(power.shape[1], center + 20)
        band = power[:, lo:hi].mean(axis=1) + 1e-20
        neigh = np.concatenate([power[:, nlo1:nhi1], power[:, nlo2:nhi2]], axis=1).mean(axis=1) + 1e-20
        contrast = 10.0 * np.log10(band / neigh)
        persistence = float(np.mean(contrast > min_excess_db))
        if persistence < min_persistence:
            continue
        stripes.append({
            "freq_hz": round(float(freqs[center]), 1),
            "excess_db": round(float(excess[center]), 1),
            "persistence": round(persistence, 3),
            "width_hz": round(float(width_hz), 1),
        })
    return {"stripes": stripes, "flag": bool(stripes), "min_hz": min_hz}


def detect_spectral_banding(
    audio: np.ndarray,
    fs: int,
    backend: str = "auto",
    device: str = "cpu",
    min_hz: float = 4000.0,
    min_excess_db: float = 8.0,
) -> dict:
    """Broader spectral-stripe check: narrowband peaks + periodic HF bursts.

    Two patterns are reported:

    1. **Narrowband peaks** in the long-term spectrum (possible whine / codec
       stripes).  Each peak carries frequency, width, excess over a local
       median baseline, recurrence over time, and a harmonic flag (a peak that
       is 2x or 3x a lower peak is probably musical, not an artefact).
    2. **Periodic high-frequency bursts** (energy envelope autocorrelation in
       0.15-0.8 s).  This catches buzzing / "electric noise" pulsing that does
       not show up as a stable tone.

    This is a **texture descriptor, not a defect detector**.  A synth pad or a
    sustained ambient bed can show exactly the same pattern as an electronic
    whine; listening tests are the only way to tell.  The classifier labels the
    pattern (``modulated_hf_bed`` / ``narrowband_tones``) and severity is always
    ``info``; the benchmark must not score it as damage.
    """
    mono = audio.mean(axis=0) if audio.shape[0] > 1 else audio[0]
    mag = stft_magnitude(mono, 2048, 512, backend=backend, device=device)
    power = mag ** 2 + 1e-20
    freqs = np.fft.rfftfreq(2048, d=1.0 / fs)
    psd = power.mean(axis=0)
    psd_db = 10.0 * np.log10(psd)
    baseline = median_filter(psd_db, size=25, mode="nearest")
    excess = psd_db - baseline

    # --- 1. narrowband peaks ------------------------------------------------
    peaks = []
    for i in range(2, excess.size - 2):
        if freqs[i] < min_hz or freqs[i] > 0.45 * fs:
            continue
        if excess[i] < min_excess_db:
            continue
        if not (excess[i] >= excess[i - 1] and excess[i] >= excess[i + 1]):
            continue
        i0 = i
        while i0 > 0 and excess[i0 - 1] > 3.0:
            i0 -= 1
        i1 = i
        while i1 < excess.size - 1 and excess[i1 + 1] > 3.0:
            i1 += 1
        width = float((i1 - i0 + 1) * (freqs[1] - freqs[0]))
        if width > 400.0:
            continue
        harmonic = False
        for div in (2, 3):
            f0 = freqs[i] / div
            if f0 < 500:
                continue
            j = int(np.searchsorted(freqs, f0))
            if float(np.max(excess[max(0, j - 2) : j + 3])) >= 6.0:
                harmonic = True
                break
        band = power[:, max(0, i - 1) : i + 2].mean(axis=1)
        neigh = np.concatenate(
            [power[:, max(0, i - 20) : i - 5], power[:, i + 5 : min(power.shape[1], i + 20)]],
            axis=1,
        ).mean(axis=1)
        contrast = 10.0 * np.log10(band / neigh)
        peaks.append({
            "freq_hz": round(float(freqs[i]), 1),
            "excess_db": round(float(excess[i]), 1),
            "width_hz": round(width, 1),
            "recurrence": round(float(np.mean(contrast > 3.0)), 3),
            "harmonic": harmonic,
        })
    # keep the strongest peak per ~50 Hz neighbourhood
    peaks.sort(key=lambda p: -p["excess_db"])
    kept = []
    for p in peaks:
        if all(abs(p["freq_hz"] - q["freq_hz"]) > 50.0 for q in kept):
            kept.append(p)
    kept = kept[:8]

    # --- 2. periodic high-frequency bursts ---------------------------------
    hf = (freqs >= 6000.0) & (freqs <= min(16000.0, 0.45 * fs))
    env_raw = power[:, hf].mean(axis=1)
    env = env_raw - env_raw.mean()
    if env.size > 16 and float(np.std(env)) > 1e-12:
        ac = np.correlate(env, env, "full")[env.size - 1 :]
        ac = ac / (ac[0] + 1e-20)
        hop_s = 512.0 / fs
        lo = int(0.15 / hop_s)
        hi = min(ac.size - 1, int(0.8 / hop_s))
        if hi > lo:
            k = lo + int(np.argmax(ac[lo:hi]))
            burst = {"period_s": round(k * hop_s, 3), "strength": round(float(ac[k]), 3)}
        else:
            burst = {"period_s": None, "strength": 0.0}
        # Distinguish sustained buzz from isolated clicks/impacts: a click
        # train has very low duty cycle, a buzz modulates a large share of
        # frames.  Without this, the demo's musical clicks false-positive.
        med = float(np.median(env_raw))
        burst["duty"] = round(float(np.mean(env_raw > 2.0 * med)), 3) if med > 0 else 0.0
    else:
        burst = {"period_s": None, "strength": 0.0, "duty": 0.0}

    hf_band = psd[hf]
    if hf_band.size:
        flat = float(np.exp(np.mean(np.log(hf_band))) / (np.mean(hf_band) + 1e-20))
    else:
        flat = 0.0

    inharmonic = [p for p in kept if not p["harmonic"]]
    if (
        burst["strength"] >= 0.45
        and burst["period_s"] is not None
        and burst.get("duty", 0.0) >= 0.15
    ):
        texture_class = "modulated_hf_bed"
    elif len(inharmonic) >= 3:
        texture_class = "narrowband_tones"
    else:
        texture_class = "none"
    return {
        "narrowband_peaks": kept,
        "periodic_hf_burst": burst,
        "hf_noise_flatness": round(flat, 3),
        "texture_class": texture_class,
        "severity": "info" if texture_class != "none" else "none",
        "flag": texture_class != "none",
    }


def measure_artifacts(audio: np.ndarray, fs: int, **ctx) -> MetricResult:
    clip = clipping_stats(audio)
    sil = silence_events(audio, fs)
    hum = detect_hum(audio, fs)
    trans = detect_transients(audio, fs)
    stripes = detect_spectral_stripes(
        audio,
        fs,
        backend=ctx.get("backend", "auto"),
        device=ctx.get("device", "cpu"),
    )
    banding = detect_spectral_banding(
        audio,
        fs,
        backend=ctx.get("backend", "auto"),
        device=ctx.get("device", "cpu"),
    )
    result = MetricResult(
        name="artifacts",
        value=clip["clip_ratio"],
        unit="ratio",
        details={
            "clipping": clip,
            "silence": sil,
            "hum": hum,
            "transients": trans,
            "spectral_stripes": stripes,
            "spectral_banding": banding,
        },
    )
    if clip["clip_ratio"] > 1e-5 or clip["longest_run"] >= 3:
        result.flag("clipping")
    if sil.get("dropouts"):
        result.flag("internal_dropout")
    if sil.get("leading_s", 0.0) > 0.5:
        result.flag("leading_silence")
    if sil.get("trailing_s", 0.0) > 0.5:
        result.flag("trailing_silence")
    if hum.get("present"):
        result.flag("mains_hum")
    if trans.get("flag"):
        result.flag("transient_artifacts")
    if stripes.get("flag"):
        result.flag("spectral_stripe")
    # NOTE: ``spectral_banding`` is deliberately NOT a flag.  It describes a
    # texture (e.g. a synthetic HF pad) that can be intentional; only listening
    # can decide.  It stays in details["spectral_banding"]["texture_class"].
    return result
