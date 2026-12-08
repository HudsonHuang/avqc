"""Batch scanning pipeline: files in, ClipReport + JSON/HTML out.

The pipeline intentionally keeps every metric independent: a failing metric
(e.g. a decode error) does not abort the scan, it is recorded as an error and
the remaining metrics still run.  Screening a 10k-clip corpus must survive
individual bad files.
"""

from __future__ import annotations

import concurrent.futures as futures
import glob
import os
import traceback
from typing import Dict, Iterable, List, Optional

from . import __version__
from .io import MediaInfo, decode_audio, decode_video_gray, probe
from .metrics import AUDIO_METRICS, compare_pair, measure_sync
from .types import ClipReport

SUPPORTED_EXTS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg",
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus",
}

# Screening score is a heuristic triage aid, NOT a perceptual MOS.  It is a
# weighted sum of proven defects; the weights encode "how likely is this to
# hurt a downstream model", not "how bad does it sound".  The benchmark
# leaderboard uses raw metrics + human scores, never this number alone.
PENALTIES: Dict[str, float] = {
    "audio_missing": 100,
    "silent": 60,
    "no_spectral_content": 30,
    "narrowband": 20,
    "telephone_band": 15,
    "bandwidth_limited": 10,
    "bandwidth_loss": 10,
    "bandwidth_loss_severe": 20,
    "bandwidth_slightly_limited": 3,
    "codec_bandwidth_ceiling": 0,
    "bandwidth_unverified": 0,
    "clipping": 20,
    "true_peak_clipping": 10,
    "true_peak_over": 3,
    "dc_offset": 8,
    "dual_mono": 8,
    "near_dual_mono": 6,
    "stereo_decorrelated": 15,
    "mono_source": 0,
    "polarity_inverted": 20,
    "mono_incompatible": 12,
    "mono_compatibility_loss": 6,
    "channel_imbalance": 6,
    "anti_correlated_channels": 6,
    "internal_dropout": 12,
    "leading_silence": 2,
    "trailing_silence": 2,
    "mains_hum": 8,
    "transient_artifacts": 4,
    "spectral_stripe": 0,
    "very_quiet": 5,
    "too_loud": 5,
    "sync_offset_severe": 15,
    "sync_offset_large": 8,
    "sync_low_confidence": 0,
    "no_video": 0,
    "decode_error": 80,
}


# Flags that belong to the audio-visual dimension.  Everything else in
# PENALTIES is audio.  ``sync_low_confidence`` and ``no_video`` weigh 0 today.
AV_FLAGS = frozenset({
    "sync_offset_severe",
    "sync_offset_large",
    "sync_low_confidence",
    "no_video",
})


def screening_score(flags: Iterable[str]) -> float:
    penalty = sum(PENALTIES.get(f, 0.0) for f in set(flags))
    return round(max(0.0, 100.0 - penalty), 1)


def audio_score(flags: Iterable[str]) -> float:
    """100 minus the audio-only penalties (AV flags excluded)."""
    penalty = sum(PENALTIES.get(f, 0.0) for f in set(flags) if f not in AV_FLAGS)
    return round(max(0.0, 100.0 - penalty), 1)


def av_penalty(flags: Iterable[str]) -> float:
    """AV penalty *points* (positive number, 0 = no AV defect)."""
    return round(sum(PENALTIES.get(f, 0.0) for f in set(flags) if f in AV_FLAGS), 1)


def apply_scores(
    report: ClipReport,
    pair_flags: Optional[Iterable[str]] = None,
    replaced_flags: Optional[Iterable[str]] = None,
) -> None:
    """Fill the score fields.

    ``score_audio`` is the reference-free score of the file itself.  When
    ``pair_flags`` is given (reference-based flags from a ref/rec comparison),
    ``score_audio_pair`` is computed from file flags + pair flags; the
    reference-free ``score_audio`` is deliberately left untouched so a pair
    comparison can never silently inflate or deflate the demo path.
    """
    report.score = screening_score(report.flags)
    report.score_audio = audio_score(report.flags)
    report.score_av = av_penalty(report.flags)
    if pair_flags is None:
        report.score_audio_pair = None
        report.pair_flags = []
        return
    report.pair_flags = sorted(set(pair_flags))
    replaced = set(replaced_flags or ())
    combined = (set(report.flags) - replaced) | set(report.pair_flags)
    report.score = screening_score(combined)
    report.score_av = av_penalty(combined)
    report.score_audio_pair = audio_score(combined)


def collect_paths(inputs: Iterable[str]) -> List[str]:
    paths: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for root, _dirs, files in os.walk(item):
                for name in files:
                    if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                        paths.append(os.path.join(root, name))
        elif os.path.isfile(item):
            paths.append(item)
        else:
            for hit in glob.glob(item):
                if os.path.isfile(hit):
                    paths.append(hit)
    return sorted(dict.fromkeys(paths))


def analyze_file(
    path: str,
    sample_rate: Optional[int] = None,
    video_size: int = 64,
    backend: str = "auto",
    device: str = "cpu",
) -> ClipReport:
    """Run every metric on one media file."""
    report = ClipReport(path=path)
    try:
        info: MediaInfo = probe(path)
    except Exception as exc:  # noqa: BLE001 - a bad file must not kill the scan
        report.info = {"error": f"probe failed: {exc}"}
        report.flags.append("decode_error")
        apply_scores(report)
        return report

    report.info = info.to_dict()
    if not info.has_audio:
        report.flags.append("audio_missing")
        apply_scores(report)
        return report

    try:
        audio, sr = decode_audio(
            path,
            sample_rate=sample_rate,
            channels=2,
            native_sample_rate=info.sample_rate,
        )
    except Exception as exc:  # noqa: BLE001
        report.info["audio_error"] = str(exc)
        report.flags.append("decode_error")
        apply_scores(report)
        return report

    ctx = {
        "backend": backend,
        "device": device,
        "codec": info.audio_codec,
        "bit_rate": info.extra.get("audio_bit_rate"),
    }
    for name, metric in AUDIO_METRICS.items():
        try:
            report.add(metric(audio, sr, **ctx))
        except Exception as exc:  # noqa: BLE001
            report.metrics[name] = {
                "name": name,
                "value": None,
                "unit": "",
                "flags": [],
                "details": {"error": f"{type(exc).__name__}: {exc}"},
            }

    if info.has_video:
        try:
            frames, fps = decode_video_gray(path, size=video_size)
            mono = audio.mean(axis=0)
            report.add(measure_sync(mono, sr, frames, fps, backend=backend, device=device))
        except Exception as exc:  # noqa: BLE001
            report.metrics["sync"] = {
                "name": "sync",
                "value": None,
                "unit": "ms",
                "flags": [],
                "details": {"error": f"{type(exc).__name__}: {exc}"},
            }
    else:
        report.flags.append("no_video")

    apply_scores(report)
    return report


def analyze_pair(
    ref_path: str,
    rec_path: str,
    sample_rate: Optional[int] = None,
    backend: str = "auto",
    device: str = "cpu",
) -> ClipReport:
    """Analyse a reconstruction against its reference.

    Runs the single-file metrics on ``rec_path`` exactly as :func:`analyze_file`
    does, then adds the reference-based comparison metrics (structure / SNR /
    correlation / mel distance / stereo decorrelation) and reconciles the two
    flag sets in one ``apply_scores`` call.  The result carries both
    ``score_audio`` (reference-free, same value the file would get on its own)
    and ``score_audio_pair`` (reference-based).
    """
    report = analyze_file(rec_path, sample_rate=sample_rate, backend=backend, device=device)
    pair_flags: List[str] = []
    for name, result in compare_pair(ref_path, rec_path).items():
        report.metrics[name] = result.to_dict()
        pair_flags.extend(result.flags)
    from .flags import PAIR_REPLACED_FLAGS

    apply_scores(report, pair_flags=pair_flags, replaced_flags=PAIR_REPLACED_FLAGS)
    return report


def scan(
    inputs: Iterable[str],
    sample_rate: Optional[int] = None,
    workers: int = 4,
    progress: bool = False,
    backend: str = "auto",
    device: str = "cpu",
) -> Dict[str, object]:
    """Scan every supported file under ``inputs`` and return the report dict."""
    paths = collect_paths(inputs)
    reports: List[ClipReport] = []
    if progress and paths:
        print(f"avqc: scanning {len(paths)} file(s) with {workers} worker(s)")

    if workers <= 1:
        reports = [analyze_file(p, sample_rate, backend=backend, device=device) for p in paths]
    else:
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            reports = list(
                pool.map(
                    lambda p: analyze_file(p, sample_rate, backend=backend, device=device),
                    paths,
                )
            )

    flag_counts: Dict[str, int] = {}
    for rep in reports:
        for flag in rep.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    scores = [r.score for r in reports if r.score is not None]
    summary = {
        "tool": "avqc",
        "version": __version__,
        "num_files": len(reports),
        "num_flagged": sum(1 for r in reports if r.flags),
        "num_errors": sum(1 for r in reports if "decode_error" in r.flags),
        "mean_score": round(sum(scores) / len(scores), 1) if scores else None,
        "flag_counts": dict(sorted(flag_counts.items(), key=lambda kv: -kv[1])),
        "analysis_sample_rate": "native" if sample_rate is None else sample_rate,
        "backend": backend,
        "device": device,
    }
    return {
        "tool": "avqc",
        "version": __version__,
        "summary": summary,
        "files": [r.to_dict() for r in reports],
    }
