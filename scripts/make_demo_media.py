#!/usr/bin/env python3
"""Generate a small demo set with known, labelled defects.

This is the seed of the synthetic ground-truth protocol: start from one clean
clip, inject exactly one defect at a time, and keep the label.  A screening
metric that cannot recover these labels must not be trusted on real data.

Usage:
    python scripts/make_demo_media.py --out examples/sample
    avqc scan --input examples/sample --out report
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FS = 48000
SECONDS = 6.0
FPS = 25
SIZE = 240
EVENTS = [1.0, 2.0, 3.0, 4.0, 5.0]


def _click(fs: int, seconds: float = 0.06) -> np.ndarray:
    n = int(seconds * fs)
    t = np.arange(n) / fs
    noise = np.random.default_rng(7).standard_normal(n)
    env = np.exp(-t * 60.0)
    return (0.6 * noise * env).astype(np.float32)


def clean_audio() -> np.ndarray:
    """A correlated-but-stereo bed plus clicks at the visual events.

    The channels share the harmonic bed and the noise floor (so ICC ~0.9) but
    differ by a tiny delay/noise, which is what real stereo looks like.  This
    matters: a polarity-inversion variant is only detectable when the channels
    are correlated in the first place.
    """
    n = int(SECONDS * FS)
    t = np.arange(n) / FS
    chord = (0.05 * np.sin(2 * np.pi * 110 * t)
             + 0.04 * np.sin(2 * np.pi * 220 * t + 0.3)
             + 0.03 * np.sin(2 * np.pi * 330 * t + 0.7))
    rng = np.random.default_rng(3)
    noise = 0.02 * rng.standard_normal(n)  # full-band floor
    left = chord + noise + 0.004 * rng.standard_normal(n)
    right = chord + np.roll(noise, 3) + 0.004 * rng.standard_normal(n)
    audio = np.stack([left, right]).astype(np.float32)
    click = _click(FS)
    for event in EVENTS:
        start = int(event * FS)
        audio[0, start : start + click.size] += 0.6 * click
        audio[1, start : start + click.size] += 0.6 * click
    peak = float(np.max(np.abs(audio)))
    return (audio / peak * 0.5).astype(np.float32)


def render_video(tmp: Path) -> Path:
    """Dark frames with a monotonic brightness step at each event.

    A rise-and-fall bar produces two motion spikes per event; a step produces
    exactly one, which is what makes the audio/video sync estimator usable on
    this toy fixture.
    """
    n_frames = int(SECONDS * FPS)
    brightness = np.full(n_frames, 20.0)
    for event in EVENTS:
        brightness[int(round(event * FPS)) :] += 40.0
    brightness = np.clip(brightness, 0, 255).astype(np.uint8)
    frames = np.repeat(brightness[:, None, None], SIZE * SIZE, axis=1).reshape(n_frames, SIZE, SIZE)
    path = tmp / "video.mp4"
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS),
        "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path),
    ]
    proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.decode("utf-8", "replace"))
    return path


def mux(video: Path, audio: np.ndarray, out: Path) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        wav_path = Path(fh.name)
    wavfile.write(wav_path, FS, np.clip(audio.T, -1.0, 1.0))
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav_path),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(FS), "-ac", "2",
        "-shortest", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True)
    wav_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.decode("utf-8", "replace"))


def _lowpass(audio: np.ndarray, cutoff: float) -> np.ndarray:
    """Brick-wall low-pass via FFT so that the cut is a *hard cliff*.

    A Butterworth skirt is not representative of the defect this fixture is
    meant to model (an upsample/resample that removes the top band), and a
    gentle skirt is intentionally not detected as a codec-style cliff.
    """
    spec = np.fft.rfft(audio.astype(np.float64), axis=1)
    freqs = np.fft.rfftfreq(audio.shape[1], 1.0 / FS)
    spec[:, freqs > cutoff] = 0.0
    return np.fft.irfft(spec, n=audio.shape[1], axis=1).astype(np.float32)


def _delay(audio: np.ndarray, ms: float) -> np.ndarray:
    n = int(round(ms / 1000.0 * FS))
    out = np.zeros_like(audio)
    if n > 0:
        out[:, n:] = audio[:, :-n]
    else:
        out[:, :n] = audio[:, -n:]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="examples/sample")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = clean_audio()

    with tempfile.TemporaryDirectory() as td:
        video = render_video(Path(td))
        variants = {
            # name: (audio, note)
            "00_clean.mp4": clean,
            "01_dual_mono.mp4": np.stack([clean[0], clean[0]]),
            "02_bandwidth_7k5.mp4": _lowpass(clean, 7500),
            "03_clipping.mp4": np.clip(clean * 3.2, -1.0, 1.0).astype(np.float32),
            "04_offset_250ms.mp4": _delay(clean, 250.0),
            "05_polarity_inverted.mp4": np.stack([clean[0], -clean[1]]),
            "06_dropout.mp4": _inject_dropout(clean),
        }
        for name, audio in variants.items():
            mux(video, audio, out_dir / name)
            print("wrote", out_dir / name)

    labels = {
        "00_clean.mp4": [],
        "01_dual_mono.mp4": ["dual_mono"],
        "02_bandwidth_7k5.mp4": ["bandwidth_limited"],
        "03_clipping.mp4": ["clipping", "true_peak_clipping"],
        "04_offset_250ms.mp4": ["sync_offset_severe"],
        "05_polarity_inverted.mp4": ["polarity_inverted", "mono_incompatible"],
        "06_dropout.mp4": ["internal_dropout"],
    }
    import json

    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print("wrote", out_dir / "labels.json")


def _inject_dropout(audio: np.ndarray) -> np.ndarray:
    out = audio.copy()
    start = int(3.4 * FS)
    out[:, start : start + int(0.2 * FS)] = 0.0
    return out


if __name__ == "__main__":
    main()
