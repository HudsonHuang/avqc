"""Sync estimator: sign convention, known shift recovery, confidence."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from avqc.io import decode_audio, decode_video_gray
from avqc.metrics.sync import (
    audio_onset_envelope,
    estimate_offset,
    measure_sync,
    visual_motion_energy,
)
from tests.conftest import clicks_at

FFMPEG = shutil.which("ffmpeg")


def _pulse_signal(seconds: float, fps: float, events, width_s: float = 0.05) -> np.ndarray:
    """A 1-D envelope with narrow bumps at the given event times."""
    t = np.arange(int(seconds * fps)) / fps
    env = np.zeros_like(t)
    for e in events:
        env += np.exp(-0.5 * ((t - e) / (width_s / 2.0)) ** 2)
    return env


def test_estimate_offset_recovers_known_shift():
    fps = 100.0
    events = [1.0, 1.8, 2.6, 3.4]
    video = _pulse_signal(4.0, fps, events)
    audio = _pulse_signal(4.0, fps, [e + 0.12 for e in events])
    est = estimate_offset(audio, video, env_fps=fps)
    assert est["offset_ms"] == pytest.approx(120.0, abs=15.0)
    assert est["confidence"] > 0.6


def test_estimate_offset_negative_shift():
    fps = 100.0
    events = [1.0, 2.0, 3.0]
    video = _pulse_signal(4.0, fps, events)
    audio = _pulse_signal(4.0, fps, [e - 0.08 for e in events])
    est = estimate_offset(audio, video, env_fps=fps)
    assert est["offset_ms"] == pytest.approx(-80.0, abs=15.0)


def test_estimate_offset_has_no_crash_on_flat_signals():
    est = estimate_offset(np.zeros(400), np.zeros(400))
    assert est["offset_ms"] == 0.0
    assert est["confidence"] == 0.0


def test_audio_onset_envelope_peaks_at_events(fs):
    audio = clicks_at([0.5, 1.0, 1.5], 2.0, fs)
    env = audio_onset_envelope(audio, fs)
    fps = 100.0
    for event in (0.5, 1.0, 1.5):
        idx = int(event * fps)
        window = env[max(0, idx - 3) : idx + 8]
        assert window.size and window.max() > 0.5 * env.max()


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
def test_end_to_end_sync_on_generated_clip(tmp_path: Path, fs: int):
    """Generate a 4 s clip whose brightness pulses with the audio clicks,
    delayed by a known 120 ms, and check the estimator recovers it."""
    seconds, fps, size = 4.0, 25, 48
    events = [0.8, 1.6, 2.4, 3.2]
    delay = 0.12

    # Video: one brightness step at each event, so the inter-frame difference
    # has exactly one spike per event (a rise-and-fall pulse would create two).
    n_frames = int(seconds * fps)
    brightness = np.full(n_frames, 20.0)
    for e in events:
        brightness[int(round(e * fps)) :] += 40.0
    brightness = np.clip(brightness, 0, 255).astype(np.uint8)
    frames = np.repeat(brightness[:, None, None], size * size, axis=1).reshape(n_frames, size, size)
    video_path = tmp_path / "clip_noaudio.mp4"
    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{size}x{size}", "-r", str(fps),
        "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
    ]
    proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
    if proc.returncode != 0:
        pytest.skip(f"libx264 unavailable: {proc.stderr[:200]}")

    # Audio: clicks at the event times + delay.
    audio = clicks_at([e + delay for e in events], seconds, fs)
    wav_path = tmp_path / "audio.wav"
    wavfile.write(wav_path, fs, audio)

    clip_path = tmp_path / "clip.mp4"
    proc = subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-i", str(video_path), "-i", str(wav_path),
         "-c:v", "copy", "-c:a", "aac", "-shortest", str(clip_path)],
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr

    audio_dec, sr = decode_audio(str(clip_path), sample_rate=fs, channels=1, mono=True)
    video_frames, video_fps = decode_video_gray(str(clip_path), size=48)
    result = measure_sync(audio_dec, sr, video_frames, video_fps)
    assert result.value == pytest.approx(120.0, abs=60.0), result.details
    assert result.details["confidence"] > 0.3, result.details
