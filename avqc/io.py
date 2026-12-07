"""Media decoding / probing with ffmpeg as the only backend.

Why ffmpeg and not libsndfile / decord / torchaudio: the tool must run on a
laptop CPU with one external binary and two Python dependencies (numpy, scipy).
ffmpeg already solves decoding, resampling, channel mapping and container
quirks; we only need raw float32 PCM and low-resolution gray frames.

Channel convention: audio is returned as ``float32`` with shape
``(channels, samples)`` and values in ``[-1, 1]`` (samples above full scale are
preserved, not clipped, so that clipping can be measured).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


class MediaError(RuntimeError):
    pass


def _require(binary: str) -> str:
    path = shutil.which(binary)
    if path is None:
        raise MediaError(
            f"`{binary}` not found on PATH. Install ffmpeg (>= 5) and retry."
        )
    return path


def ffprobe_json(path: str) -> Dict[str, Any]:
    """Return the raw ``ffprobe -show_streams -show_format`` JSON."""
    binary = _require(FFPROBE)
    cmd = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise MediaError(f"ffprobe failed on {path!r}: {out.stderr.strip()}")
    return json.loads(out.stdout)


def _fraction(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else None
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


@dataclass
class MediaInfo:
    path: str
    duration_s: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str = ""
    audio_codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    bit_rate: int = 0
    container: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 3),
            "has_video": self.has_video,
            "has_audio": self.has_audio,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_rate": self.bit_rate,
            "container": self.container,
            **self.extra,
        }


def probe(path: str) -> MediaInfo:
    """Probe one file into a :class:`MediaInfo`."""
    raw = ffprobe_json(path)
    streams: List[Dict[str, Any]] = raw.get("streams", [])
    fmt: Dict[str, Any] = raw.get("format", {})

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = _fraction(fmt.get("duration"))
    if duration is None:
        duration = max(
            (_fraction(s.get("duration")) or 0.0) for s in streams
        ) if streams else 0.0

    info = MediaInfo(
        path=path,
        duration_s=duration or 0.0,
        has_video=video is not None,
        has_audio=audio is not None,
        container=fmt.get("format_name", ""),
        bit_rate=int(float(fmt.get("bit_rate") or 0)),
    )
    if video is not None:
        info.width = int(video.get("width") or 0)
        info.height = int(video.get("height") or 0)
        info.fps = _fraction(video.get("avg_frame_rate")) or _fraction(
            video.get("r_frame_rate")
        ) or 0.0
        info.video_codec = video.get("codec_name", "")
        info.extra["pix_fmt"] = video.get("pix_fmt", "")
    if audio is not None:
        info.sample_rate = int(audio.get("sample_rate") or 0)
        info.channels = int(audio.get("channels") or 0)
        info.audio_codec = audio.get("codec_name", "")
        info.extra["channel_layout"] = audio.get("channel_layout", "")
        info.extra["audio_bit_rate"] = int(audio.get("bit_rate") or 0)
        info.extra["audio_duration_s"] = _fraction(audio.get("duration"))
    return info


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample along the last axis.

    Prefers ``librosa`` (soxr_hq) because the project treats resampling as an
    explicit, opt-in step; falls back to scipy's polyphase filter when librosa
    is not installed.  The acoustic path never resamples by default: metrics
    run at the file's native sample rate.
    """
    if orig_sr == target_sr:
        return audio
    try:
        import librosa

        return librosa.resample(
            np.asarray(audio, dtype=np.float32),
            orig_sr=int(orig_sr),
            target_sr=int(target_sr),
            axis=-1,
            res_type="soxr_hq",
        ).astype(np.float32)
    except Exception:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(orig_sr), int(target_sr))
        return resample_poly(
            np.asarray(audio, dtype=np.float64),
            int(target_sr) // g,
            int(orig_sr) // g,
            axis=-1,
        ).astype(np.float32)


def decode_audio(
    path: str,
    sample_rate: Optional[int] = None,
    channels: int = 2,
    start_s: Optional[float] = None,
    duration_s: Optional[float] = None,
    mono: bool = False,
    native_sample_rate: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Decode the first audio stream to float32 PCM.

    ``sample_rate=None`` (default) keeps the file's native rate; pass an int to
    resample explicitly (librosa first, scipy fallback).  Returns
    ``(audio, sample_rate)`` with ``audio`` shaped ``(channels, samples)`` --
    or ``(samples,)`` when ``mono=True``.
    """
    binary = _require(FFMPEG)
    out_channels = 1 if mono else channels
    native_sr = native_sample_rate or probe(path).sample_rate or 48000
    cmd = [
        binary,
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-map",
        "0:a:0",
    ]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.6f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.6f}"]
    cmd += [
        "-ac",
        str(out_channels),
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(
            f"ffmpeg audio decode failed on {path!r}: "
            f"{proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
    if audio.size == 0:
        raise MediaError(f"no audio samples decoded from {path!r}")
    if mono:
        samples = audio
    else:
        samples = audio.reshape(-1, out_channels).T.copy()
    if sample_rate is not None and sample_rate != native_sr:
        samples = resample_audio(samples, native_sr, sample_rate)
        return samples, int(sample_rate)
    return samples, int(native_sr)


def decode_video_gray(
    path: str,
    size: int = 64,
    max_fps: Optional[float] = 100.0,
) -> Tuple[np.ndarray, float]:
    """Decode video as ``(frames, size, size)`` uint8 gray plus native fps.

    ``max_fps`` caps the decode rate (useful to bound memory on 60 fps
    sources); no frames are duplicated, so the returned fps is the effective
    one and downstream code must use it as the time base.
    """
    info = probe(path)
    if not info.has_video:
        raise MediaError(f"no video stream in {path!r}")
    binary = _require(FFMPEG)
    vf = f"scale={size}:{size}:flags=area,format=gray"
    if max_fps:
        vf = f"fps={max_fps:.6f}," + vf
    cmd = [
        binary,
        "-v",
        "error",
        "-i",
        path,
        "-an",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise MediaError(
            f"ffmpeg video decode failed on {path!r}: "
            f"{proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    n = len(proc.stdout) // (size * size)
    if n <= 0:
        raise MediaError(f"no video frames decoded from {path!r}")
    frames = np.frombuffer(proc.stdout[: n * size * size], dtype=np.uint8)
    frames = frames.reshape(n, size, size).copy()
    fps = info.fps
    if max_fps and fps > max_fps:
        fps = max_fps
    return frames, (fps or 25.0)
