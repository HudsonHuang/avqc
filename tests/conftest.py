"""Shared synthetic-signal helpers for the unit tests.

Every test builds its own signal so that the expected value is known
analytically; no external audio assets are required.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def fs() -> int:
    return 48000


def sine(freq: float, seconds: float, fs: int, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * fs)) / fs
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stereo(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.stack([left, right]).astype(np.float32)


def white_noise(seconds: float, fs: int, amplitude: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amplitude * rng.standard_normal(int(seconds * fs))).astype(np.float32)


def clicks_at(times, seconds: float, fs: int, click_s: float = 0.02) -> np.ndarray:
    """Impulse-like bursts (windowed 2 kHz tone) at the given times."""
    n = int(seconds * fs)
    out = np.zeros(n, dtype=np.float32)
    length = int(click_s * fs)
    t = np.arange(length) / fs
    burst = np.sin(2 * np.pi * 2000 * t) * np.hanning(length)
    for when in times:
        start = int(round(when * fs))
        end = min(n, start + length)
        if start >= n:
            continue
        out[start:end] += burst[: end - start].astype(np.float32)
    return out
