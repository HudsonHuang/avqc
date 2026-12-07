"""Metric registry.

Each module exposes one ``measure_*`` entry point returning a MetricResult.
The pipeline imports them through this registry so that adding a metric means
touching one file, not the pipeline.
"""

from __future__ import annotations

from .artifacts import measure_artifacts
from .bandwidth import measure_bandwidth
from .loudness import measure_loudness
from .phase import measure_phase
from .stereo import measure_stereo
from .sync import measure_sync

AUDIO_METRICS = {
    "loudness": measure_loudness,
    "bandwidth": measure_bandwidth,
    "stereo": measure_stereo,
    "phase": measure_phase,
    "artifacts": measure_artifacts,
}

__all__ = [
    "AUDIO_METRICS",
    "measure_loudness",
    "measure_bandwidth",
    "measure_stereo",
    "measure_phase",
    "measure_artifacts",
    "measure_sync",
]
