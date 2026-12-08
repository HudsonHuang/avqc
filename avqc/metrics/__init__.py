"""Metric registry.

Each module exposes one ``measure_*`` entry point returning a MetricResult.
The pipeline imports them through this registry so that adding a metric means
touching one file, not the pipeline.
"""

from __future__ import annotations

from .artifacts import measure_artifacts
from .bandwidth import measure_bandwidth
from .latent import (
    LATENT_STATS_SCHEMA,
    latent_geometry,
    pooled_geometry,
    zscore_channels,
)
from .loudness import measure_loudness
from .phase import measure_phase
from .stereo import measure_stereo
from .sync import measure_sync
from .reconstruct import (
    compare_pair,
    measure_correlation,
    measure_mel_distance,
    measure_snr,
    measure_structure,
)

AUDIO_METRICS = {
    "loudness": measure_loudness,
    "bandwidth": measure_bandwidth,
    "stereo": measure_stereo,
    "phase": measure_phase,
    "artifacts": measure_artifacts,
}

RECONSTRUCTION_METRICS = {
    "structure": measure_structure,
    "snr": measure_snr,
    "correlation": measure_correlation,
    "mel_distance": measure_mel_distance,
}

__all__ = [
    "AUDIO_METRICS",
    "RECONSTRUCTION_METRICS",
    "compare_pair",
    "measure_structure",
    "measure_snr",
    "measure_correlation",
    "measure_mel_distance",
    "measure_loudness",
    "measure_bandwidth",
    "measure_stereo",
    "measure_phase",
    "measure_artifacts",
    "measure_sync",
]
