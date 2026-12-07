"""avqc -- audio-video quality control.

Public, CPU-only, interpretable screening metrics for audio-visual media.
See ``docs/methodology.md`` for the definition and failure modes of every
metric, and ``docs/benchmark.md`` for how the scores are used in the
leaderboard.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .types import ClipReport, MetricResult  # noqa: F401
