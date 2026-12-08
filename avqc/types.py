"""Shared result types.

Every metric returns a :class:`MetricResult` so that the pipeline, the JSON
export and the HTML report can stay metric-agnostic.  A metric result carries:

* ``name``      stable identifier (snake_case), used as the JSON key;
* ``value``     the headline number (float) or ``None`` when not measurable;
* ``unit``      physical unit of ``value`` (``"LUFS"``, ``"ms"``, ``"Hz"`` ...);
* ``flags``     machine-readable verdicts such as ``"clipping"``;
* ``details``   free-form dict with everything needed to *explain* the score
                (per-channel numbers, event timestamps, confidence, ...).

The convention throughout the project: **a metric must be able to say why it
fired**.  A single MOS number is not an acceptable output.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class MetricResult:
    name: str
    value: Optional[float] = None
    unit: str = ""
    flags: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def flag(self, *names: str) -> "MetricResult":
        for n in names:
            if n not in self.flags:
                self.flags.append(n)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClipReport:
    """Everything we know about one media file."""

    path: str
    info: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    score: Optional[float] = None
    score_audio: Optional[float] = None        # 100 - audio penalties (single file, no reference)
    score_audio_pair: Optional[float] = None   # same, but including reference-based flags
    pair_flags: List[str] = field(default_factory=list)  # reference-based flags only
    score_av: Optional[float] = None           # AV penalty points (0 = no AV penalty)

    def add(self, result: MetricResult) -> None:
        self.metrics[result.name] = result.to_dict()
        for f in result.flags:
            if f not in self.flags:
                self.flags.append(f)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
