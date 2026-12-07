---
name: avqc
description: >-
  Audio-video quality control for generated or collected media: measure
  audio-visual sync offset with confidence, fake/near-dual-mono stereo, phase
  and mono compatibility, codec bandwidth, clipping, dropouts, loudness and
  spectral stripes, then produce a JSON + HTML report. Use when the user asks
  to evaluate audio quality of generated videos, benchmark an audio-video
  generation model, check whether audio and video are in sync, screen a video
  dataset for audio defects, or inspect why a clip sounds wrong. Runs locally,
  CPU-only, with no LLM tokens and no network. Not a substitute for human
  listening tests or perceptual MOS models.
metadata:
  requires:
    bins: ["ffmpeg", "ffprobe"]
  pip: ["numpy", "scipy"]
---

# AVQC — give an agent a measurement rig for audio-visual media

AVQC is a deterministic acoustic/video measurement CLI. **No LLM calls, no
network, no GPU required** — the acoustic path is cheap enough to run over a
whole dataset and is fully explainable. That is the point: the expensive agent
should spend tokens on interpretation, not on computing LUFS.

## When to use

- "Evaluate the audio quality of these generated videos"
- "Benchmark model X on audio-visual generation"
- "Check if the audio and video are in sync"
- "Screen this video dataset for bad audio"
- "Why does this clip sound off / mono / muffled / buzzy?"

Do **not** use it for: human MOS collection, speech transcription, music
structure analysis, or deciding whether a generation is semantically correct
(those need listening tests / MLLMs).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/avqc scan --input path/to/clips --out report
```

Outputs in `report/`:

- `report.json` — every metric with `value`, `flags`, `details`
- `files.csv` — one row per clip (leaderboard submission format)
- `index.html` — human-readable report

Useful options:

```bash
avqc scan --input dir --workers 4            # parallel ffmpeg decode
avqc scan --input dir --backend torch --device cuda   # GPU for PSD/STFT
avqc scan --input dir --sample-rate 48000    # explicit resample (librosa)
```

## How to read the result

1. Start with `summary.flag_counts`.
2. Treat these as **defects**: `clipping`, `true_peak_clipping`,
   `polarity_inverted`, `mono_incompatible`, `internal_dropout`,
   `narrowband`, `bandwidth_limited`, `sync_offset_large/severe` (only when the
   metric is reliable).
3. Treat these as **delivery artifacts, not model faults**:
   `codec_bandwidth_ceiling`, `bandwidth_unverified`, `sync_low_confidence`.
4. Treat these as **warnings to verify by ear**: `spectral_stripe`,
   `near_dual_mono`, `silence_gaps`. `details["artifacts"]["spectral_banding"]`
   is an informational texture class (`modulated_hf_bed`, `narrowband_tones`),
   not a flag and not a defect — a synthetic ambient bed can trigger it.
5. Every metric has a `details` block with the evidence (timestamps,
   confidence, per-channel values). Quote it when explaining a score.

## Definitions and failure modes

See `docs/methodology.md`. Two rules that must not be violated:

- **Never report a sync offset without its confidence.** The estimator gates at
  confidence ≥ 0.25 and z ≥ 5; below that it only raises
  `sync_low_confidence`.
- **Never score `codec_bandwidth_ceiling` as a model defect.** API outputs are
  AAC/Opus; the 15–16 kHz cliff is the container, not the generator.

## For benchmark submissions

```bash
avqc scan --input generated_clips --out report
# submit report/files.csv + a manifest with model name, version, prompt set,
# generation date, seed policy, resolution, audio codec/bitrate
```

The leaderboard compares raw metrics (plus human scores), not the aggregate
`screening_score` alone. Include codec/bitrate and generation date with every
submission — closed APIs drift.

## Minimal manifest

```json
{
  "model": "MAGI-2",
  "version": "2026-11",
  "generated_at": "2026-12-04",
  "resolution": "1080p",
  "duration_s": 5,
  "audio_codec": "aac",
  "audio_bitrate": 128000,
  "prompt_set": "avqc-60-v0",
  "seed_policy": "no seed; one sample per prompt"
}
```
