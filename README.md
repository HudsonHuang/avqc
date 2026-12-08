# AVQC — audio-video quality control

**Audio-first, interpretable, token-free screening for audio-visual media.**
AVQC measures what perceptual metrics miss: sync offset with a confidence, fake
stereo, phase/mono compatibility, codec bandwidth, clipping, dropouts,
loudness, spectral stripes. Every number comes with an explanation and a
documented failure mode.

This repository is the measurement substrate for an **audio-video generation
benchmark focused on audio quality + audio-visual coupling**, not another
visual-quality leaderboard. It is also packaged as an agent skill
([`skill/SKILL.md`](skill/SKILL.md)).

> **Agent handoff / current state:** [`README2.md`](README2.md) — read that
> first if you are taking over this workspace.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/avqc scan --input path/to/clips --out report
open report/index.html
```

`avqc scan` accepts files, globs or directories and writes:

- `report.json` — full metrics with per-metric details and flags
- `files.csv` — one row per clip (submission / leaderboard format)
- `index.html` — self-contained, human-readable report

Requirements: Python ≥ 3.9, `numpy`, `scipy`, `ffmpeg` on `PATH`.
No GPU, no pretrained models, no network at scan time. Optional:
`pip install -e ".[gpu]"` for torch (CUDA/MPS) on large batches;
`.[resample]` for librosa (explicit resampling only).

```bash
# keep native sample rate by default (no implicit resampling)
avqc scan --input dir --workers 4
# GPU-accelerated matrix ops for a large batch
avqc scan --input dir --workers 8 --backend torch --device cuda
```

## What it measures (v0.1)

| Metric | What it catches | Unit |
|---|---|---|
| `loudness` | integrated LUFS, true peak, LRA | LUFS / dBTP |
| `bandwidth` | hard spectral cliff vs codec ceiling vs real band-limiting | Hz |
| `stereo` | dual mono / near-dual-mono, ILD, ICC, stereo width | dB |
| `phase` | polarity inversion, mono-fold-down loss, DC offset | dB |
| `artifacts` | clipping runs, dropouts vs silence gaps, mains hum, transients | events |
| `spectral` | HF texture descriptors: narrowband tones / modulated HF bed (info, not a defect) | Hz / s |
| `sync` | audio onset vs visual motion cross-correlation, **offset + confidence** | ms |

Every metric returns `flags` (machine-readable verdicts) and `details` (the
evidence: per-channel numbers, event timestamps, confidence curves). A metric
must be able to say *why* it fired — a lone MOS number is not an acceptable
output.

## Design rules

1. **Token-free acoustic path.** No LLM, no network, no pretrained model in the
   scan loop. Agents should spend tokens interpreting the report, not
   computing it.
2. **Native sample rate.** Metrics run at the file's own rate; there is no
   implicit resample. Explicit resampling goes through librosa (soxr) and must
   be asked for.
3. **CPU-first, GPU-optional.** `numpy/scipy` is the reference path; torch
   (CUDA/MPS) accelerates STFT/PSD for large-scale filtering.
4. **Lossy-delivery aware.** API outputs are AAC/Opus; a 15–16 kHz spectral
   cliff is the container, not the model. Codec-bitrate metadata separates
   `codec_bandwidth_ceiling` from `bandwidth_limited`.
5. **Confidence before conclusions.** A sync offset is only reported when the
   correlation passes a confidence gate; low-confidence estimates are flagged,
   never turned into defect labels.
6. **Documented failure modes.** [`docs/methodology.md`](docs/methodology.md)
   states the conditions under which every metric lies; the MAGI-2 audit is a
   worked example of metrics failing on real content and being fixed.

## Repository layout

```
avqc/                 measurement library (io, backend, metrics, pipeline, report, cli)
skill/SKILL.md        agent skill: install once, evaluate any clip/dataset
scripts/              demo fixture generator, forensic audit plots
examples/sample/      synthetic clips with known labels (generated)
examples/magi2/       4 MAGI-2 demo clips (local audit only, not redistributed)
docs/                 proposal, methodology, audit report, figures
research/             verified prior-work notes (benchmarks, metrics, models)
tests/                synthetic-signal unit tests
```

## Demo with known ground truth

```bash
.venv/bin/python scripts/make_demo_media.py --out examples/sample
.venv/bin/avqc scan --input examples/sample --out report
```

Seven clips: clean, near-dual-mono, 7.5 kHz band-limited, clipped, 250 ms late
audio, polarity-inverted, dropout. `labels.json` lists the expected flags.

## Real-clip audit

[`docs/magi2-sample-audit.md`](docs/magi2-sample-audit.md) runs four MAGI-2
demo clips through the tool and records what the metrics found — including the
places where the metrics themselves were wrong (AAC codec ceiling mistaken for
model band-limiting, musical rests mistaken for dropouts, low-confidence sync).
This is the project's quality bar: measure, then audit the measurement.

## Status

- v0.1 metric library: implemented, 223 unit tests passing.
- VAE round-trip (H3 AudioVAE vs SAO 1.0, common 32 kHz analysis rate):
  [`docs/roundtrip-h3-vs-sao-2026-12-08.md`](docs/roundtrip-h3-vs-sao-2026-12-08.md).
- Latent geometry hand-off, cross-VAE (H3 / SAO 1.0 / SA3 SAME): L2 norms,
  participation ratio, κ(Σ), spectra, top-k variance, with an isotropic-null
  sampling reference and a cross-check against the reference implementation: [`docs/latent-stats-2026-12-08.json`](docs/latent-stats-2026-12-08.json),
  summary in [`docs/latent-stats-2026-12-08.md`](docs/latent-stats-2026-12-08.md),
  produced by `scripts/latent_stats.py` and checked by
  `scripts/verify_latent_stats.py`.
- Full AVQC screening metrics on reconstructed audio (loudness / bandwidth /
  stereo / phase / artifacts / score_audio) for three VAE/codec round-trips,
  per encoder and per analysis rate:
  [`docs/full-metrics-2026-12-08.md`](docs/full-metrics-2026-12-08.md).
- Band-resolved stereo/phase evaluation (ILD / IPD / mid-side SNR / ITD) for
  the three VAE round-trips, the ITD-vs-ILD split from duplex theory, and a
  reference-based `stereo_decorrelated` flag that catches stereo collapse
  (H3 9/10, SAO 0/10, SA3 1/10), scored through a separate pair path
  (`analyze_pair` → `score_audio_pair`):
  [`docs/stereo-itd-ild-2026-12-08.md`](docs/stereo-itd-ild-2026-12-08.md).
- HunyuanVideo-Foley DAC-VAE round-trip (5th encoder, first generative video
  model): mono codec (io_channels=1 from the weights), measured 128d x 50 Hz
  (hop 960, not the 512/93.75 guess), delivered as dual-mono; per-channel
  diagnostic reproduces the H3 decorrelation mechanism (8/10):
  [`docs/hunyuan-foley-vae-2026-12-08.md`](docs/hunyuan-foley-vae-2026-12-08.md).
- Pair-path bandwidth is now reference-relative (`bandwidth_pair`, severity floor
  from the reference) so a decode can never outscore its own reference; every
  scored flag declares a relative/absolute scope (methodology **v0.3**, §7.8).
- Stereo defect modes: decorrelation (`stereo_decorrelated`) vs narrowing
  (side-energy candidate, **not** a flag yet):
  [`docs/stereo-narrowing-analysis-2026-12-08.md`](docs/stereo-narrowing-analysis-2026-12-08.md).
- Encodec 48k round-trip: 48 kHz analysis-rate smoke test, non-generative codec
  baseline, and the stereo-collapse control (joint stereo, flag silent; the
  codec narrows the image instead of decorrelating):
  [`docs/encodec48k-2026-12-08.md`](docs/encodec48k-2026-12-08.md).
- VAE candidate survey, zero-download (repo/config/safetensors-header only):
  [`docs/vae-candidates-2026-12-08.md`](docs/vae-candidates-2026-12-08.md),
  with the Range header probe in `scripts/probe_safetensors.py`.
- Demo-product evaluation (9 public clips, product-level n/max/min/median):
  [`docs/demo-eval-2026-12-08.md`](docs/demo-eval-2026-12-08.md).
- Real-clip audit: done for four MAGI-2 samples.
- Agent skill: `skill/SKILL.md` (v0.1).
- Model benchmark (60 prompts × 6 systems): protocol in
  [`docs/proposal-v0.md`](docs/proposal-v0.md), not yet run — waiting on API
  accounts and human-eval capacity.

## License

Apache-2.0. Sample media in `examples/magi2/` is third-party demo content and
is not redistributed in releases.

## 资源纪律（2026-12-08 起）

- **checkpoint 用完即删**：模型权重不常驻本地，需要时从 ModelScope 重下（见各结果文档的「复现」节）。
- **下模型前先看磁盘**：可用空间低于 5 GiB 时，先清理再下载。
- 可删的：模型权重、HF/pip 缓存；**不可删**：评测输入（`data/musdb10/`）、结果 JSON 与文档。
