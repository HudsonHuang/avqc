# Methodology — what AVQC measures, and when it lies

> One page per metric. The rule for this project: **a metric must state its
> failure modes before it is allowed to report a score.** Anything that cannot
> say *why* it fired is a black box and does not belong here.

Version: **v0.7** · 2026-12-09 · all analysis at the file's **native sample rate**
(no implicit resampling; explicit resampling uses librosa/soxr when requested).

> v0.7 (2026-12-09): phase-preservation gate is now a package metric
> (`measure_phase_fidelity`, thresholds sample ≤0.20 / content ≥0.30) and every
> already-evaluated product was re-audited: no product besides WavTokenizer
> changes class (`docs/phase-fidelity-audit-2026-12-09.md`).  The earlier
> 12-product table is therefore re-readable without changing any valid number.
> v0.6 (2026-12-09): phase-preservation gate — codecs that keep envelope/spectrum but not waveform phase are measured with mel/bandwidth only; waveform SNR / ICC / IPD / coherence are N/A. Detected on WavTokenizer 40 Hz.
> v0.5 (2026-12-09): scores are no longer used for cross-product comparison;
> the product table is a per-product health check (defects + applicability),
> with every defect traceable to track and value. Scores stay as a raw record.
> v0.4 (2026-12-09): stereo narrowing measured as a reference-relative quantity
> (§7.9, `side_energy_ratio_db` in the package; not a flag yet); cross-product
> summary table generator named in §0.5.
> v0.3 (2026-12-08): reference-relative flags on the pair path (§7.8);
> absolute bandwidth verdicts are replaced there by `bandwidth_pair`, and every
> scored flag now declares a scope (relative / absolute).
> v0.2 (2026-12-08): band-resolved stereo/phase metrics (§7.6),
> `stereo_decorrelated` (§7.7), mel-distance silence gate. v0.1 was 2026-12-04.

---

## 0. Output contract

Every metric returns:

```json
{
  "name": "stereo",
  "value": -33.21,
  "unit": "dB",
  "flags": ["near_dual_mono"],
  "details": {"icc": 0.999, "ild_db": 0.0, "...": "..."}
}
```

`value` is one headline number; `flags` are machine-readable verdicts;
`details` is the evidence needed to explain the verdict (per-channel numbers,
event timestamps, confidence curves). The aggregate `score` in the report is a
heuristic triage score, **not** a perceptual MOS — the benchmark leaderboard
uses the raw metrics plus human ratings, never this number alone.

---

## 0.5 Product-level aggregation (default reporting format)

Every cross-model result is reported **one row per product**, never one row per clip.

Required columns: `n`, `max`, `min`, `median`.  The same four numbers are given for
`score_audio` and, separately, for `score_av` (the AV penalty points; 0 = clean).
`median` is the 50th percentile — for an even `n` it is the mean of the two middle
values.

- **Every metric gets its own max/min/median**, not just the headline one.
- **Median is the primary statistic; the mean is not reported as the headline.**
  A single outlier moves a mean by several dB and flips rankings.
- Clip-level numbers belong in an appendix, not in the main table.
- **Cross-model comparison requires a common analysis sample rate** (or an
  explicit statement that each was measured at its native rate and the numbers
  are not directly comparable).  State the resampling ratio in the table note.
- **Sample-size rule:** `n ≤ 2` is marked as "median not meaningful"; `n < 5` is
  flagged as small.  **Never pad the sample to make a median look stable** — an
  honest small-n row is better than a made-up distribution.
- Generator: `scripts/summary_table.py` (round-trip cross-product table; every
  number recomputed from the WAVs, one command rewrites JSON + markdown) and
  `scripts/summarize_products.py` (report.json → per-product table).

## 1. Loudness / true peak / LRA

- **Integrated loudness**: ITU-R BS.1770-4. K-weighting (high-shelf + 38 Hz
  high-pass), 400 ms blocks with 75 % overlap, absolute gate −70 LUFS,
  relative gate −10 LU. **Channel powers are summed, not averaged** (two
  identical channels are +3 dB, as specified).
- **True peak**: 4× polyphase oversampling, dBTP.
- **LRA**: 3 s short-term windows, 10th–95th percentile spread.

Flags: `silent`, `very_quiet`, `too_loud`, `true_peak_over` (> −1 dBTP),
`true_peak_clipping` (> 0 dBTP).

Failure modes: BS.1770 is calibrated for programme material — a sparse clip
with a few impacts reads very quiet even when the impacts are loud; gating does
not fix that. True peak underestimates inter-sample peaks above ~20 kHz and in
heavily clipped masters. Cross-clip loudness consistency is a
**Mix & Production** concern, not a per-clip compliance test.

---

## 2. Bandwidth / spectral cliff

Definition: the **first hard spectral cliff** (≥15 dB drop over 400 Hz, landing
within ~35–60 dB of the dither floor) in [`1500 Hz`, `0.42 × fs`]. If no hard
cliff exists, the 99.9 % energy roll-off is reported instead.

Why not `peak − 40 dB`: music has a 1/f spectrum, so the peak is at 50–150 Hz
and this rule reports 1.6–8 kHz even for full-band audio. Why not
`floor + 12 dB`: lossy codecs leave a dither floor that can extend to 21 kHz
even when the codec cut at 16 kHz.

**Lossy-delivery policy** (important for API outputs):

| Detected cutoff | Codec = AAC/MP3/Opus | Codec = lossless |
|---|---|---|
| < 12 kHz hard cliff | `bandwidth_limited` (model-side) | `narrowband` / `telephone_band` / `bandwidth_limited` |
| 12 kHz – 0.45 fs | `codec_bandwidth_ceiling` (no penalty) | normal thresholds |
| no cliff | `bandwidth_unverified` (no penalty) | `bandwidth_slightly_limited` if < 20 kHz |

Failure modes: a 128 kbps AAC ceiling is **not** a model defect; without
lossless delivery the model's own bandwidth cannot be recovered. Highly tonal
material has no meaningful bandwidth.

---

## 3. Stereo width / balance

- `ILD` = 20 log10(rms_L / rms_R).
- `ICC` = zero-lag Pearson correlation of L and R.
- `width` = 20 log10(rms_side / rms_mid), side=(L−R)/2, mid=(L+R)/2.
- `dual_mono` = side energy below −60 dB relative to channels.
- `near_dual_mono` = side/mid below −20 dB **or** ICC > 0.99 and width < −20 dB.

Flags: `dual_mono`, `near_dual_mono`, `channel_imbalance` (|ILD| > 6 dB),
`anti_correlated_channels` (ICC < −0.3), `mono_source`.

Failure modes: naturally wide/decorrelated stereo has low ICC and is not a
defect — the flags are about **collapse** and **imbalance**, not narrowness.
Perfectly centred mono delivered as two identical channels is flagged on
purpose. Do not run this on ambisonic/binaural content.

---

## 4. Phase / mono compatibility / DC

- **Mono sum loss** = 10 log10(P_mono / P_ref), where
  `P_ref = (P_L + P_R) / 2`. Uncoded, fully decorrelated stereo loses ≈3 dB
  when summed (normal physics); identical channels lose 0 dB; anti-phase loses
  everything.
- **Polarity inversion** when broadband ICC < −0.3.
- **DC offset** when |mean| > 0.01.
- Per-band IPD (inter-channel phase difference) and vector strength in
  100–500 / 500–2000 / 2000–8000 Hz are reported as evidence, not thresholds.

Flags: `mono_compatibility_loss` (< −6 dB), `mono_incompatible` (< −10 dB or
−inf), `polarity_inverted`, `dc_offset`.

Failure modes: a legitimately very wide mix can lose ~3 dB in mono; we only
flag beyond 6 dB. The metric measures waveform/phase evidence, not
"phase distortion" in the abstract — without a reference there is no unique
answer. **Envelope/amplitude metrics are structurally blind to phase**; this is
why the phase block exists at all.

---

## 5. Artifacts: clipping, dropouts, hum, transients

- **Clipping**: fraction of samples at |x| ≥ 0.999, longest run, number of runs
  ≥ 3 samples. Flags `clipping` (ratio > 1e-5 or run ≥ 3).
- **Silence vs dropout**: a dropout is a **short (≤0.25 s), steep hole inside
  otherwise continuous content** (pre/post levels > −40 dBFS, minimum
  < −55 dBFS). Longer/gradual silences are reported as `silence_gaps`
  (informational only) — musical rests are not damage. This distinction came
  from real MAGI-2 outputs.
- **Hum**: 50/60 Hz peak ≥15 dB over neighbours **and** a 2× harmonic ≥8 dB.
- **Transients**: high-frequency envelope outlier rate; only flagged above
  20 events/s (dense percussion would otherwise false-positive).

Flags: `clipping`, `internal_dropout`, `leading_silence` (> 0.5 s),
`trailing_silence` (> 0.5 s), `mains_hum`, `transient_artifacts`.

---

## 6. Spectral stripe / banding

Two patterns, both reported as **warnings**:

1. **Narrowband stripes** (`spectral_stripe`): a fixed-frequency peak that is
   ≥8 dB above its local spectral neighbourhood, narrow (<400 Hz), present for
   most of the clip, and **not** a harmonic of a lower peak. Typical cause:
   electronic whine, aliasing, a stuck oscillator.
2. **HF texture descriptor** (`spectral_banding` in `details`, **never a
   flag**): reports narrowband peaks (frequency, width, excess, recurrence,
   harmonic flag), periodic 6–16 kHz envelope modulation (0.15–0.8 s), and HF
   noise flatness, then classifies the pattern as `modulated_hf_bed`,
   `narrowband_tones`, or `none` with severity `info`. A synthetic ambient pad
   can show exactly the same "periodic HF modulation" as a buzz; only
   listening can decide whether it is a stylistic bed or an artefact. Real
   example: MAGI-2's 16.9 s clip was initially read as "electric noise" and a
   human corrected it to an intentional, slightly plastic HF ambient bed — now
   treated as a **Timbre / Naturalness** descriptor, not a defect.

Failure modes: a held drone, cymbals, applause or a repeated note can trigger
the same patterns; harmonic checks only test f/2 and f/3. **Never score these
as model defects without listening.** The value is the candidate frequencies
and periods, which point a human at the right 200 ms of audio.

---

## 7. Audio-visual sync (onset × motion)

- Audio onset envelope: spectral flux at 100 Hz (log1p compression, half-wave
  rectified difference).
- Visual motion energy: mean absolute inter-frame difference of 64×64 gray
  frames, resampled to 100 Hz.
- Search lags in ±500 ms, Pearson correlation at each lag, take the peak;
  parabolic interpolation for sub-frame offset. **Positive = audio is late.**
- **Reliability gate**: confidence ≥ 0.25 **and** z-score ≥ 5 **and** both
  signals active. Below the gate the offset is *not* reported as a defect —
  only `sync_low_confidence`.

Failure modes (real, measured): cuts, whip pans, light changes and camera
motion create motion peaks with no sound; music/ambience without strong
audio-visual event correspondence produces near-zero correlation (all four
MAGI-2 demo clips were low-confidence). Quantitative screening only works for
foley/impacts/speech with clear visual events; music/ambience need DeSync
(Synchformer) or event-level/semantic methods, and **every sync number must
carry a confidence**.

---

## 7.5 Reconstruction checks (bug screening, not quality)

Used only when comparing a decode against its own input (codec/VAE round-trip).
Purpose: **catch implementation mistakes before trusting any quality number.**

- `structure`: duration / sample rate / channel count of decode vs reference.
  Any mismatch is a `*_mismatch` flag; a score is meaningless until this is 0.
- `snr`: 10·log10(Σref² / Σ(ref−rec)²) per channel, mean as headline. Negative
  values mean the decode is farther from the reference than silence would be.
- `correlation`: zero-lag Pearson r per channel.
- `mel_distance`: mean |log-mel(ref) − log-mel(rec)| in dB (64 mels, n_fft 1024,
  hop 256), computed **only over non-silent reference frames** (frames more
  than 60 dB below the loudest reference frame are masked; the excluded
  fraction is reported as `silent_frames_fraction`, and a clip that is mostly
  silent gets the `ref_mostly_silent` flag). Without the mask a digital-silence
  section dominates the number: the reference floors at −120 dB while a decode
  noise floor sits near −100 dB, which turned a 38 dB mel distance into 2.5 dB
  once masked (real MUSDB clip, 2026-12-08). Sensitive to spectral tilt and
  bandwidth loss, insensitive to small time shifts.

Failure modes: a deliberate time shift or polarity flip is reported as low SNR
and correlation but is not a reconstruction defect unless the task requires
sample alignment — check `structure` and listen before flagging. Mel distance
is not comparable across sample rates (it is computed at the native rate).
Silence masking means a clip that is mostly silent cannot be scored by mel
distance at all — read `silent_frames_fraction` before trusting the number.

These are **not** perceptual metrics and never enter the leaderboard score.

### 7.6 Band-resolved stereo and phase (ILD / IPD / mid-side / ITD)

Used for round-trip stereo evaluation; all live in `avqc/metrics/stereo.py`.

- STFT 2048 Hann hop 512 per channel. Frames within 50 dB of the loudest
  **reference** frame are kept; reference and reconstruction are scored on the
  same frames.
- `ild_per_band`: per band, `10·log10(PL/PR)` per frame; reports bias
  (`mean(rec)-mean(ref)`), MAE, per-signal frame σ and their ratio (does the
  reconstruction keep the *dynamics* of the level difference?).
- `ipd_per_band`: per band, per frame `angle(Σ L·conj(R))`, **coherence
  weighted** circular statistics: bias, MAE, circular σ and ratio, and the
  total-variation distance between the weighted IPD histograms.
- `interchannel_coherence_per_band`: mean `|L·conj(R)|/sqrt(PL·PR)` per band.
- `mid_side_snr`: SNR of `L+R` and `L-R` against their own reference, plus the
  gap; the side channel carries the stereo content.
- `itd_lag`: left/right delay from the cross-correlation peak, in µs, plus the
  reconstruction-minus-reference delta (stereo image shift).

**Failure modes.** Per-frame IPD is only meaningful where the channels are
coherent: when the mean coherence of either signal is below 0.5 the angle
fields are **NaN with `status: low_coherence`**, and a raw diagnostic is kept
separately for debugging — a plausible-looking mean angle there would be
fabricated. ITD resolution is one sample (31 µs at 32 kHz, 23 µs at 44.1 kHz)
and it measures only the *difference* between channels, not absolute arrival
time. The 8–14 kHz band is measured against a 16 kHz Nyquist for 32 kHz
material, so its high-frequency numbers are not directly comparable with
44.1 kHz material. Below ~1 kHz ITD dominates localisation and above ~1.5 kHz
ILD does, so the two cues are reported per band and grouped, never fused into a
single "phase error" number.

**Phase-preservation gate.** Waveform SNR, inter-channel coherence and IPD all
assume the decoder preserves sample-level phase.  Some tokenizers do not: at
480 bps (40 Hz, one 4096-entry codebook) the reconstruction tracks the envelope
and the magnitude spectrum but not the waveform (sample correlation ≈ 0).  On
such a product those metrics are **N/A**, not "bad values": report mel-L1,
bandwidth and dual-mono status only, and say why.

The gate is measured, not asserted: `avqc.metrics.measure_phase_fidelity(ref,
rec, sr)` aligns the decode (mono-sum cross-correlation), then computes three
per-channel correlations — waveform, frame-RMS envelope, and flattened 64-band
log-mel spectrum — and returns `preserved` / `phase_unreliable` /
`content_lost`.  Thresholds: waveform correlation ≤ **0.20** *and*
max(envelope, spectrum) ≥ **0.30** ⇒ `phase_unreliable`.  They are not tuned:
the measured separation is bimodal (waveform-keeping products 0.78–1.00, the
480 bps tokenizer 0.03–0.04, nothing in between).  Measured on the MUSDB
window, the WavTokenizer values are sample 0.04, envelope 0.62, spectrum 0.83
(median over 10 tracks) — the first ad-hoc reading (0.41 / 0.63) used a
different framing and is superseded.  All previously evaluated products were
re-audited in `docs/phase-fidelity-audit-2026-12-09.md`; only WavTokenizer
fails the gate.

### 7.7 Stereo-collapse flag (`stereo_decorrelated`, reference-based)

A mono-per-channel codec keeps the waveform and the level difference while
destroying the inter-channel relationship above a few kHz: the two decoded
channels carry the same music with unrelated high-frequency detail. The
whole-band `icc` drops only ~0.01 and does not see it, which is why this needs
its own flag. `stereo_decorrelation()` in `avqc/metrics/stereo.py`:

- estimator: time-integrated cross-spectrum per bin, `|sum_t L conj(R)| /
  sqrt(sum_t|L|^2 sum_t|R|^2)`, averaged over the band (integrating first
  keeps coherent content and suppresses frame noise);
- evaluated bands: 2-4 kHz and 4-8 kHz with reference coherence >= 0.30;
  8-14 kHz with >= 0.50 (32 kHz material is close to Nyquist there);
- flags when any evaluated band has `coh_rec / coh_ref < 0.82`, or when its
  inter-channel IPD circular-sigma ratio is > 5.0 with reference coherence
  >= 0.5.

The criterion is **relative**, never absolute: an absolute coherence floor
cannot distinguish "this clip never had a stereo image" from "the image was
destroyed", and the relative ratio is the only thing that can.

Threshold provenance (2026-12-08, 3 codecs x 10 MUSDB clips, 10 s, same
stimulus): band coherence (median ref->rec) H3 2-4 kHz 0.88->0.72, 4-8 kHz
0.82->0.42; SAO 0.88->0.87, 0.81->0.79; SA3 0.88->0.86, 0.81->0.79. At the
aggregate level a 0.85 boundary already separates them; per clip the ratios
are noisier, so the flag uses 0.82 with the coherence gate above. Measured
discrimination: H3 9/10 flagged, SAO 0/10, SA3 1/10.

Scope: **reference-based, reconstruction evaluation only.** Demo evaluation
has no reference, so the ratio cannot be computed and the flag is absent by
design — do not read its absence as "passed". Known limitations: the
calibration set is small (30 clips, 3 codecs), 32 kHz material has little
headroom above 8 kHz, and a clip whose reference has essentially no stereo
image cannot be evaluated at all (no evidence either way).

### 7.8 Reference-relative flags (pair path)

**Principle: any flag that can be computed against a reference must be judged
relative to that reference; absolute criteria belong to the reference-free demo
path.** Without this a decode can be judged *more leniently than its own
reference*. That happened at 48 kHz: the reference was `bandwidth_limited`
(-10), the decode `bandwidth_slightly_limited` (-3), so the decode scored 96
against a reference at 90 — physically impossible, since a decoder cannot add
bandwidth the source did not have. The flags were measuring signal shape
(natural roll-off vs hard cliff), not bandwidth.

Bandwidth is the one metric whose ceiling is bounded by the reference, so on
the pair path it is now relative:

- `bandwidth_pair` compares the 99.9% roll-off of decode vs reference, using
  the **same estimator on both** (never cliff-vs-rolloff);
- relative flags: `bandwidth_loss` (ratio < 0.90, 10 points) and
  `bandwidth_loss_severe` (ratio < 0.75, 20 points);
- **severity floor**: the emitted verdict is the most severe of the reference's
  own absolute bandwidth flag, the decode's absolute flag, and the relative
  loss — a reconstruction is never judged more leniently than its reference;
- the absolute bandwidth family (`PAIR_REPLACED_FLAGS`) is removed from the
  **pair** score and replaced by `bandwidth_pair`; the single-file score keeps
  the absolute verdicts. `analyze_pair(ref, ref)` is an identity:
  `score_audio_pair == score_audio` and no relative flag fires (asserted).

Measured (2026-12-08, four round-trip sets, 10 clips each): H3 / SAO / SA3 pair
medians unchanged (74 / 85 / 85); Encodec 48k pair median **96 -> 85**
(min 80, max 90), i.e. no longer above its own reference. Identity and the
"never more lenient" rule are covered by
`tests/test_pair_bandwidth.py`.

**Flag inventory.** Every scored flag declares its scope in
`avqc/flags.py::FLAG_SCOPE` (checked by `tests/test_flag_reachability.py`):

| scope | flags | why it is valid |
|---|---|---|
| relative (pair only) | `stereo_decorrelated`, `bandwidth_loss`, `bandwidth_loss_severe` | need a reference; meaningless on demo clips |
| absolute | loudness (`silent`, `very_quiet`, `too_loud`, `true_peak_*`), artifacts (`clipping`, `internal_dropout`, `mains_hum`, `transient_artifacts`, `spectral_stripe`, `dc_offset`, leading/trailing silence), stereo/phase (`dual_mono`, `near_dual_mono`, `mono_source`, `channel_imbalance`, `anti_correlated_channels`, `polarity_inverted`, `mono_incompatible`, `mono_compatibility_loss`), capacity (`audio_missing`, `decode_error`, `no_video`, `sync_*`) | these describe physical properties of the delivered file; a reference does not change whether it clips, drops out, hums or is silent |
| absolute, replaced on pair | bandwidth family (`bandwidth_limited`, `bandwidth_slightly_limited`, `narrowband`, `telephone_band`, `no_spectral_content`, `codec_bandwidth_ceiling`, `bandwidth_unverified`) | reference bounds the achievable bandwidth, so the absolute verdict is replaced by `bandwidth_pair` on the pair path |

Known limitation: `bandwidth_loss` thresholds (0.90 / 0.75) are a first
calibration on four sets of 10 clips; the ratio distribution there is 0.86-1.01
with medians 0.93-0.97, so the flag only fires on a >10% band loss and should be
re-calibrated when more codecs are added.

### Scoring split and a known AV blind spot

The screening score is reported as **two separate audio scores** plus AV
penalty points.  They belong to different analysis paths and must never be
mixed in one column:

| field | produced by | flag set | used by |
|---|---|---|---|
| `score_audio` | `analyze_file()` (single file) | reference-free audio flags only | demo / leaderboard evaluation |
| `score_audio_pair` | `analyze_pair(ref, rec)` | file flags **plus** reference-based flags (`stereo_decorrelated`) | VAE round-trip / reconstruction evaluation |
| `score_av` | both | AV penalty points (0 = no AV defect) | both |

`analyze_pair` first runs the single-file analysis on the reconstruction, then
adds the comparison metrics and calls `apply_scores` once with the reference
flags; `score_audio` in a pair report is therefore identical to what the same
file would score on the demo path.  `score` remains the total screening score
of the flags applied on that path.

Only `sync_offset_severe` (15), `sync_offset_large` (8),
`sync_low_confidence` (0) and `no_video` (0) belong to the AV side.

**Scores are not used for cross-product comparison.** `score_audio` /
`score_audio_pair` remain in the report JSON as a machine-readable record, but
the product table and the ranking use only the discriminative metrics
(mel-L1, side SNR, band-resolved coherence / IPD, mid-side gap, defect mode).
Two reasons: the score does not separate these systems (five products span
64-97 and its ordering contradicts the discriminative metrics), and the
15-point `stereo_decorrelated` weight below is not listening-calibrated, so a
score ranking would let an uncalibrated weight decide the result. The current
format is a per-product health check (`docs/summary-table-2026-12-09.md`).

**Weight note (read before quoting any score):** `stereo_decorrelated` costs
15 points, the same tier as `telephone_band`, as a **starting point only — it
is not calibrated against listening tests**.  At this weight H3's median pair
score drops from 86.5 to about 71.5, i.e. the weight alone decides the bottom
of the table.  Until human listening data exists, the **trigger count is the
primary signal** and the pair score is a secondary, uncalibrated reference.

**Current limitation:** `sync_low_confidence` weighs 0 and AI-generated clips
rarely clear the confidence gate, so `score_av` is 0 for essentially every
generative-model clip.  **待换模型**：同步估计器会替换，本阶段不在这里花力气，
也不调权重（调权重只会惩罚测不出来的片段）。

### 7.9 Stereo narrowing — measured, not yet a flag

`avqc.metrics.stereo.side_energy_ratio(ref, rec)` reports the side-signal energy
change from reference to decode (dB), the reference's own side content
(`side_content_db`, side vs mid) and the side correlation.  It exists because
the second stereo defect seen in round-trip evaluation is the **opposite** of
decorrelation: the image is squeezed — side energy down — while the channels
stay coherent.

- Reference-relative by construction, so **pair path only**; a demo clip has no
  reference side signal to compare against.
- `status` removes the two cases where a ratio would be a fake number:
  `no_side_content` (the reference is near dual mono; side energy < -60 dB re
  mid) and `side_removed` (the decode has no side signal at all).  Both return
  `None` instead of `-inf` or a noise-floor ratio.
- Confound, measured on 40 pairs (H3 / SAO / SA3 / Encodec,
  `data/fullmetrics/side_gap_analysis.json`): corr(side energy ratio, side
  content) = **+0.04**, while corr(mid-side gap, side content) = **-0.74**.
  The raw gap therefore cannot be compared across tracks; the energy ratio can.
- Observed medians: Encodec 48k **-0.94 dB** (min -3.35, 5/10 below -1 dB);
  H3 +0.52, SAO +0.34, SA3 -0.06 dB.  SA3's closest clip is -0.92 dB — only
  0.08 dB of margin, on a single narrowing codec.
- **Deliberately not a flag yet**: one narrowing codec is not a calibration set
  and the margin is thin.  A future `stereo_narrowed` would need the form
  `side_energy_ratio_db < -1.0` **and** `side_corr >= 0.6` (to exclude
  decorrelation), with an explicitly uncalibrated weight.  Decision memo:
  `docs/stereo-narrowing-analysis-2026-12-08.md`.

## 8. What is intentionally missing in v0.1

- No perceptual MOS model (DNSMOS/UTMOS are speech-domain; AudioBox/MuQ-Eval
  are optional benchmark-layer add-ons, not core QC).
- No lip-sync (SyncNet) yet — planned as an optional T1 metric for speech
  subsets.
- No spatial-audio direction/DOA analysis — needs known source geometry or a
  reference; planned for the stereo benchmark track.
- No distribution metrics (FAD/KAD): they need reference sets and are not
  per-clip screening tools.
