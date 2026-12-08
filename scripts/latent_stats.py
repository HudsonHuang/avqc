"""Encode MUSDB clips with the H3 audio VAE and dump latent-geometry stats.

The statistics themselves live in ``avqc.metrics.latent`` (single source of
truth); this script only runs the encoder and arranges the output.  It is
resumable: per-clip latents are cached as ``.npy`` under ``--latents``, so
re-running with ``--stats-only`` recomputes the JSON without the model.

    python scripts/latent_stats.py                 # encode (cached) + stats
    python scripts/latent_stats.py --stats-only    # stats from cached npy
    python scripts/latent_stats.py --force         # re-encode everything

Output: ``docs/latent-stats-<date>.json`` -- the hand-off file for the latent
geometry question (spherical / equimodular vs anisotropic Gaussian).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models"))

from avqc.metrics.latent import (  # noqa: E402
    LATENT_STATS_SCHEMA,
    latent_geometry,
    pooled_geometry,
    zscore_channels,
)

DEFINITIONS = {
    "frame_vector": "z[:, t] of a [C, T] latent matrix; C = latent channels, T = frames",
    "frame_rate": "sample_rate / hop_length; one frame per hop",
    "l2_norm": "||z[:, t]||_2 over frames; cv = std/mean",
    "sphericity_ratio": "observed norm cv / norm cv implied by the fitted covariance "
    "(sqrt(sum lam^2)/(sqrt2*sum lam)); < 1 = more constant than a Gaussian, ~1 = Gaussian",
    "covariance": "Sigma = Zc @ Zc.T / T with Zc = z - mean(z, axis=1) (mean removed over time)",
    "participation_ratio": "(sum lam)^2 / sum lam^2; = C isotropic, = 1 rank-1",
    "effective_rank": "exp(-sum p log p), p = lam / sum lam",
    "condition_number": "lam_max / lam_min of Sigma; large = thin ellipsoid",
    "eigenvalue_spectrum": "lam / sum lam, descending",
    "temporal_psd": "mean |rfft(zc)|^2 over channels, share per band (cycles per frame)",
    "normalized": "(z - latents_mean) / latents_std per channel, constants from the checkpoint config",
}


def md5_of(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_channel(model, audio: np.ndarray) -> np.ndarray:
    """One 32 kHz mono segment -> [C, T] latent (encoder -> attn_proj -> mean_proj)."""
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None, None, :]
    with torch.no_grad():
        h = model.encoder(x)
        if getattr(model, "attn_proj", False):
            h = model.pre_block(h.transpose(1, 2)).transpose(1, 2)
        z = model.mean_proj(h)
    return z.numpy()[0].astype(np.float32)


def load_segment(path: str, seconds: float, start_frac: float, target_sr: int) -> np.ndarray:
    """Read mixture, take one segment, resample each channel (no downmix)."""
    audio, sr = sf.read(path, always_2d=True)
    start = int(start_frac * len(audio))
    segment = audio[start : start + int(seconds * sr)]
    if segment.shape[0] < int(seconds * 0.5 * sr):
        raise ValueError(f"segment too short in {path}")
    if sr != target_sr:
        segment = np.stack(
            [resample_poly(segment[:, c], target_sr, sr) for c in range(segment.shape[1])], axis=1
        )
    return segment


def summarize(rows, key):
    values = [r[key] for r in rows if r[key] == r[key]]  # drop NaN
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def hop_from_metadata(model_dir: str, config: dict) -> int:
    """hop = prod(encoder_rates), read from the checkpoint bundle's metadata.

    Deterministic, so ``--stats-only`` never needs to load torch.  The model
    object is still cross-checked against it when it is loaded.
    """
    meta_rel = config.get("source_metadata_path")
    if not meta_rel:
        return 0
    with open(os.path.join(model_dir, meta_rel), "r", encoding="utf-8") as f:
        meta = json.load(f)
    rates = meta.get("metadata", {}).get("kwargs", {}).get("encoder_rates")
    return int(np.prod(rates)) if rates else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(ROOT, "models/h3vae2"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--latents", default=os.path.join(ROOT, "data/latents_h3"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/latent-stats-2026-12-08.json"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.2, help="segment start as a fraction of the track")
    ap.add_argument("--force", action="store_true", help="ignore cached latents")
    ap.add_argument("--stats-only", action="store_true", help="do not load the model; use cached npy")
    ap.add_argument("--no-hash", action="store_true", help="skip the checkpoint md5")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    with open(os.path.join(args.model, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    latents_mean = np.asarray(config["latents_mean"], dtype=np.float64)
    latents_std = np.asarray(config["latents_std"], dtype=np.float64)

    os.makedirs(args.latents, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model = None
    sample_rate = config["sample_rate"]
    hop_length = hop_from_metadata(args.model, config)
    if not args.stats_only:
        from h3vae2.minimax_h3_audio_vae import MiniMaxH3AudioVAE

        t0 = time.time()
        vae = MiniMaxH3AudioVAE.from_pretrained(args.model)
        model = vae.model
        # DacAudioVAE sets hop_length = prod(encoder_rates); the Encoder itself
        # does not expose it, and np.prod([]) == 1 is a silent trap.
        model_hop = int(getattr(model, "hop_length", 0) or 0)
        if model_hop != hop_length:
            raise SystemExit(
                f"hop mismatch: metadata says {hop_length}, model says {model_hop}; refusing to guess"
            )
        print(f"loaded model in {time.time() - t0:.1f}s hop={hop_length}", flush=True)
    if hop_length <= 1:
        raise SystemExit("could not determine hop_length; rerun without --stats-only")

    latents = {}
    for track in tracks:
        for ch, tag in ((0, "L"), (1, "R")):
            key = (track, tag)
            cache = os.path.join(args.latents, f"{track.replace('/', '_')}__{tag}.npy")
            if os.path.exists(cache) and not args.force:
                latents[key] = np.load(cache)
                continue
            if args.stats_only:
                raise SystemExit(f"missing cached latent {cache}; rerun without --stats-only")
            mix = os.path.join(ROOT, "data/musdb10", track, "mixture.wav")
            segment = load_segment(mix, args.seconds, args.start, sample_rate)
            t1 = time.time()
            z = encode_channel(model, segment[:, ch])
            np.save(cache, z)
            latents[key] = z
            print(f"encoded {track} {tag} -> {z.shape} in {time.time() - t1:.1f}s", flush=True)

    frame_rate = sample_rate / hop_length if hop_length else None
    if frame_rate is None:
        raise SystemExit("no hop_length available; rerun without --stats-only to regenerate latents")

    per_sequence = []
    for (track, tag), z in latents.items():
        raw = latent_geometry(z, frame_rate_hz=frame_rate)
        norm = latent_geometry(zscore_channels(z, latents_mean, latents_std), frame_rate_hz=frame_rate)
        per_sequence.append(
            {"track": track, "channel": tag, "frames": raw["frames"], "raw": raw, "normalized": norm}
        )

    pooled_raw = pooled_geometry(latents.values(), frame_rate_hz=frame_rate)
    pooled_norm = pooled_geometry(
        [zscore_channels(z, latents_mean, latents_std) for z in latents.values()],
        frame_rate_hz=frame_rate,
    )

    # Reference points so the numbers can be read without a scoreboard:
    # an isotropic C-dim Gaussian of the same length has these statistics.
    channels = int(config["latent_channels"])
    isotropic_reference = {
        "norm_cv_expected": float(1.0 / np.sqrt(2.0 * channels)),
        "participation_ratio_expected": channels,
        "sphericity_ratio_expected": 1.0,
        "condition_number_expected": "~1 in the limit of infinite frames; ~2-5 with T=400, C=32",
        "reading": "sphericity_ratio < 1 means the radii are more constant than a Gaussian with the "
        "same covariance; PR/C is the share of dimensions that carry variance",
    }
    empirical_std = np.mean([z.std(axis=1) for z in latents.values()], axis=0)
    std_ratio = empirical_std / latents_std
    std_ratio_block = {
        "per_channel": [float(v) for v in std_ratio],
        "min": float(std_ratio.min()),
        "median": float(np.median(std_ratio)),
        "max": float(std_ratio.max()),
        "reading": "empirical per-channel std / checkpoint latents_std; ~1 means this data is in the "
        "distribution the checkpoint constants were fit on",
    }

    def summary_block(which: str) -> dict:
        rows = [r[which] for r in per_sequence]
        return {
            "n_sequences": len(rows),
            "participation_ratio": summarize(rows, "participation_ratio"),
            "condition_number": summarize(rows, "condition_number"),
            "effective_rank": summarize(rows, "effective_rank"),
            "norm_cv": summarize([r["l2_norm"] for r in rows], "cv"),
            "sphericity_ratio": summarize([r["sphericity"] for r in rows], "ratio"),
            "top1_eigen_share": summarize([r["eigenvalue_share_top"] for r in rows], "top1"),
        }

    ckpt = os.path.join(args.model, config["source_safetensors_path"])
    doc = {
        "schema": LATENT_STATS_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": (
            "Latent geometry for deciding between a spherical/equimodular latent "
            "assumption and an anisotropic-Gaussian one. Report numbers, not verdicts."
        ),
        "encoder": {
            "name": "MiniMax H3 AudioVAE (checkpoint only; DAC-lineage encoder + BigVGAN decoder)",
            "checkpoint_dir": os.path.relpath(args.model, ROOT),
            "loaded_file": config["source_safetensors_path"],
            "checkpoint_bytes": os.path.getsize(ckpt),
            "checkpoint_md5": None if args.no_hash else md5_of(ckpt),
            "sample_rate": sample_rate,
            "hop_length": hop_length,
            "frame_rate_hz": frame_rate,
            "latent_channels": int(config["latent_channels"]),
            "latent_dim": int(getattr(model, "latent_dim", 0)) if model is not None else None,
            "attn_proj": bool(getattr(model, "attn_proj", None)) if model is not None else None,
            "latents_std_ratio": std_ratio_block,
        },
        "data": {
            "bench": "MUSDB18-HQ 10-track subset (ModelScope mirror danjacobellis/musdb18HQ)",
            "track_count": len(tracks),
            "tracks": [t.replace("/", "_") for t in tracks],
            "segment": f"{args.seconds:g} s starting at {args.start:.0%} of each track",
            "source": "mixture.wav only",
            "channels": "left and right encoded independently (no downmix)",
            "analysis_rate_hz": sample_rate,
            "note": "n counts sequences (tracks x 2 channels); the two channels of a track are not independent",
        },
        "definitions": DEFINITIONS,
        "isotropic_reference": isotropic_reference,
        "summary": {"raw": summary_block("raw"), "normalized": summary_block("normalized")},
        "pooled": {"raw": pooled_raw, "normalized": pooled_norm},
        "per_sequence": per_sequence,
        "notes": [
            "10 tracks x 10 s x 2 channels = 20 sequences from one dataset; not a full evaluation.",
            "Normalized stats use the checkpoint's latents_mean/latents_std (per channel), which is the "
            "distribution a diffusion model would actually see. Raw stats describe the encoder output.",
            "L/R are encoded independently, so this file says nothing about cross-channel (spatial) structure.",
            "Sampling bias: a per-sequence covariance is estimated from 400 frames for C=32 channels. "
            "Eigenvalue sampling noise inflates condition_number and deflates sphericity_ratio per sequence. "
            "Quote the pooled figure (8000 frames) for a distribution-level claim; per-sequence "
            "min/median/max show spread across clips, not independent estimates of the same quantity.",
            "SAO 1.0 VAE latent stats are still missing: its checkpoint was deleted under resource "
            "discipline; re-download is documented in docs/roundtrip-h3-vs-sao-2026-12-08.md §6.",
        ],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(args.out, ROOT)}", flush=True)
    for which in ("raw", "normalized"):
        s = doc["summary"][which]
        print(
            which,
            "PR median %.2f [%.2f, %.2f]" % (
                s["participation_ratio"]["median"],
                s["participation_ratio"]["min"],
                s["participation_ratio"]["max"],
            ),
            "kappa median %.3g" % s["condition_number"]["median"],
            "normCV median %.3g" % s["norm_cv"]["median"],
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
