"""Cross-model latent-geometry report for acoustic audio VAEs.

One vector per latent frame, frames pooled across clips, then the statistics
the researcher needs to choose between a spherical and an anisotropic-Gaussian
latent assumption.  The protocol mirrors ``/Users/juju/Documents/olivia/
h3_latent_spectrum.py`` and ``sao_latent_spectrum.py`` exactly (same 10 MUSDB
clips, same 10 s at 20% offset, same PR / kappa / spectral-entropy / top-k
definitions, sample covariance with ddof=1), so the two Bots' numbers can be
diffed.  ``cross_check`` in the output does that diff automatically.

    python scripts/latent_stats.py                 # encode (cached) + report
    python scripts/latent_stats.py --stats-only     # report from cached npy
    python scripts/latent_stats.py --encoder h3_audiovae --force

Latents are cached per clip as ``.npy`` so ``--stats-only`` never loads a
model.  Checkpoints are NOT kept around: re-download commands live in
docs/roundtrip-h3-vs-sao-2026-12-08.md §6.

Output: docs/latent-stats-2026-12-08.json (schema 2, one entry per VAE).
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

from avqc.metrics.latent import LATENT_STATS_SCHEMA, latent_geometry  # noqa: E402

SECONDS = 10.0
START_FRAC = 0.2
CHECKPOINTS = json.load(open(os.path.join(ROOT, "models/checkpoints.json"), encoding="utf-8"))
DD0F = 1  # sample covariance, to match the reference implementation

ENCODERS = {
    "h3_audiovae": {
        "name": "MiniMax H3 AudioVAE",
        "kind": "h3",
        "checkpoint_dir": "models/h3vae2",
        "checkpoint_file": "model.safetensors",
        "cache_dir": "data/latents_h3",
        "native_sample_rate": 32000,
        "hop_length": 800,
        "latent_dim": 32,
        "channel_mode": "mono_per_channel",
        "sampling": "10 MUSDB tracks x 10 s (20% offset); left/right encoded independently "
        "-> 400 frames per channel per track = 8000 vectors",
    },
    "sa3_same": {
        "name": "Stable Audio 3 SAME codec (medium)",
        "kind": "sa3",
        "checkpoint_dir": "data/sa3",
        "checkpoint_file": "same_codec.safetensors",
        "cache_dir": "data/latents_sa3",
        "native_sample_rate": 44100,
        "hop_length": 4096,
        "latent_dim": 256,
        "channel_mode": "stereo",
        "sampling": "10 MUSDB tracks x 10 s (20% offset); stereo codec -> 108 frames per track "
        "= 1080 vectors",
    },
    "sao_1_0_vae": {
        "name": "Stable Audio Open 1.0 VAE",
        "kind": "sao",
        "checkpoint_dir": "models/sao",
        "checkpoint_file": "model.safetensors",
        "cache_dir": "data/latents_sao",
        "native_sample_rate": 44100,
        "hop_length": 2048,
        "latent_dim": 64,
        "channel_mode": "stereo",
        "sampling": "10 MUSDB tracks x 10 s (20% offset); the VAE is stereo -> "
        "215 frames per track = 2150 vectors",
    },
}

#: models that were checked but cannot be measured; kept in the report so the
#: gap is visible instead of silently missing.
UNAVAILABLE = {
    "step_audio_tokenizer": {
        "name": "Step-Audio 2 speech tokenizer",
        "status": "unavailable",
        "reason": "pure encoder: outputs discrete token indices, no decoder released -> "
        "no continuous latent trajectory to measure (see roundtrip doc §3)",
    },
}

REFERENCE = {
    "h3_audiovae": {
        "implementation": "/Users/juju/Documents/olivia/h3_latent_spectrum.py",
        "result": "/Users/juju/Documents/olivia/h3_latent_spectrum.json",
    },
    "sao_1_0_vae": {
        "implementation": "/Users/juju/Documents/olivia/sao_latent_spectrum.py",
        "result": "/Users/juju/Documents/olivia/sao_latent_spectrum.json",
    },
}


# --------------------------------------------------------------------------
# encoders
# --------------------------------------------------------------------------
def load_encoder(spec: dict):
    if spec["kind"] == "h3":
        from h3vae2.minimax_h3_audio_vae import MiniMaxH3AudioVAE

        return MiniMaxH3AudioVAE.from_pretrained(os.path.join(ROOT, spec["checkpoint_dir"])).model
    if spec["kind"] == "sa3":
        sys.path.insert(0, os.path.join(ROOT, "vendor/sa3"))
        from safetensors.torch import load_file
        from stable_audio_3.models.autoencoders import AudioAutoencoder, SAMEDecoder, SAMEEncoder
        from stable_audio_3.models.bottleneck import SoftNormBottleneck
        from stable_audio_3.models.pretransforms import PatchedPretransform

        with open(os.path.join(ROOT, "vendor/sa3/sa3_model_config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        ae = cfg["model"]["pretransform"]["config"]
        model = AudioAutoencoder(
            SAMEEncoder(**ae["encoder"]["config"]),
            SAMEDecoder(**ae["decoder"]["config"]),
            io_channels=ae.get("io_channels"),
            latent_dim=ae.get("latent_dim"),
            downsampling_ratio=ae.get("downsampling_ratio"),
            sample_rate=cfg.get("sample_rate"),
            bottleneck=SoftNormBottleneck(**ae["bottleneck"]["config"]),
            pretransform=PatchedPretransform(**ae["pretransform"]["config"]),
            in_channels=ae.get("in_channels"),
            out_channels=ae.get("out_channels"),
            soft_clip=ae["decoder"].get("soft_clip", False),
        ).eval()
        state = {
            k[len("pretransform.model."):]: v
            for k, v in load_file(
                os.path.join(ROOT, spec["checkpoint_dir"], spec["checkpoint_file"])
            ).items()
        }
        model.load_state_dict(state, strict=True)
        return model
    if spec["kind"] == "sao":
        from safetensors.torch import load_file
        from stable_audio_tools.models.autoencoders import create_autoencoder_from_config

        cfg_path = os.path.join(ROOT, spec["checkpoint_dir"], "model_config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        pt = cfg["model"]["pretransform"]
        ae = create_autoencoder_from_config({"model": pt["config"], "sample_rate": cfg["sample_rate"]})
        state = load_file(os.path.join(ROOT, spec["checkpoint_dir"], spec["checkpoint_file"]))
        sub = {
            k[len("pretransform.model.") :]: v
            for k, v in state.items()
            if k.startswith("pretransform.model.")
        }
        ae.load_state_dict(sub, strict=True)
        return ae.eval()
    raise ValueError(f"unknown encoder kind {spec['kind']}")


def encode_track(spec: dict, model, track: str) -> dict:
    mix = os.path.join(ROOT, "data/musdb10", track, "mixture.wav")
    audio, sr = sf.read(mix, always_2d=True)
    start = int(START_FRAC * len(audio))
    seg = audio[start : start + int(SECONDS * sr)]
    if seg.shape[0] < int(SECONDS * 0.5 * sr):
        raise ValueError(f"segment too short in {mix}")

    if spec["kind"] == "h3":
        sr32 = spec["native_sample_rate"]
        x32 = np.stack(
            [resample_poly(seg[:, c], sr32, sr) for c in range(seg.shape[1])], axis=1
        ).astype(np.float32)
        out = {}
        for c, tag in ((0, "L"), (1, "R")):
            x = torch.from_numpy(x32[:, c][None, None, :])
            with torch.no_grad():
                h = model.encoder(x)
                if getattr(model, "attn_proj", False):
                    h = model.pre_block(h.transpose(1, 2)).transpose(1, 2)
                z = model.mean_proj(h)
            out[tag] = z[0].numpy()
        return out

    with torch.no_grad():
        z = model.encode(torch.from_numpy(seg.T.astype(np.float32))[None])
    return {"stereo": z[0].numpy()}


def load_or_encode(spec: dict, model, tracks, force: bool, stats_only: bool) -> list:
    os.makedirs(os.path.join(ROOT, spec["cache_dir"]), exist_ok=True)
    clips = []
    for track in tracks:
        for tag in ("L", "R") if spec["channel_mode"] == "mono_per_channel" else ("stereo",):
            cache = os.path.join(
                ROOT, spec["cache_dir"], f"{track.replace('/', '_')}__{tag}.npy"
            )
            if os.path.exists(cache) and not force:
                z = np.load(cache)
            elif stats_only:
                raise SystemExit(f"missing cached latent {cache}; rerun without --stats-only")
            else:
                t0 = time.time()
                encoded = encode_track(spec, model, track)
                z = encoded[tag]
                np.save(cache, z)
                print(f"  encoded {track} [{tag}] -> {z.shape} in {time.time() - t0:.1f}s", flush=True)
            clips.append({"name": f"{track}|{tag}", "track": track, "channel": tag, "z": z})
    return clips


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def summarize(values) -> dict:
    v = np.asarray([x for x in values if x is not None and x == x], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max": float(v.max()),
    }


def isotropic_null(n_frames: int, dim: int, reps: int = 50, seed: int = 0) -> dict:
    """What an isotropic Gaussian with the same (frames, dim) would report.

    Sample covariance is noisy, so even pure isotropic data yields PR < dim
    and kappa > 1.  Without this floor, a model measured on few frames looks
    more anisotropic than one measured on many.
    """
    rng = np.random.default_rng(seed)
    prs, kappas = [], []
    for _ in range(reps):
        g = latent_geometry(rng.standard_normal((dim, n_frames)), ddof=DD0F)
        prs.append(g["participation_ratio"])
        kappas.append(g["condition_number"])
    return {
        "n_replicates": reps,
        "pr_median": round(float(np.median(prs)), 4),
        "kappa_median": round(float(np.median(kappas)), 4),
        "note": "an isotropic Gaussian with the same (n_frames, dim) reports this; "
        "subtract this sampling floor before comparing models measured on different n",
    }


def encoder_report(key: str, spec: dict, clips: list) -> dict:
    vectors = np.concatenate([c["z"].T for c in clips], axis=0).astype(np.float64)  # [N, C]
    stats = latent_geometry(vectors.T, ddof=DD0F)
    shares = stats["eigenvalue_spectrum"]
    top_k = {str(k): float(sum(shares[:k])) for k in (1, 4, 8, 16, 32) if k <= len(shares)}

    per_clip = []
    rank_deficient = 0
    for c in clips:
        g = latent_geometry(c["z"], ddof=DD0F)
        if c["z"].shape[1] <= g["channels"]:
            # T <= dim: the covariance is rank deficient, so lam_min is ~0 and
            # per-clip kappa says nothing.  Drop it instead of reporting 1e10.
            g["condition_number"] = None
            rank_deficient += 1
        per_clip.append(g)
    spread = {
        "n_clips": len(clips),
        "pr": summarize([g["participation_ratio"] for g in per_clip]),
        "kappa": summarize([g["condition_number"] for g in per_clip]),
        "norm_cv": summarize([g["l2_norm"]["cv"] for g in per_clip]),
        "clips_with_frames_le_dim": rank_deficient,
    }

    ckpt = os.path.join(ROOT, spec["checkpoint_dir"], spec["checkpoint_file"])
    recorded = CHECKPOINTS.get(key, {})
    return {
        "name": spec["name"],
        "status": "ok",
        "n_vectors": int(stats["frames"]),
        "dim": int(stats["channels"]),
        "norm_mean": round(float(stats["l2_norm"]["mean"]), 6),
        "norm_std": round(float(stats["l2_norm"]["std"]), 6),
        "norm_cv": round(float(stats["l2_norm"]["cv"]), 6),
        "pr": round(float(stats["participation_ratio"]), 6),
        "pr_over_dim": round(float(stats["participation_ratio_frac_of_channels"]), 6),
        "kappa": round(float(stats["condition_number"]), 6),
        "effective_rank": round(float(stats["effective_rank"]), 6),
        "top_k_variance_ratio": top_k,
        "eigenvalue_spectrum_share": [round(float(v), 8) for v in shares],
        "norm_quantiles": {
            "min": float(stats["l2_norm"]["min"]),
            "p05": float(stats["l2_norm"]["p05"]),
            "median": float(stats["l2_norm"]["median"]),
            "p95": float(stats["l2_norm"]["p95"]),
            "max": float(stats["l2_norm"]["max"]),
        },
        "per_clip_spread": spread,
        "isotropic_null": isotropic_null(int(stats["frames"]), int(stats["channels"])),
        "sampling": spec["sampling"],
        "script": "scripts/latent_stats.py",
        "checkpoint": {
            "path": os.path.relpath(ckpt, ROOT),
            "weight_present": os.path.exists(ckpt),
            "bytes": os.path.getsize(ckpt) if os.path.exists(ckpt) else recorded.get("bytes"),
            "md5": md5_of(ckpt) if os.path.exists(ckpt) else recorded.get("md5"),
            "provenance": recorded.get("source"),
            "native_sample_rate": spec["native_sample_rate"],
            "hop_length": spec["hop_length"],
            "frame_rate_hz": round(spec["native_sample_rate"] / spec["hop_length"], 4),
            "channel_mode": spec["channel_mode"],
        },
        "protocol_note": "latent vectors are frames; covariance over vectors with ddof=1; "
        "dim and frame-rate differ between models, so only within-model or "
        "dimension-normalised comparisons are meaningful",
        "reference": REFERENCE.get(key, {}),
        "cross_check": cross_check(key, stats),
    }


def md5_of(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cross_check(key: str, stats: dict) -> dict:
    """Diff our numbers against the researcher's JSON, if it is readable."""
    ref_path = REFERENCE.get(key, {}).get("result")
    if not ref_path:
        return {"status": "no_reference", "note": "no independent implementation to diff against"}
    if not os.path.exists(ref_path):
        return {"status": "reference_unavailable", "reference": ref_path}
    with open(ref_path, "r", encoding="utf-8") as f:
        ref = json.load(f)
    norm = ref.get("norm") or ref.get("norm_raw") or {}
    pairs = {
        "pr": (stats["participation_ratio"], ref.get("participation_ratio")),
        "kappa": (stats["condition_number"], ref.get("kappa_sigma")),
        "effective_rank": (stats["effective_rank"], ref.get("effective_rank")),
        "norm_mean": (stats["l2_norm"]["mean"], norm.get("mean")),
        "norm_std": (stats["l2_norm"]["std"], norm.get("std")),
        "norm_cv": (stats["l2_norm"]["cv"], norm.get("cv")),
    }
    deltas = {}
    worst = 0.0
    for name, (mine, theirs) in pairs.items():
        if theirs is None:
            continue
        rel = abs(mine - theirs) / max(abs(theirs), 1e-12)
        deltas[name] = {"ours": mine, "reference": theirs, "rel_delta": rel}
        worst = max(worst, rel)
    if worst < 1e-9:
        status = "exact"
    elif worst < 1e-2:
        status = "close"
    else:
        status = "mismatch"
    return {
        "status": status,
        "reference": ref_path,
        "max_rel_delta": worst,
        "thresholds": {"exact": "1e-9", "close": "1e-2"},
        "deltas": deltas,
        "note": "a difference in the ratio statistics would mean a protocol mismatch; a "
        "difference that also shows up in norm_mean means the latents themselves differ "
        "(checkpoint revision or encode precision), not the formula",
    }


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="all", help="all | " + " | ".join(ENCODERS))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/latent-stats-2026-12-08.json"))
    ap.add_argument("--force", action="store_true", help="re-encode instead of using cached npy")
    ap.add_argument("--stats-only", action="store_true", help="do not load any model")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    keys = list(ENCODERS) if args.encoder == "all" else [args.encoder]
    for k in keys:
        if k not in ENCODERS:
            raise SystemExit(f"unknown encoder {k}; choose from {list(ENCODERS)}")

    report = {
        "schema": 2,
        "avqc_metric_schema": LATENT_STATS_SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "latent geometry of acoustic audio VAEs, for deciding between a "
        "spherical/equimodular latent assumption and an anisotropic Gaussian one. "
        "Numbers only; the verdict belongs to the researcher.",
        "protocol": {
            "data": "MUSDB18-HQ 10-track subset (ModelScope mirror danjacobellis/musdb18HQ), "
            "mixture.wav only",
            "clip": f"{SECONDS:g} s starting at {START_FRAC:.0%} of each track",
            "vectorisation": "one vector per latent frame; frames from all clips pooled",
            "covariance": "Sigma = (Zc^T Zc) / (n-1), Zc = z - mean(z, axis=0)",
            "pr": "(sum lam)^2 / sum lam^2",
            "kappa": "lam_max / lam_min",
            "effective_rank": "exp(-sum p log p), p = lam / sum lam",
            "top_k_variance_ratio": "sum(lam[:k]) / sum(lam)",
            "norm": "||z_t||_2 with std(ddof=1)",
            "reference_implementations": [
                "/Users/juju/Documents/olivia/h3_latent_spectrum.py",
                "/Users/juju/Documents/olivia/sao_latent_spectrum.py",
            ],
        },
        "common_analysis_rate_note": "each VAE is measured at its own native sample rate; latent "
        "dim and frame rate are model properties, not analysis choices",
        "vaes": {},
        "unavailable": UNAVAILABLE,
    }

    for key in keys:
        spec = ENCODERS[key]
        print(f"[{key}] {spec['name']}", flush=True)
        model = None
        if not args.stats_only:
            t0 = time.time()
            model = load_encoder(spec)
            print(f"  model loaded in {time.time() - t0:.1f}s", flush=True)
        clips = load_or_encode(spec, model, tracks, args.force, args.stats_only)
        report["vaes"][key] = encoder_report(key, spec, clips)
        v = report["vaes"][key]
        print(
            "  n=%d dim=%d PR=%.3f kappa=%.3f rank=%.2f"
            % (v["n_vectors"], v["dim"], v["pr"], v["kappa"], v["effective_rank"]),
            flush=True,
        )
        cc = v["cross_check"]
        print(
            "  cross_check: %s max_rel_delta=%.3g"
            % (cc.get("status"), cc.get("max_rel_delta", float("nan"))),
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(args.out, ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
