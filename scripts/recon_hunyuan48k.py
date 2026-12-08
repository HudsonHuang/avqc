"""HunyuanVideo-Foley DAC-VAE round-trip at 48 kHz (mono codec, 5th encoder).

How to load this checkpoint (the .pth is a plain dict, not safetensors)
------------------------------------------------------------------
1. The official code is vendored (fetched from the GitHub repo via jsdelivr,
   because github.com is unreachable here) under ``vendor/hunyuan/dac_vae/``;
   ``vendor/hunyuan/audiotools/`` is a minimal shim: the official code imports
   ``audiotools.AudioSignal`` / ``audiotools.ml.BaseModel`` only for file I/O and
   training helpers, none of which the VAE forward needs.
2. ``vae_128d_48k.pth`` contains ``{"state_dict": ..., "metadata": {"kwargs": {...}}}``.
   The kwargs are exactly the ``DAC(**kwargs)`` constructor arguments, so:

       sys.path.insert(0, "vendor/hunyuan")
       from dac_vae.model.dac import DAC
       ckpt = torch.load(path, map_location="cpu", weights_only=True)
       model = DAC(**ckpt["metadata"]["kwargs"])
       model.load_state_dict(ckpt["state_dict"], strict=True)
       model.eval()

   (``audiotools.ml.BaseModel.load`` does the same thing internally.)
3. ``DAC`` is a continuous VAE here (``continuous=True``): ``encode`` returns a
   ``DiagonalGaussianDistribution``; use ``.mode()`` for deterministic
   reconstruction, then ``decode``. The encoder input is ``[B, 1, T]`` and the
   decoder output is ``[B, 1, T]`` — the codec is MONO.

Two reconstruction modes, because the model's delivery is mono:
* ``delivered``: downmix (L+R)/2 -> encode/decode -> duplicate the mono result
  to L/R. This mirrors the official muxing step
  (``ffmpeg -af pan=stereo|c0=c0|c1=c0`` in ``utils/media_utils.py``), i.e. the
  delivered file has no stereo content at all.
* ``per_channel``: encode L and R independently and reassemble. This is a
  diagnostic upper bound of what the VAE would do if it were used per channel;
  it is NOT the model's delivery path.

Stimulus: the same MUSDB 10-20 s window as the other four sets, asserted
against ``data/recon_sao/<track>/ref.wav`` before any encoding.

    python scripts/recon_hunyuan48k.py --check-only
    python scripts/recon_hunyuan48k.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor/hunyuan"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from dac_vae.model.dac import DAC  # noqa: E402
from recon_encodec48k import (  # noqa: E402
    SOURCE_SR,
    TARGET_SR,
    resample_ratio,
    slice_window,
    to_target_rate,
    verify_same_stimulus,
)

MODEL_PATH = os.path.join(ROOT, "models/hunyuan_foley/vae_128d_48k.pth")
WINDOW_START_S = 10.0
WINDOW_S = 10.0
DELIVERED_DIR = os.path.join(ROOT, "data/recon_hunyuan48k")
PER_CHANNEL_DIR = os.path.join(ROOT, "data/recon_hunyuan48k_pc")


def load_vae(path: str):
    """Load the official DAC-VAE from its .pth (see the module docstring)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DAC(**ckpt["metadata"]["kwargs"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval(), ckpt["metadata"]["kwargs"]


def channel_evidence(model) -> dict:
    """io_channels from the weights, not from a config."""
    enc_conv = model.encoder.block[0]
    dec_conv = model.decoder.model[-2]
    enc_shape = tuple(enc_conv.weight_v.shape) if hasattr(enc_conv, "weight_v") else tuple(enc_conv.weight.shape)
    dec_shape = tuple(dec_conv.weight_v.shape) if hasattr(dec_conv, "weight_v") else tuple(dec_conv.weight.shape)
    return {
        "encoder_first_conv_shape": list(enc_shape),
        "decoder_last_conv_shape": list(dec_shape),
        "in_channels": int(enc_shape[1]),
        "out_channels": int(dec_shape[0]),
        "io_channels": int(enc_shape[1]),
        "evidence": "first encoder conv in_channels / last decoder conv out_channels from the checkpoint tensors",
    }


def round_trip(model, mono: np.ndarray):
    x = torch.from_numpy(mono.astype(np.float32))[None, None, :]
    with torch.no_grad():
        dist, _, _, _, _ = model.encode(x)
        z = dist.mode()
        rec = model.decode(z)[0, 0].numpy()
    return z[0].numpy(), rec


def rms(x):
    return float(np.sqrt(np.mean(x**2) + 1e-30))


def downmix_stereo(stereo: np.ndarray) -> np.ndarray:
    """(L+R)/2 — the mono input the codec actually consumes."""
    if stereo.ndim != 2:
        raise ValueError("expected [samples, channels]")
    return stereo.mean(axis=1)


def duplicate_mono(mono: np.ndarray) -> np.ndarray:
    """Mono -> dual-mono stereo, mirroring ffmpeg ``pan=stereo|c0=c0|c1=c0``."""
    if mono.ndim != 1:
        raise ValueError("expected [samples]")
    return np.stack([mono, mono], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    model, cfg = None, None
    structure = {}
    if not args.check_only:
        t0 = time.time()
        model, cfg = load_vae(MODEL_PATH)
        structure = {
            "model": "Tencent-Hunyuan/HunyuanVideo-Foley DAC-VAE (vae_128d_48k.pth)",
            "load_method": "official dac_vae code + metadata kwargs; see script docstring",
            "checkpoint_kwargs": cfg,
            "hop_length": int(model.hop_length),
            "codec_delay_samples": int(model.delay),
            "continuous": bool(model.continuous),
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "channels": channel_evidence(model),
            "delivery_note": "official mux duplicates the mono result into L/R "
                             "(pan=stereo|c0=c0|c1=c0), so the delivered file is dual-mono",
        }
        print(f"loaded VAE in {time.time() - t0:.1f}s; io_channels={structure['channels']['io_channels']}, "
              f"hop={structure['hop_length']}")

    rows = []
    for track in tracks:
        audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
        segment = slice_window(audio, sr, WINDOW_START_S, WINDOW_S)
        check = verify_same_stimulus(segment, track)
        if args.check_only:
            rows.append({"track": track, **check})
            print(f"[ok] {track}: same window ({check['overlap_samples']} samples)")
            continue

        ref48 = to_target_rate(segment, SOURCE_SR, TARGET_SR)
        mono_ref = downmix_stereo(ref48)

        t0 = time.time()
        latent, mono_rec = round_trip(model, mono_ref)
        n = min(len(mono_rec), len(mono_ref))
        mono_ref, mono_rec = mono_ref[:n], mono_rec[:n]
        mono_snr = 10.0 * np.log10(rms(mono_ref) ** 2 / max(rms(mono_ref - mono_rec) ** 2, 1e-30))

        # delivered: duplicate the mono decode into both channels
        rec_delivered = duplicate_mono(mono_rec)
        # diagnostic: encode each channel separately, reassemble
        ch_recs = []
        for c in range(ref48.shape[1]):
            _, r = round_trip(model, ref48[:, c])
            ch_recs.append(r[:n])
        rec_pc = np.stack(ch_recs, axis=1)

        for out_dir, rec in ((DELIVERED_DIR, rec_delivered), (PER_CHANNEL_DIR, rec_pc)):
            d = os.path.join(out_dir, track)
            os.makedirs(d, exist_ok=True)
            sf.write(os.path.join(d, "ref.wav"), ref48[:n], TARGET_SR)
            sf.write(os.path.join(d, "rec.wav"), rec[:n], TARGET_SR)

        rows.append({
            "track": track,
            "source_sr": SOURCE_SR,
            "target_sr": TARGET_SR,
            "window_start_s": WINDOW_START_S,
            "window_s": WINDOW_S,
            "resample": {"up": resample_ratio(SOURCE_SR, TARGET_SR)[0],
                         "down": resample_ratio(SOURCE_SR, TARGET_SR)[1],
                         "method": "scipy.signal.resample_poly (Kaiser-windowed sinc, beta=5.0)",
                         "source_samples": int(len(segment)), "target_samples": int(len(ref48))},
            "latent_shape": list(latent.shape),
            "latent_frame_rate_hz": round(latent.shape[-1] / WINDOW_S, 3),
            "mono_snr_db": round(float(mono_snr), 3),
            "seconds": round(time.time() - t0, 1),
            "stimulus_check": check,
        })
        print(f"done {track[:40]} latent {tuple(latent.shape)} mono SNR {mono_snr:.2f} dB ({rows[-1]['seconds']}s)")

    meta = {
        "structure": structure,
        "delivered_dir": os.path.relpath(DELIVERED_DIR, ROOT),
        "per_channel_dir": os.path.relpath(PER_CHANNEL_DIR, ROOT),
        "note": "delivered = mono decode duplicated to L/R (official mux); per_channel = diagnostic, not delivery",
        "tracks": rows,
    }
    for out_dir in (DELIVERED_DIR, PER_CHANNEL_DIR):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"wrote run.json under {os.path.relpath(DELIVERED_DIR, ROOT)} and {os.path.relpath(PER_CHANNEL_DIR, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
