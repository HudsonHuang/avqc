"""Run the extracted Stable Audio 3 SAME codec over the MUSDB subset.

Two jobs in one model load, because loading the 852 M-parameter codec is the
expensive part:

* reconstruction set on the **10-20 s window** (same stimulus as the H3/SAO
  full-metric comparison) -> data/recon_sa3/<track>/{ref,rec}.wav at 44.1 kHz
* latent set on the **20% offset window** (same stimulus as the latent-geometry
  report) -> data/latents_sa3/<track>__stereo.npy, shape [256, T]

The codec weights came from ``scripts/sa3_extract_codec.py`` (only the
``pretransform.model.*`` byte span of the 9.2 GB combined checkpoint).

    python scripts/sa3_run.py --codec data/sa3/same_codec.safetensors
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor/sa3"))

from stable_audio_3.models.autoencoders import AudioAutoencoder, SAMEDecoder, SAMEEncoder  # noqa: E402
from stable_audio_3.models.bottleneck import SoftNormBottleneck  # noqa: E402
from stable_audio_3.models.pretransforms import PatchedPretransform  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

PREFIX = "pretransform.model."
SR = 44100


def load_codec(path: str, config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    ae = config["model"]["pretransform"]["config"]
    model = AudioAutoencoder(
        SAMEEncoder(**ae["encoder"]["config"]),
        SAMEDecoder(**ae["decoder"]["config"]),
        io_channels=ae.get("io_channels"),
        latent_dim=ae.get("latent_dim"),
        downsampling_ratio=ae.get("downsampling_ratio"),
        sample_rate=config.get("sample_rate"),
        bottleneck=SoftNormBottleneck(**ae["bottleneck"]["config"]),
        pretransform=PatchedPretransform(**ae["pretransform"]["config"]),
        in_channels=ae.get("in_channels"),
        out_channels=ae.get("out_channels"),
        soft_clip=ae["decoder"].get("soft_clip", False),
    ).eval()
    state = {k[len(PREFIX):]: v for k, v in load_file(path).items()}
    model.load_state_dict(state, strict=True)
    return model


def encode(model, seg: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(seg.T.astype(np.float32))[None]
    with torch.no_grad():
        z = model.encode(x)
    return z[0].numpy()


def decode(model, z: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        y = model.decode(torch.from_numpy(z)[None])
    return y[0].numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codec", default=os.path.join(ROOT, "data/sa3/same_codec.safetensors"))
    ap.add_argument("--config", default=os.path.join(ROOT, "vendor/sa3/sa3_model_config.json"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--recon-start", type=float, default=10.0)
    ap.add_argument("--latent-start-frac", type=float, default=0.2)
    ap.add_argument("--recon-out", default=os.path.join(ROOT, "data/recon_sa3"))
    ap.add_argument("--latent-out", default=os.path.join(ROOT, "data/latents_sa3"))
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    t0 = time.time()
    model = load_codec(args.codec, args.config)
    print(f"loaded SA3 codec in {time.time() - t0:.1f}s ({sum(p.numel() for p in model.parameters())/1e6:.1f} M)", flush=True)

    os.makedirs(args.recon_out, exist_ok=True)
    os.makedirs(args.latent_out, exist_ok=True)
    rows = []
    for track in tracks:
        audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
        if sr != SR:
            raise SystemExit(f"{track}: expected {SR} Hz, got {sr}")

        # reconstruction window (same as H3/SAO full-metric comparison)
        seg = audio[int(args.recon_start * sr) : int((args.recon_start + args.seconds) * sr)]
        t1 = time.time()
        z = encode(model, seg)
        rec = decode(model, z)[:, : len(seg)]
        t_encode = time.time() - t1

        out_dir = os.path.join(args.recon_out, track)
        os.makedirs(out_dir, exist_ok=True)
        sf.write(os.path.join(out_dir, "ref.wav"), seg.astype(np.float32), sr)
        sf.write(os.path.join(out_dir, "rec.wav"), rec.T.astype(np.float32), sr)

        # latent window (same as the latent-geometry report)
        start = int(args.latent_start_frac * len(audio))
        seg20 = audio[start : start + int(args.seconds * sr)]
        z20 = encode(model, seg20)
        np.save(os.path.join(args.latent_out, f"{track.replace('/', '_')}__stereo.npy"), z20)

        rows.append({"track": track, "latent_shape": list(z.shape),
                     "recon_samples": int(rec.shape[1]), "ref_samples": int(len(seg)),
                     "encode_decode_s": round(t_encode, 1)})
        print(f"done {track[:40]} latent {z.shape} rec {rec.shape} ({t_encode:.1f}s)", flush=True)

    with open(os.path.join(args.recon_out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"recon_start_s": args.recon_start, "seconds": args.seconds,
                   "latent_start_frac": args.latent_start_frac, "sample_rate": SR,
                   "tracks": rows}, f, ensure_ascii=False, indent=1)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
