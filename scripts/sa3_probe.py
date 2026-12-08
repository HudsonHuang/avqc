"""Probe whether the Stable Audio 3 SAME codec can be loaded from the combined
9.2 GB checkpoint by extracting only its ``pretransform.model.*`` tensors.

Stage 1 (this script, no weights needed): build the codec from the official
config + vendored official code and diff its ``state_dict`` keys/shapes against
the safetensors header.  If they match tensor-for-tensor, only the codec byte
span has to be downloaded instead of the whole DiT+codec bundle.

    python scripts/sa3_probe.py --header /tmp/sa3_header.json \
        --config vendor/sa3/sa3_model_config.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "vendor/sa3"))

from stable_audio_3.models.autoencoders import AudioAutoencoder, SAMEDecoder, SAMEEncoder  # noqa: E402
from stable_audio_3.models.bottleneck import SoftNormBottleneck  # noqa: E402
from stable_audio_3.models.pretransforms import PatchedPretransform  # noqa: E402


def build_codec(config: dict):
    ae = config["model"]["pretransform"]["config"]
    encoder = SAMEEncoder(**ae["encoder"]["config"])
    decoder = SAMEDecoder(**ae["decoder"]["config"])
    bottleneck = SoftNormBottleneck(**ae["bottleneck"]["config"])
    pretransform = PatchedPretransform(**ae["pretransform"]["config"])
    return AudioAutoencoder(
        encoder,
        decoder,
        io_channels=ae.get("io_channels"),
        latent_dim=ae.get("latent_dim"),
        downsampling_ratio=ae.get("downsampling_ratio"),
        sample_rate=config.get("sample_rate"),
        bottleneck=bottleneck,
        pretransform=pretransform,
        in_channels=ae.get("in_channels"),
        out_channels=ae.get("out_channels"),
        soft_clip=ae["decoder"].get("soft_clip", False),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--header", default="/tmp/sa3_header.json")
    ap.add_argument("--config", default=os.path.join(ROOT, "vendor/sa3/sa3_model_config.json"))
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(args.header, "r", encoding="utf-8") as f:
        header = json.load(f)

    model = build_codec(config)
    model.eval()
    state = model.state_dict()

    prefix = "pretransform.model."
    expected = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix)}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape_mismatch = []
    for key in sorted(set(state) & set(expected)):
        want = list(expected[key]["shape"])
        got = list(state[key].shape)
        if want != got:
            shape_mismatch.append((key, want, got))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"codec params: {n_params/1e6:.1f} M")
    print(f"tensors in checkpoint: {len(expected)} / in model: {len(state)}")
    print(f"missing in model: {len(missing)}")
    for k in missing[:10]:
        print(f"  - {k} {expected[k]['shape']}")
    print(f"unexpected in model: {len(unexpected)}")
    for k in unexpected[:10]:
        print(f"  + {k} {list(state[k].shape)}")
    print(f"shape mismatches: {len(shape_mismatch)}")
    for key, want, got in shape_mismatch[:10]:
        print(f"  ! {key}: ckpt {want} model {got}")

    ok = not missing and not unexpected and not shape_mismatch
    print("STAGE1 " + ("PASS: architecture and checkpoint agree" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
