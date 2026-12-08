"""Extract the SAME codec out of the combined Stable Audio 3 checkpoint.

The ModelScope repo ships one 9.2 GB ``model.safetensors`` holding the DiT
(``model.model.*``) and the codec (``pretransform.model.*``).  The codec
tensors are contiguous, so the file's own header tells us the exact byte span
to fetch; only those bytes are downloaded and re-packed into a small
safetensors file with rebased offsets.  Nothing is written to the DiT.

    python scripts/sa3_extract_codec.py extract   # header -> byte span -> codec file
    python scripts/sa3_extract_codec.py test      # load + 10 s encode/decode

Header (133,480 B) and config come from ModelScope; code comes from
jsdelivr/Stability-AI/stable-audio-3 (github.com is unreachable from here).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://modelscope.cn/models/stabilityai/stable-audio-3-medium/resolve/master/model.safetensors"
PREFIX = "pretransform.model."
DATA_DIR = os.path.join(ROOT, "data/sa3")


def load_header(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def codec_span(header: dict) -> tuple:
    tensors = {k: v for k, v in header.items() if k.startswith(PREFIX)}
    if not tensors:
        raise SystemExit("no pretransform.model.* tensors in the header")
    start = min(v["data_offsets"][0] for v in tensors.values())
    end = max(v["data_offsets"][1] for v in tensors.values())
    cover = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tensors.values())
    if cover != end - start:
        raise SystemExit(
            f"codec tensors are not contiguous ({cover} of {end - start} bytes); "
            "refusing to download a span that also contains DiT weights"
        )
    return tensors, start, end


def cmd_extract(args) -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    header = load_header(args.header)
    tensors, start, end = codec_span(header)
    size = end - start
    print(f"codec tensors: {len(tensors)}  span {size/1e9:.3f} GB")

    with open(os.path.join(DATA_DIR, "header_meta.json"), "r", encoding="utf-8") as f:
        header_bytes = int(json.load(f)["header_bytes"])
    abs_start = 8 + header_bytes + start
    abs_end = abs_start + size - 1  # inclusive for HTTP Range
    block_path = os.path.join(DATA_DIR, "codec_block.bin")

    if not os.path.exists(block_path) or os.path.getsize(block_path) != size:
        print(f"downloading bytes {abs_start}-{abs_end} ...", flush=True)
        subprocess.run(
            ["curl", "-sSL", "--retry", "3", "-r", f"{abs_start}-{abs_end}", "-o", block_path, URL],
            check=True,
        )
    got = os.path.getsize(block_path)
    if got != size:
        raise SystemExit(f"block size {got} != expected {size}")
    print(f"downloaded {got/1e9:.3f} GB")

    out_path = os.path.join(DATA_DIR, "same_codec.safetensors")
    new_header = {}
    for key, meta in tensors.items():
        lo, hi = meta["data_offsets"]
        new_header[key] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [lo - start, hi - start],
        }
    blob = json.dumps(new_header, separators=(",", ":")).encode()
    pad = (8 - len(blob) % 8) % 8
    blob += b" " * pad
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        with open(block_path, "rb") as block:
            while True:
                chunk = block.read(1 << 24)
                if not chunk:
                    break
                out.write(chunk)
    print(f"wrote {os.path.relpath(out_path, ROOT)} ({os.path.getsize(out_path)/1e9:.3f} GB)")
    os.remove(block_path)
    return 0


def cmd_test(args) -> int:
    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, os.path.join(ROOT, "vendor/sa3"))
    from stable_audio_3.models.autoencoders import AudioAutoencoder, SAMEDecoder, SAMEEncoder
    from stable_audio_3.models.bottleneck import SoftNormBottleneck
    from stable_audio_3.models.pretransforms import PatchedPretransform

    with open(args.config, "r", encoding="utf-8") as f:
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

    state = load_file(os.path.join(DATA_DIR, "same_codec.safetensors"))
    state = {k[len(PREFIX):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    print(f"loaded codec: {sum(p.numel() for p in model.parameters())/1e6:.1f} M params")

    audio, sr = sf.read(args.wav, always_2d=True)
    seg = audio[: int(args.seconds * sr)].T.astype(np.float32)  # (2, N)
    x = torch.from_numpy(seg)[None]
    with torch.no_grad():
        z = model.encode(x)
        y = model.decode(z)
    rec = y[0].numpy()[:, : seg.shape[1]]
    rms = float(np.sqrt(np.mean(seg**2)))
    err = float(np.sqrt(np.mean((rec - seg) ** 2)))
    print(f"waveform in {tuple(x.shape)} -> latent {tuple(z.shape)} -> out {tuple(y.shape)}")
    print(f"input rms {rms:.2e}  recon rms {float(np.sqrt(np.mean(rec**2))):.2e}  "
          f"snr {10*np.log10(rms**2/max(err,1e-12)**2):.2f} dB")
    flag = "PASS" if rec.shape[-1] >= seg.shape[1] and float(np.sqrt(np.mean(rec**2))) > 1e-3 else "FAIL"
    print(f"decode {'produced audio' if flag=='PASS' else 'produced silence/short output'}: {flag}")
    return 0 if flag == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "test"])
    ap.add_argument("--header", default=os.path.join(DATA_DIR, "header.json"))
    ap.add_argument("--config", default=os.path.join(ROOT, "vendor/sa3/sa3_model_config.json"))
    ap.add_argument("--wav", default=os.path.join(ROOT, "data/recon_sao/ANiMAL - Rockshow/ref.wav"))
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    return cmd_extract(args) if args.stage == "extract" else cmd_test(args)


if __name__ == "__main__":
    raise SystemExit(main())
