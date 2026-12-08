"""H3 AudioVAE round-trip on an absolute time window (default 10-20 s).

Why this exists: ``scripts/recon10.py`` cuts at 20% of each track while
``scripts/recon_sao10.py`` cuts at an absolute 10-20 s, so the two encoders in
``docs/roundtrip-h3-vs-sao-2026-12-08.md`` were measured on *different audio*.
Cross-encoder comparisons need the same stimulus; this script regenerates the
H3 side on the SAO window so the pair is aligned without re-downloading SAO.

    python scripts/recon_h3_window.py --start 10 --seconds 10 --out data/recon10_1020

Writes <out>/<track>/ref.wav and rec.wav at 32 kHz (H3 native rate).  Metrics
come from ``avqc compare``, never from local arithmetic.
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
sys.path.insert(0, os.path.join(ROOT, "models"))

from h3vae2.minimax_h3_audio_vae import MiniMaxH3AudioVAE  # noqa: E402

SR = 32000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(ROOT, "models/h3vae2"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/recon10_1020"))
    ap.add_argument("--start", type=float, default=10.0, help="window start in seconds")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    t0 = time.time()
    vae = MiniMaxH3AudioVAE.from_pretrained(args.model)
    m = vae.model
    print(f"loaded model in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for track in tracks:
        audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
        seg = audio[int(args.start * sr) : int((args.start + args.seconds) * sr)]
        if seg.shape[0] < int(args.seconds * 0.5 * sr):
            raise SystemExit(f"{track}: window {args.start}-{args.start + args.seconds}s is too short")
        ref = np.stack(
            [resample_poly(seg[:, c], SR, sr) for c in range(seg.shape[1])], axis=1
        ).astype(np.float32)

        recs = []
        with torch.no_grad():
            for c in range(ref.shape[1]):
                x = torch.from_numpy(ref[:, c][None, None, :])
                h = m.encoder(x)
                if getattr(m, "attn_proj", False):
                    h = m.pre_block(h.transpose(1, 2)).transpose(1, 2)
                recs.append(m.decode(m.mean_proj(h)).numpy()[0, 0])
        n = min(len(ref), len(recs[0]))
        rec = np.stack([recs[0][:n], recs[1][:n]], axis=1)

        out_dir = os.path.join(args.out, track)
        os.makedirs(out_dir, exist_ok=True)
        sf.write(os.path.join(out_dir, "ref.wav"), ref[:n], SR)
        sf.write(os.path.join(out_dir, "rec.wav"), rec, SR)
        rows.append({"track": track, "start_s": args.start, "seconds": args.seconds,
                     "samples": int(n)})
        print(f"done {track[:40]} ({n} samples)", flush=True)

    with open(os.path.join(args.out, "window.json"), "w", encoding="utf-8") as f:
        json.dump({"start_s": args.start, "seconds": args.seconds, "sample_rate": SR,
                   "tracks": rows}, f, ensure_ascii=False, indent=1)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
