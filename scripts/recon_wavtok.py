"""WavTokenizer (40 Hz, 24 kHz mono, single 4096-codebook) round-trip.

Why this one: it is the **40 Hz / discrete single-codebook** end of the
matrix.  H3 is also 40 Hz but a 32-dim *continuous* latent; WavTokenizer is
40 Hz with **one 4096-entry codebook** (no continuous covariance).  Comparing
the two isolates "what dimensionality / continuity buys at the same frame
rate".  Latent-geometry metrics (covariance, PR, kappa) are **N/A** here and
are marked as such — a discrete token sequence has no continuous latent.

Two paths, reported separately (never mixed):

* ``delivery``  — (L+R)/2 -> mono tokenizer -> decode -> duplicate to stereo;
* ``per_channel`` — L and R tokenized independently (diagnostic only).

Stimulus: MUSDB 10-20 s, 44.1 kHz source resampled to 24 kHz (80/147);
asserted against ``data/recon_sa3/<track>/ref.wav`` before encoding.

Vendor code (not committed): ``vendor/wavtok`` = jishengpeng/WavTokenizer.
Weights: ``models/wavtok/WavTokenizer_small_600_24k_4096.ckpt`` (1.58 GB).

    python scripts/recon_wavtok.py --mode both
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
import yaml
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_SR = 44100
TARGET_SR = 24000
WINDOW_START_S = 10.0
WINDOW_S = 10.0
VENDOR = os.path.join(ROOT, "vendor/wavtok")
MODEL_DIR = os.path.join(ROOT, "models/wavtok")
CONFIG = os.path.join(VENDOR, "configs/wavtokenizer_smalldata_frame40_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
CKPT = os.path.join(MODEL_DIR, "WavTokenizer_small_600_24k_4096.ckpt")
CANONICAL_REF = os.path.join(ROOT, "data/recon_sa3")

sys.path.insert(0, VENDOR)


def slice_window(audio: np.ndarray, sr: int, start_s: float, seconds: float) -> np.ndarray:
    start = int(round(start_s * sr))
    n = int(round(seconds * sr))
    if start + n > len(audio):
        raise ValueError(f"window {start_s}+{seconds}s exceeds audio of {len(audio)} samples")
    return audio[start:start + n]


def to_24k(audio: np.ndarray) -> np.ndarray:
    """44.1k -> 24k polyphase (80/147)."""
    return resample_poly(audio, 80, 147, axis=0).astype(np.float32)


def verify_same_stimulus(ref44: np.ndarray, track: str) -> dict:
    ref_path = os.path.join(CANONICAL_REF, track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    if sr != SOURCE_SR:
        raise SystemExit(f"{track}: canonical ref is {sr} Hz, expected {SOURCE_SR}")
    n = min(len(ref44), len(ref))
    diff = float(np.max(np.abs(ref44[:n] - ref[:n])))
    if diff > 1e-4:
        raise SystemExit(f"{track}: stimulus mismatch vs recon_sa3 ref (maxabs {diff:.3g}); refusing to run")
    return {"ref_path": os.path.relpath(ref_path, ROOT), "overlap_samples": int(n), "maxabs_diff": diff}


def structure_from_config() -> dict:
    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fe = cfg["model"]["init_args"]["feature_extractor"]["init_args"]
    down = int(np.prod(fe["dowmsamples"]))
    return {
        "stereo_structure": "mono tokenizer (per-channel delivery)",
        "sample_rate": int(cfg["model"]["init_args"]["sample_rate"]),
        "strides": fe["dowmsamples"],
        "stride_total": down,
        "token_rate_hz": round(TARGET_SR / down, 3),
        "num_quantizers": int(fe["num_quantizers"]),
        "codebook_size": int(fe["vq_bins"]),
        "feature_dim": int(cfg["model"]["init_args"]["backbone"]["init_args"]["input_channels"]),
        "backbone_dim": int(cfg["model"]["init_args"]["backbone"]["init_args"]["dim"]),
        "backbone_layers": int(cfg["model"]["init_args"]["backbone"]["init_args"]["num_layers"]),
        "note": "discrete single-codebook tokenizer: continuous latent covariance / PR / kappa are N/A",
    }


def tokenize_roundtrip(model, mono: np.ndarray) -> tuple:
    wav = torch.from_numpy(np.asarray(mono, dtype=np.float32))[None]
    bandwidth_id = torch.tensor([0])
    features, codes = model.encode_infer(wav, bandwidth_id=bandwidth_id)
    rec = model.decode(features, bandwidth_id=bandwidth_id)
    return rec[0].numpy(), tuple(features.shape), tuple(codes.shape)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--mode", choices=["both", "delivery", "per_channel"], default="both")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    model = None
    structure = {}
    if not args.check_only:
        if not os.path.exists(CKPT):
            raise SystemExit(f"missing weights: {CKPT}")
        from decoder.pretrained import WavTokenizer
        model = WavTokenizer.from_pretrained0802(CONFIG, CKPT).eval()
        structure = structure_from_config()
        print(f"structure: {structure['stereo_structure']} — {structure['token_rate_hz']} Hz, "
              f"{structure['num_quantizers']} codebook(s) x {structure['codebook_size']}")

    modes = ["delivery", "per_channel"] if args.mode == "both" else [args.mode]
    for mode in modes:
        out_dir = os.path.join(ROOT, "data", f"recon_wavtok_40hz{'' if mode == 'delivery' else '_pc'}")
        os.makedirs(out_dir, exist_ok=True)
        rows = []
        for track in tracks:
            audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
            if sr != SOURCE_SR:
                raise SystemExit(f"{track}: source is {sr} Hz, expected {SOURCE_SR}")
            seg44 = slice_window(audio, sr, WINDOW_START_S, WINDOW_S)
            check = verify_same_stimulus(seg44, track)
            ref = to_24k(seg44)
            if args.check_only:
                rows.append({"track": track, "sample_rate": TARGET_SR, **check})
                print(f"[ok] {mode} {track}: same window ({check['overlap_samples']} samples)")
                continue

            t0 = time.time()
            if mode == "delivery":
                rec_mono, feat_shape, code_shape = tokenize_roundtrip(model, ref.mean(axis=1))
                rec = np.stack([rec_mono, rec_mono], axis=1)
                path_note = "(L+R)/2 -> mono tokenizer -> duplicate to stereo"
            else:
                outs = [tokenize_roundtrip(model, ref[:, c]) for c in range(2)]
                rec = np.stack([o[0] for o in outs], axis=1)
                feat_shape, code_shape = outs[0][1], outs[0][2]
                path_note = "L and R tokenized independently (diagnostic, not a delivery path)"
            n = min(len(rec), len(ref))
            rec_a, ref_a = rec[:n], ref[:n]
            err = float(np.sqrt(np.mean((rec_a - ref_a) ** 2)))
            rms = float(np.sqrt(np.mean(ref_a ** 2)))
            row = {
                "track": track,
                "sample_rate": TARGET_SR,
                "resample": {"up": 80, "down": 147,
                             "method": "scipy.signal.resample_poly (Kaiser-windowed sinc, beta=5.0)"},
                "mode": mode,
                "delivery": path_note,
                "feature_shape": list(feat_shape),
                "codes_shape": list(code_shape),
                "token_rate_hz": structure["token_rate_hz"],
                "waveform_snr_db": round(10.0 * np.log10(rms ** 2 / max(err, 1e-12) ** 2), 3),
                "seconds": round(time.time() - t0, 2),
                "stimulus_check": check,
            }
            out_track = os.path.join(out_dir, track)
            os.makedirs(out_track, exist_ok=True)
            sf.write(os.path.join(out_track, "ref.wav"), ref_a, TARGET_SR)
            sf.write(os.path.join(out_track, "rec.wav"), rec_a, TARGET_SR)
            rows.append(row)
            print(f"done {mode:12s} {track[:34]:34s} snr {row['waveform_snr_db']:6.2f} dB")

        meta = {
            "model": "WavTokenizer-small-600-24k-4096 (40 tokens/s)",
            "model_dir": "models/wavtok",
            "vendor": "vendor/wavtok (jishengpeng/WavTokenizer)",
            "note": "discrete single-codebook tokenizer; mono; delivery is dual-mono; latent covariance metrics N/A",
            "mode": mode,
            "structure": structure,
            "tracks": rows,
        }
        with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"wrote {os.path.relpath(os.path.join(out_dir, 'run.json'), ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
