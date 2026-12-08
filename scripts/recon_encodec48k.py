"""Encodec 48 kHz round-trip on the shared MUSDB 10-20 s window (48 kHz tier).

Purpose: the 48 kHz analysis-rate smoke test for the benchmark, and the
non-generative codec baseline for the stereo-collapse flag.  The stimulus must
be *exactly* the same 10 s as the H3/SAO/SA3 reconstructions (MUSDB 10-20 s);
the script asserts that against ``data/recon_sao/<track>/ref.wav`` before
encoding, and records the resampling that turns the 44.1 kHz source into the
48 kHz tier (the source is 44.1 kHz; 48 kHz is a resampled analysis rate).

    python scripts/recon_encodec48k.py            # encode/decode + wavs
    python scripts/recon_encodec48k.py --check-only  # stimulus check only

Output: data/recon_encodec48k/<track>/{ref,rec}.wav + run.json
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
from transformers import EncodecModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_SR = 44100
TARGET_SR = 48000
WINDOW_START_S = 10.0
WINDOW_S = 10.0
BANDWIDTH_KBPS = 24.0
MODEL_DIR = os.path.join(ROOT, "models/encodec48k")
RECON_REF = os.path.join(ROOT, "data/recon_sao")  # same window, 44.1 kHz


def resample_ratio(source_sr: int, target_sr: int) -> tuple:
    """Reduced integer ratio for polyphase resampling (44.1k -> 48k = 160/147)."""
    from math import gcd

    g = gcd(int(source_sr), int(target_sr))
    return int(target_sr) // g, int(source_sr) // g


def slice_window(audio: np.ndarray, sr: int, start_s: float, seconds: float) -> np.ndarray:
    """[samples, channels] -> the exact [start, start+seconds) window."""
    start = int(round(start_s * sr))
    n = int(round(seconds * sr))
    if start + n > len(audio):
        raise ValueError(f"window {start_s}+{seconds}s exceeds audio of {len(audio)} samples")
    return audio[start : start + n]


def to_target_rate(segment: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Per-channel polyphase resampling (Kaiser-windowed sinc, scipy default 5.0 beta)."""
    up, down = resample_ratio(source_sr, target_sr)
    return np.stack(
        [resample_poly(segment[:, c], up, down) for c in range(segment.shape[1])], axis=1
    ).astype(np.float32)


def verify_same_stimulus(segment: np.ndarray, track: str) -> dict:
    """Compare against the SAO reconstruction's reference (same 10-20 s window).

    ``data/recon_sao`` holds 44.1 kHz refs truncated to the SAO frame grid
    (440,320 samples); a mismatch here means the whole cross-encoder comparison
    is invalid, so this is an assertion, not a warning.
    """
    ref_path = os.path.join(RECON_REF, track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    if sr != SOURCE_SR:
        raise SystemExit(f"{track}: SAO ref is {sr} Hz, expected {SOURCE_SR}")
    n = min(len(ref), len(segment))
    diff = float(np.max(np.abs(segment[:n] - ref[:n]))) if n else float("inf")
    if diff > 1e-4:
        raise SystemExit(f"{track}: stimulus mismatch vs recon_sao ref (maxabs {diff:.3g}); refusing to run")
    return {"ref_path": os.path.relpath(ref_path, ROOT), "overlap_samples": int(n), "maxabs_diff": diff}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/recon_encodec48k"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    model = None if args.check_only else EncodecModel.from_pretrained(MODEL_DIR).eval()
    structure = {}
    if model is not None:
        conv1 = tuple(model.encoder.layers[0].conv.weight.shape)
        structure = {
            "stereo_structure": "joint" if conv1[1] == model.config.audio_channels else "per-channel",
            "evidence": f"encoder.layers.0.conv.weight shape {list(conv1)} (in_channels={conv1[1]})",
            "audio_channels": int(model.config.audio_channels),
            "num_quantizers": int(model.quantizer.num_quantizers),
            "codebook_size": int(model.quantizer.codebook_size),
            "normalize": bool(model.config.normalize),
            "chunk_length_s": model.config.chunk_length_s,
            "hop_length": int(model.config.hop_length) if getattr(model.config, "hop_length", None) else None,
        }
        print(f"structure: {structure['stereo_structure']} — {structure['evidence']}")
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for track in tracks:
        audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
        if sr != SOURCE_SR:
            raise SystemExit(f"{track}: source is {sr} Hz, expected {SOURCE_SR}")
        segment = slice_window(audio, sr, WINDOW_START_S, WINDOW_S)
        check = verify_same_stimulus(segment, track)
        if args.check_only:
            rows.append({"track": track, **check})
            print(f"[ok] {track}: same window ({check['overlap_samples']} samples)")
            continue

        ref48 = to_target_rate(segment, SOURCE_SR, TARGET_SR)
        x = torch.from_numpy(ref48.T)[None]
        t0 = time.time()
        with torch.no_grad():
            latent = model.encoder(x)
            out = model(x, bandwidth=BANDWIDTH_KBPS)
        rec = out.audio_values[0].numpy().T
        n = min(len(rec), len(ref48))
        rec = rec[:n]
        ref48 = ref48[:n]

        err = float(np.sqrt(np.mean((rec - ref48) ** 2)))
        rms = float(np.sqrt(np.mean(ref48**2)))
        row = {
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
            "codes_shape": list(out.audio_codes.shape) if getattr(out, "audio_codes", None) is not None else None,
            "bandwidth_kbps": BANDWIDTH_KBPS,
            "waveform_snr_db": round(10.0 * np.log10(rms**2 / max(err, 1e-12) ** 2), 3),
            "seconds": round(time.time() - t0, 2),
            "stimulus_check": check,
        }
        out_dir = os.path.join(args.out, track)
        os.makedirs(out_dir, exist_ok=True)
        sf.write(os.path.join(out_dir, "ref.wav"), ref48, TARGET_SR)
        sf.write(os.path.join(out_dir, "rec.wav"), rec, TARGET_SR)
        rows.append(row)
        print(f"done {track[:40]} latent {tuple(latent.shape)} snr {row['waveform_snr_db']:.2f} dB")

    meta = {
        "model": "facebook/encodec_48khz",
        "model_dir": "models/encodec48k",
        "bandwidth_kbps": BANDWIDTH_KBPS,
        "note": "non-generative codec baseline; 48 kHz is a resampled analysis rate, the MUSDB source is 44.1 kHz",
        "structure": structure,
        "tracks": rows,
    }
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(os.path.join(args.out, 'run.json'), ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
