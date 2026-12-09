"""EnCodec 32 kHz mono round-trip: same-family mono vs stereo control.

The 48 kHz EnCodec run already covers the joint-stereo case.  This model is the
**mono** sibling (32 kHz, 2.2 kbps, 4 RVQ codebooks, 50 Hz latent), so it
isolates "mono" from "low bitrate": same family, same company, different
channel count and rate.

Two delivery paths, reported separately (never mixed):

* ``delivery``  — (L+R)/2 -> mono encode -> decode -> duplicate to stereo,
  the only honest way this codec can deliver a stereo file;
* ``per_channel`` — L and R encoded independently (diagnostic only; not a
  delivery path, must never be quoted as the codec's stereo ability).

    python scripts/recon_encodec32k.py              # both paths
    python scripts/recon_encodec32k.py --mode delivery
    python scripts/recon_encodec32k.py --check-only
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
TARGET_SR = 32000
WINDOW_START_S = 10.0
WINDOW_S = 10.0
BANDWIDTH_KBPS = 2.2
MODEL_DIR = os.path.join(ROOT, "models/encodec32k")
CANONICAL_REF = os.path.join(ROOT, "data/recon_sa3")


def slice_window(audio: np.ndarray, sr: int, start_s: float, seconds: float) -> np.ndarray:
    start = int(round(start_s * sr))
    n = int(round(seconds * sr))
    if start + n > len(audio):
        raise ValueError(f"window {start_s}+{seconds}s exceeds audio of {len(audio)} samples")
    return audio[start:start + n]


def resample_441_to_32(audio: np.ndarray) -> np.ndarray:
    """44.1k -> 32k polyphase (320/441); explicit, recorded in run.json."""
    return resample_poly(audio, 320, 441, axis=0).astype(np.float32)


def verify_same_stimulus(ref44: np.ndarray, track: str) -> dict:
    """Assert the 44.1k segment is the same window as every other product."""
    ref_path = os.path.join(CANONICAL_REF, track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    if sr != SOURCE_SR:
        raise SystemExit(f"{track}: canonical ref is {sr} Hz, expected {SOURCE_SR}")
    n = min(len(ref44), len(ref))
    diff = float(np.max(np.abs(ref44[:n] - ref[:n])))
    if diff > 1e-4:
        raise SystemExit(f"{track}: stimulus mismatch vs recon_sa3 ref (maxabs {diff:.3g}); refusing to run")
    return {"ref_path": os.path.relpath(ref_path, ROOT), "overlap_samples": int(n), "maxabs_diff": diff}


def structure_evidence(model: EncodecModel) -> dict:
    conv1 = tuple(model.encoder.layers[0].conv.weight.shape)
    return {
        "stereo_structure": "mono codec (1 channel in/out)" if conv1[1] == 1 else "joint stereo",
        "evidence": f"encoder.layers.0.conv.weight shape {list(conv1)} (in_channels={conv1[1]})",
        "audio_channels": int(model.config.audio_channels),
        "sample_rate": int(model.config.sampling_rate),
        "num_quantizers": int(model.quantizer.num_quantizers),
        "codebook_size": int(model.quantizer.codebook_size),
        "target_bandwidths": list(model.config.target_bandwidths),
        "chunk_length_s": model.config.chunk_length_s,
    }


def encode_mono(model: EncodecModel, channel: np.ndarray) -> np.ndarray:
    """channel: (T,) or (T,1) -> decoded mono (T,)."""
    arr = np.asarray(channel, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, 0]
    x = torch.from_numpy(arr)[None, None]
    with torch.no_grad():
        return model(x, bandwidth=BANDWIDTH_KBPS).audio_values[0, 0].numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--mode", choices=["both", "delivery", "per_channel"], default="both")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    model = None if args.check_only else EncodecModel.from_pretrained(MODEL_DIR, local_files_only=True).eval()
    structure = {} if args.check_only else structure_evidence(model)
    if structure:
        print(f"structure: {structure['stereo_structure']} — {structure['evidence']}")

    modes = ["delivery", "per_channel"] if args.mode == "both" else [args.mode]
    for mode in modes:
        out_dir = os.path.join(ROOT, "data", f"recon_encodec32k{'' if mode == 'delivery' else '_pc'}")
        os.makedirs(out_dir, exist_ok=True)
        rows = []
        for track in tracks:
            audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
            if sr != SOURCE_SR:
                raise SystemExit(f"{track}: source is {sr} Hz, expected {SOURCE_SR}")
            seg44 = slice_window(audio, sr, WINDOW_START_S, WINDOW_S)
            check = verify_same_stimulus(seg44, track)
            ref = resample_441_to_32(seg44)
            if args.check_only:
                rows.append({"track": track, "sample_rate": TARGET_SR, **check})
                print(f"[ok] {mode} {track}: same window ({check['overlap_samples']} samples)")
                continue

            t0 = time.time()
            if mode == "delivery":
                rec_mono = encode_mono(model, ref.mean(axis=1))
                rec = np.stack([rec_mono, rec_mono], axis=1)
                path_note = "(L+R)/2 -> mono encode -> duplicate to stereo"
            else:
                rec = np.stack([encode_mono(model, ref[:, c]) for c in range(2)], axis=1)
                path_note = "L and R encoded independently (diagnostic, not a delivery path)"
            n = min(len(rec), len(ref))
            rec_a, ref_a = rec[:n], ref[:n]
            err = float(np.sqrt(np.mean((rec_a - ref_a) ** 2)))
            rms = float(np.sqrt(np.mean(ref_a ** 2)))
            probe = ref[:, 0] if mode == "per_channel" else ref.mean(axis=1)
            with torch.no_grad():
                lat = model.encoder(torch.from_numpy(np.asarray(probe, dtype=np.float32))[None, None])
            row = {
                "track": track,
                "sample_rate": TARGET_SR,
                "resample": {"up": 320, "down": 441,
                             "method": "scipy.signal.resample_poly (Kaiser-windowed sinc, beta=5.0)"},
                "mode": mode,
                "delivery": path_note,
                "latent_shape_per_channel": list(lat.shape),
                "latent_frame_rate_hz": round(lat.shape[-1] / WINDOW_S, 3),
                "bandwidth_kbps": BANDWIDTH_KBPS,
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
            "model": "facebook/encodec_32khz",
            "model_dir": "models/encodec32k",
            "note": "non-generative codec; MONO model, delivery is dual-mono; 48 kHz sibling covers joint stereo",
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
