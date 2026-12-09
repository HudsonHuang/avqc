"""EnCodec 48 kHz, 2x2 decomposition: {stereo, dual-mono input} x {3, 24} kbps.

Question: the earlier comparison "EnCodec 32k mono 2.2 kbps (SNR 3.94) vs
EnCodec 48k stereo 24 kbps (side SNR 7.00)" changes channel count, bitrate AND
model at once.  Feeding the *same* 48 kHz stereo model a dual-mono input keeps
model, bitrate and sample rate fixed and removes only the stereo content.  The
3 kbps cells add the bitrate axis inside the same model, so the two factors are
separated within one architecture:

    stereo 24k -> dual-mono 24k   : effect of the signal carrying no stereo
    stereo 24k -> stereo  3k      : effect of 8x lower bitrate
    (and the two cross terms)

Stimulus: the same MUSDB 10-20 s window as every other product, asserted
against ``data/recon_sao/<track>/ref.wav`` at 44.1 kHz, then resampled to 48 kHz.
The dual-mono reference is ``(L+R)/2`` duplicated; it is a *derived* reference,
so every output records ``ref_kind``.

    python scripts/recon_encodec48k_dualmode.py
    python scripts/recon_encodec48k_dualmode.py --check-only

Output: data/recon_encodec48k_dualmode/<cell>/<track>/{ref,rec}.wav + run.json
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.recon_encodec48k import (  # noqa: E402
    ROOT,
    SOURCE_SR,
    TARGET_SR,
    WINDOW_S,
    WINDOW_START_S,
    resample_ratio,
    slice_window,
    to_target_rate,
    verify_same_stimulus,
)

from transformers import EncodecModel  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "models/encodec48k")
OUT_DEFAULT = os.path.join(ROOT, "data/recon_encodec48k_dualmode")
CELLS = [
    # name, input kind, bandwidth kbps
    ("stereo_24k", "stereo", 24.0),
    ("dualmode_24k", "dual_mono", 24.0),
    ("stereo_3k", "stereo", 3.0),
    ("dualmode_3k", "dual_mono", 3.0),
]


def make_dual_mono(ref: np.ndarray) -> np.ndarray:
    """(L+R)/2 duplicated to both channels: a deliverable mono signal."""
    mono = ref.mean(axis=1, keepdims=True)
    return np.repeat(mono, 2, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--tracks-subset", default=None, help="comma-separated track names for a smoke run")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    if args.tracks_subset:
        wanted = [t.strip() for t in args.tracks_subset.split(",")]
        tracks = [t for t in tracks if t in wanted]
        if not tracks:
            raise SystemExit("no track matched --tracks-subset")

    model = None if args.check_only else EncodecModel.from_pretrained(MODEL_DIR).eval()
    structure = {}
    if model is not None:
        conv1 = tuple(model.encoder.layers[0].conv.weight.shape)
        structure = {
            "stereo_structure": "joint" if conv1[1] == model.config.audio_channels else "per-channel",
            "evidence": f"encoder.layers.0.conv.weight shape {list(conv1)} (in_channels={conv1[1]})",
            "audio_channels": int(model.config.audio_channels),
            "target_bandwidths": list(model.config.target_bandwidths),
            "num_quantizers": int(model.quantizer.num_quantizers),
            "codebook_size": int(model.quantizer.codebook_size),
            "hop_length": int(model.config.hop_length) if getattr(model.config, "hop_length", None) else None,
        }
        print(f"structure: {structure['stereo_structure']} — {structure['evidence']}")
        print(f"target_bandwidths: {structure['target_bandwidths']}")

    payload = {"model": "facebook/encodec_48khz", "model_dir": "models/encodec48k",
               "note": ("2x2 decomposition on one model: input kind x bitrate. "
                        "dual-mono reference = (L+R)/2 duplicated."),
               "structure": structure, "cells": {}}
    for cell, input_kind, bandwidth in CELLS:
        cell_rows = []
        for track in tracks:
            audio, sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
            if sr != SOURCE_SR:
                raise SystemExit(f"{track}: source is {sr} Hz, expected {SOURCE_SR}")
            segment = slice_window(audio, sr, WINDOW_START_S, WINDOW_S)
            check = verify_same_stimulus(segment, track)
            if args.check_only:
                cell_rows.append({"track": track, **check})
                continue
            ref48 = to_target_rate(segment, SOURCE_SR, TARGET_SR)
            ref = ref48 if input_kind == "stereo" else make_dual_mono(ref48)
            x = torch.from_numpy(ref.T)[None]
            t0 = time.time()
            with torch.no_grad():
                out = model(x, bandwidth=bandwidth)
            rec = out.audio_values[0].numpy().T
            n = min(len(rec), len(ref))
            rec, ref = rec[:n], ref[:n]
            err = float(np.sqrt(np.mean((rec - ref) ** 2)))
            rms = float(np.sqrt(np.mean(ref ** 2)))
            out_dir = os.path.join(args.out, cell, track)
            os.makedirs(out_dir, exist_ok=True)
            sf.write(os.path.join(out_dir, "ref.wav"), ref, TARGET_SR)
            sf.write(os.path.join(out_dir, "rec.wav"), rec, TARGET_SR)
            row = {
                "track": track,
                "ref_kind": input_kind,
                "bandwidth_kbps": bandwidth,
                "source_sr": SOURCE_SR,
                "target_sr": TARGET_SR,
                "window_start_s": WINDOW_START_S,
                "window_s": WINDOW_S,
                "resample": {"up": resample_ratio(SOURCE_SR, TARGET_SR)[0],
                             "down": resample_ratio(SOURCE_SR, TARGET_SR)[1],
                             "method": "scipy.signal.resample_poly (Kaiser-windowed sinc, beta=5.0)"},
                "latent_frame_rate_hz": round(out.audio_codes.shape[-1] / WINDOW_S, 3),
                "codes_shape": list(out.audio_codes.shape),
                "waveform_snr_db": round(10.0 * np.log10(rms**2 / max(err, 1e-12) ** 2), 3),
                "seconds": round(time.time() - t0, 2),
                "stimulus_check": check,
            }
            cell_rows.append(row)
            print(f"[{cell:13s}] {track[:36]:36s} snr {row['waveform_snr_db']:6.2f} dB  "
                  f"{row['seconds']:.1f}s", flush=True)
        payload["cells"][cell] = {"input_kind": input_kind, "bandwidth_kbps": bandwidth,
                                  "tracks": cell_rows}
        print(f"--- {cell}: {len(cell_rows)} tracks", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(os.path.join(args.out, 'run.json'), ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
