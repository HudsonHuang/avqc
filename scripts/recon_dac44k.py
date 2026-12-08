"""DAC 44.1 kHz round-trip on the shared MUSDB 10-20 s window (44.1 kHz tier).

Structure first (from the checkpoint, not from the README): the HF
``descript/dac_44khz`` model is a **mono** codec — ``encoder.conv1.weight`` is
``[64, 1, 7]`` and ``decoder.conv2.weight`` is ``[1, 96, 7]``.  There is no
stereo joint path in this checkpoint, so the only way it can deliver stereo is
to encode L and R independently (2 encodes/track).  That is the same
structural mode as H3, which makes DAC a useful **capacity control**: same
"per-channel, no cross-channel constraint" architecture, much higher bitrate.

The script therefore runs the reference in per-channel delivery and records
that fact in ``run.json``.  It is a non-generative codec baseline; it does not
belong in the generative-VAE ranking.

Stimulus: exactly the MUSDB 10-20 s window used by H3 / SAO / SA3.  The check
asserts against ``data/recon_sa3/<track>/ref.wav`` (the 44.1 kHz canonical
window, itself bit-identical to the MUSDB mixture slice) before encoding.

    python scripts/recon_dac44k.py                # encode/decode + wavs
    python scripts/recon_dac44k.py --check-only   # stimulus check only

Output: data/recon_dac44k/<track>/{ref,rec}.wav + data/recon_dac44k/run.json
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
from transformers import DacModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_SR = 44100
WINDOW_START_S = 10.0
WINDOW_S = 10.0
MODEL_DIR = os.path.join(ROOT, "models/dac44k")
CANONICAL_REF = os.path.join(ROOT, "data/recon_sa3")  # same 10-20 s window, 44.1 kHz


def slice_window(audio: np.ndarray, sr: int, start_s: float, seconds: float) -> np.ndarray:
    """[samples, channels] -> the exact [start, start+seconds) window."""
    start = int(round(start_s * sr))
    n = int(round(seconds * sr))
    if start + n > len(audio):
        raise ValueError(f"window {start_s}+{seconds}s exceeds audio of {len(audio)} samples")
    return audio[start : start + n]


def verify_same_stimulus(segment: np.ndarray, track: str) -> dict:
    """Assert the segment is the same 10-20 s window as the other round-trips."""
    ref_path = os.path.join(CANONICAL_REF, track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    if sr != SOURCE_SR:
        raise SystemExit(f"{track}: canonical ref is {sr} Hz, expected {SOURCE_SR}")
    n = min(len(ref), len(segment))
    diff = float(np.max(np.abs(segment[:n] - ref[:n]))) if n else float("inf")
    if diff > 1e-4:
        raise SystemExit(f"{track}: stimulus mismatch vs recon_sa3 ref (maxabs {diff:.3g}); refusing to run")
    return {"ref_path": os.path.relpath(ref_path, ROOT), "overlap_samples": int(n), "maxabs_diff": diff}


def channel_evidence(model: DacModel) -> dict:
    """Read the channel count off the first encoder / last decoder conv.

    ``transformers`` stores weight-norm as a plain ``weight`` tensor, so the
    shapes are directly readable (unlike the descript ``dac`` package's
    ``weight_v``).
    """
    enc = tuple(model.encoder.conv1.weight.shape)  # (out, in, k)
    dec = tuple(model.decoder.conv2.weight.shape)
    in_ch, out_ch = int(enc[1]), int(dec[0])
    return {
        "encoder_first_conv_shape": list(enc),
        "decoder_last_conv_shape": list(dec),
        "in_channels": in_ch,
        "out_channels": out_ch,
        "io_channels": in_ch,
        "stereo_structure": "mono codec (per-channel delivery: 2 encodes/track)" if in_ch == 1 else "joint stereo",
    }


def encode_decode_channel(model: DacModel, channel: np.ndarray) -> tuple:
    """Mono round-trip for one channel; returns (rec, latent_shape, codes_shape)."""
    x = torch.from_numpy(np.asarray(channel, dtype=np.float32))[None, None]
    with torch.no_grad():
        enc = model.encode(x)
        out = model.decode(audio_codes=enc.audio_codes)
    rec = out.audio_values[0].numpy()
    return rec, list(enc.quantized_representation.shape), list(enc.audio_codes.shape)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/recon_dac44k"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)

    model = None
    structure = {}
    if not args.check_only:
        model = DacModel.from_pretrained(MODEL_DIR, local_files_only=True).eval()
        structure = channel_evidence(model)
        structure.update({
            "evidence": f"encoder.conv1.weight {structure['encoder_first_conv_shape']}, "
                        f"decoder.conv2.weight {structure['decoder_last_conv_shape']}",
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "sample_rate": int(model.config.sampling_rate),
            "hop_length": int(model.config.hop_length),
            "n_codebooks": int(model.config.n_codebooks),
            "codebook_size": int(model.config.codebook_size),
            "latent_dim": int(model.config.hidden_size),
        })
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

        t0 = time.time()
        chans, latents, codes = [], [], []
        for c in range(segment.shape[1]):
            rec_c, lat, cod = encode_decode_channel(model, segment[:, c])
            chans.append(rec_c)
            latents.append(lat)
            codes.append(cod)
        n = min(len(c) for c in chans + [segment[:, 0]])
        rec = np.stack([c[:n] for c in chans], axis=1).astype(np.float32)
        ref = segment[:n].astype(np.float32)

        err = float(np.sqrt(np.mean((rec - ref) ** 2)))
        rms = float(np.sqrt(np.mean(ref**2)))
        row = {
            "track": track,
            "source_sr": SOURCE_SR,
            "window_start_s": WINDOW_START_S,
            "window_s": WINDOW_S,
            "latent_shape_per_channel": latents[0],
            "codes_shape_per_channel": codes[0],
            "latent_frame_rate_hz": round(latents[0][-1] / WINDOW_S, 3),
            "delivery": "per-channel (mono codec, L and R encoded independently)",
            "waveform_snr_db": round(10.0 * np.log10(rms**2 / max(err, 1e-12) ** 2), 3),
            "seconds": round(time.time() - t0, 2),
            "stimulus_check": check,
        }
        out_dir = os.path.join(args.out, track)
        os.makedirs(out_dir, exist_ok=True)
        sf.write(os.path.join(out_dir, "ref.wav"), ref, SOURCE_SR)
        sf.write(os.path.join(out_dir, "rec.wav"), rec, SOURCE_SR)
        rows.append(row)
        print(f"done {track[:40]} latent {latents[0]} snr {row['waveform_snr_db']:.2f} dB")

    frame_rate = (rows[0]["latent_frame_rate_hz"] if rows and "latent_frame_rate_hz" in rows[0] else None)
    bitrate_kbps = None
    if structure:
        bits_per_frame = structure["n_codebooks"] * np.log2(structure["codebook_size"])
        bitrate_kbps = round(float(bits_per_frame * SOURCE_SR / structure["hop_length"]) / 1000.0, 2)
    meta = {
        "model": "descript/dac_44khz (HF)",
        "model_dir": "models/dac44k",
        "note": "non-generative codec baseline; MONO codec, stereo delivery is two independent "
                "per-channel encodes — same structural mode as H3, usable as a capacity control",
        "structure": {**structure, "bitrate_kbps_per_channel": bitrate_kbps,
                      "bitrate_kbps_stereo_pair": None if bitrate_kbps is None else round(bitrate_kbps * 2, 2)},
        "tracks": rows,
    }
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(os.path.join(args.out, 'run.json'), ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
