"""Mature-codec round-trip reference: Opus / AAC / MP3 at 128 kbps.

Purpose: an **absolute engineering reference** for the benchmark.  These are
not generative models; they are 20-year-old codecs whose stereo coupling and
delay handling are specified.  If our metrics cannot read a known-good codec
correctly, the benchmark itself is suspect.

Delay handling is explicit: every codec has priming/encoder delay.  The
container metadata (``initial_padding`` for libopus / aac) is read with
ffprobe, the decoded waveform's actual lag is measured by FFT cross-correlation
against the reference, and the applied trim (in samples) is recorded per track.
A residual lag > 150 ms aborts the run.

Stimulus: the same MUSDB 10-20 s window as every other product.  44.1 kHz refs
are bit-identical to ``data/recon_sa3/<track>/ref.wav``; Opus is analysed at
48 kHz (resampled with the documented 160/147 polyphase ratio).

    python scripts/recon_codecs.py                    # all three codecs
    python scripts/recon_codecs.py --codec opus128k   # one codec
    python scripts/recon_codecs.py --check-only       # stimulus check only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_SR = 44100
WINDOW_START_S = 10.0
WINDOW_S = 10.0
CANONICAL_REF = os.path.join(ROOT, "data/recon_sa3")
MAX_RESIDUAL_LAG_S = 0.150

CODECS = {
    "opus128k": {
        "label": "Opus 128 kbps", "encoder": "libopus", "ext": "opus",
        "decode_sr": 48000, "bitrate": "128k",
    },
    "aac128k": {
        "label": "AAC-LC 128 kbps", "encoder": "aac", "ext": "m4a",
        "decode_sr": 44100, "bitrate": "128k",
    },
    "mp3_128k": {
        "label": "MP3 128 kbps", "encoder": "libmp3lame", "ext": "mp3",
        "decode_sr": 44100, "bitrate": "128k",
    },
}


def run(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


def slice_window(audio: np.ndarray, sr: int, start_s: float, seconds: float) -> np.ndarray:
    start = int(round(start_s * sr))
    n = int(round(seconds * sr))
    if start + n > len(audio):
        raise ValueError(f"window {start_s}+{seconds}s exceeds audio of {len(audio)} samples")
    return audio[start:start + n]


def verify_same_stimulus(segment: np.ndarray, track: str, rate: int) -> dict:
    """Assert the segment is the same 10-20 s window as every other product."""
    ref_path = os.path.join(CANONICAL_REF, track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    if sr != SOURCE_SR:
        raise SystemExit(f"{track}: canonical ref is {sr} Hz, expected {SOURCE_SR}")
    expected = ref if rate == SOURCE_SR else resample_poly(ref, 160, 147, axis=0)
    n = min(len(segment), len(expected), len(ref))
    if rate == SOURCE_SR:
        diff = float(np.max(np.abs(segment[:n] - ref[:n])))
    else:
        diff = float(np.max(np.abs(segment[:n] - expected[:n])))
    if diff > 1e-4:
        raise SystemExit(f"{track}: stimulus mismatch vs recon_sa3 ref (maxabs {diff:.3g}); refusing to run")
    return {"ref_path": os.path.relpath(ref_path, ROOT), "overlap_samples": int(n), "maxabs_diff": diff}


def container_delay(path: str) -> dict:
    """Priming / start offset declared by the container (informational)."""
    out = run(["ffprobe", "-v", "error", "-show_streams", "-select_streams", "a:0",
               "-of", "json", path]).stdout.decode()
    info = json.loads(out)["streams"][0]
    return {
        "initial_padding": info.get("initial_padding"),
        "start_time": info.get("start_time"),
        "duration": info.get("duration"),
    }


def measure_lag(ref: np.ndarray, rec: np.ndarray) -> int:
    """FFT cross-correlation lag (samples) of rec relative to ref; positive = rec late.

    Both inputs are [samples, channels]; the mono downmix is used for the
    correlation.  (Calling ``rfft`` on the 2-D array would pad the *channel*
    axis to the FFT size and allocate terabytes, so the downmix is explicit.)
    """
    n = min(len(ref), len(rec))
    x = ref[:n].mean(axis=1) if ref.ndim > 1 else ref[:n]
    y = rec[:n].mean(axis=1) if rec.ndim > 1 else rec[:n]
    x = x - x.mean()
    y = y - y.mean()
    size = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)))
    lag = int(np.argmax(cc))
    if lag >= n:
        lag -= size
    return lag


def encode_decode(codec: dict, ref: np.ndarray, sr: int, tmpdir: str) -> tuple:
    ref_path = os.path.join(tmpdir, "ref.wav")
    enc_path = os.path.join(tmpdir, f"enc.{codec['ext']}")
    dec_path = os.path.join(tmpdir, "dec.wav")
    sf.write(ref_path, ref, sr)
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", ref_path,
         "-c:a", codec["encoder"], "-b:a", codec["bitrate"], "-ar", str(sr), "-ac", "2",
         "-map_metadata", "-1", enc_path])
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", enc_path,
         "-c:a", "pcm_s16le", "-ar", str(sr), "-ac", "2", dec_path])
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", enc_path,
         "-c:a", "pcm_s16le", "-ar", str(sr), "-ac", "2", dec_path])
    rec, dec_sr = sf.read(dec_path, always_2d=True)
    if dec_sr != sr:
        raise SystemExit(f"decoder returned {dec_sr} Hz, expected {sr}")
    return rec, enc_path, container_delay(enc_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--tracks", default=os.path.join(ROOT, "data/musdb10/tracks.json"))
    ap.add_argument("--codec", choices=sorted(CODECS), help="run one codec only")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    with open(args.tracks, "r", encoding="utf-8") as f:
        tracks = json.load(f)
    selected = [args.codec] if args.codec else sorted(CODECS)

    for key in selected:
        codec = CODECS[key]
        sr = codec["decode_sr"]
        out_dir = os.path.join(args.out_root, f"recon_{key}")
        os.makedirs(out_dir, exist_ok=True)
        rows = []
        for track in tracks:
            audio, in_sr = sf.read(os.path.join(ROOT, "data/musdb10", track, "mixture.wav"), always_2d=True)
            if in_sr != SOURCE_SR:
                raise SystemExit(f"{track}: source is {in_sr} Hz, expected {SOURCE_SR}")
            ref44 = slice_window(audio, in_sr, WINDOW_START_S, WINDOW_S)
            ref = ref44 if sr == SOURCE_SR else resample_poly(ref44, 160, 147, axis=0)
            check = verify_same_stimulus(ref, track, sr)
            if args.check_only:
                rows.append({"track": track, **check})
                print(f"[ok] {key} {track}: same window ({check['overlap_samples']} samples)")
                continue

            with tempfile.TemporaryDirectory() as tmpdir:
                rec_raw, enc_path, delay = encode_decode(codec, ref, sr, tmpdir)
            lag = measure_lag(ref, rec_raw)
            if abs(lag) > int(MAX_RESIDUAL_LAG_S * sr):
                raise SystemExit(f"{track}: residual lag {lag} samples exceeds {MAX_RESIDUAL_LAG_S}s; refusing")
            # apply the measured lag so ref and rec are sample-aligned from index 0
            if lag >= 0:
                rec = rec_raw[lag:]
            else:
                rec = rec_raw[:lag]
            n = min(len(ref), len(rec))
            ref_a, rec_a = ref[:n], rec[:n]
            if n < 0.95 * len(ref):
                raise SystemExit(f"{track}: decoded length {n} too short vs ref {len(ref)}")
            err = float(np.sqrt(np.mean((rec_a - ref_a) ** 2)))
            rms = float(np.sqrt(np.mean(ref_a ** 2)))
            row = {
                "track": track,
                "sample_rate": sr,
                "bitrate": codec["bitrate"],
                "container": delay,
                "measured_lag_samples": int(lag),
                "measured_lag_ms": round(lag / sr * 1000.0, 3),
                "lag_applied_samples": int(abs(lag)),
                "decoded_samples": int(len(rec_raw)),
                "aligned_samples": int(n),
                "waveform_snr_db": round(10.0 * np.log10(rms ** 2 / max(err, 1e-12) ** 2), 3),
                "stimulus_check": check,
            }
            out_track = os.path.join(out_dir, track)
            os.makedirs(out_track, exist_ok=True)
            sf.write(os.path.join(out_track, "ref.wav"), ref_a, sr)
            sf.write(os.path.join(out_track, "rec.wav"), rec_a, sr)
            rows.append(row)
            print(f"done {key} {track[:34]:34s} lag {lag:5d} samples  snr {row['waveform_snr_db']:6.2f} dB")

        meta = {
            "model": codec["label"],
            "encoder": codec["encoder"],
            "note": "mature engineering codec; absolute reference, not a generative model",
            "sample_rate": sr,
            "bitrate": codec["bitrate"],
            "delay_policy": "container metadata recorded; measured FFT lag applied; residual >150 ms aborts",
            "tracks": rows,
        }
        with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"wrote {os.path.relpath(os.path.join(out_dir, 'run.json'), ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
