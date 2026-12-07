#!/usr/bin/env python3
"""Per-clip forensic audit: waveform, spectrogram, long-term spectrum, band stats.

Dev-only script (matplotlib is not a runtime dependency).  It runs the same
metrics as the library but plots the evidence at the file's **native sample
rate** — no resampling by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from avqc.backend import welch_psd  # noqa: E402
from avqc.io import decode_audio, probe  # noqa: E402
from avqc.metrics.artifacts import detect_spectral_banding  # noqa: E402
from avqc.metrics.bandwidth import effective_bandwidth  # noqa: E402


def analyze(path: Path, out_dir: Path) -> dict:
    info = probe(str(path))
    audio, sr = decode_audio(str(path), channels=2, native_sample_rate=info.sample_rate)
    mono = audio.mean(axis=0)
    dur = mono.size / sr
    t = np.arange(mono.size) / sr
    nyq = sr / 2.0

    nperseg = 8192
    psd = welch_psd(mono, nperseg, backend="numpy")
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / sr)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-20))
    bw = effective_bandwidth(audio, sr, bit_rate=info.extra.get("audio_bit_rate"))
    banding = detect_spectral_banding(audio, sr)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1, 1.2, 1]})
    ax = axes[0]
    ax.plot(t, audio[0], lw=0.4, label="L", color="#2563eb")
    ax.plot(t, audio[1], lw=0.4, label="R", color="#dc2626", alpha=0.7)
    ax.set_xlim(0, dur)
    ax.set_ylabel("amplitude")
    ax.set_title(
        f"{path.name} — {info.width}x{info.height} {info.fps:.0f}fps {dur:.2f}s | "
        f"{info.audio_codec} {sr}Hz {info.channels}ch (native, no resample)"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.specgram(mono, NFFT=2048, Fs=sr, noverlap=1536, cmap="magma", vmin=-120, vmax=-20)
    ax.set_ylim(0, nyq)
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(freqs, psd_db, lw=0.8, color="#111827")
    if bw.get("cutoff_hz", 0) > 0:
        ax.axvline(bw["cutoff_hz"], color="#059669", ls="--", lw=1,
                   label=f"detected cliff: {bw['cutoff_hz']/1000:.1f} kHz")
    for p in banding["narrowband_peaks"][:6]:
        ax.axvline(p["freq_hz"], color="#f59e0b", ls=":", lw=0.8, alpha=0.7)
    ax.set_xlim(0, nyq)
    ax.set_ylim(max(-140, float(np.median(psd_db[2500:])) - 70), float(np.max(psd_db)) + 5)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD (dB)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    png = out_dir / f"{path.stem}.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)

    rms = np.sqrt(np.mean(mono.astype(np.float64) ** 2))
    return {
        "png": str(png),
        "info": info.to_dict(),
        "native_sample_rate": sr,
        "duration_s": round(dur, 3),
        "rms_dbfs": round(float(20 * np.log10(rms + 1e-20)), 2),
        "bandwidth": bw,
        "banding": {
            "flag": banding["flag"],
            "periodic_hf_burst": banding["periodic_hf_burst"],
            "hf_noise_flatness": banding["hf_noise_flatness"],
            "peaks": banding["narrowband_peaks"][:6],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="reports/audit")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.input).glob("*.mp4")) + sorted(Path(args.input).glob("*.mov"))
    report = {}
    for path in files:
        print("analyzing", path.name)
        try:
            report[path.name] = analyze(path, out_dir)
        except Exception as exc:  # noqa: BLE001
            report[path.name] = {"error": str(exc)}
    (out_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, s in report.items():
        print("=" * 70)
        print(name)
        if "error" in s:
            print("  ERROR", s["error"])
            continue
        print("  native sr:", s["native_sample_rate"], "Hz | RMS", s["rms_dbfs"], "dBFS")
        print("  bandwidth:", s["bandwidth"]["bandwidth_hz"], s["bandwidth"]["method"],
              "| cliff:", s["bandwidth"]["cutoff_hz"])
        print("  banding:", s["banding"]["flag"], s["banding"]["periodic_hf_burst"],
              "| flat", s["banding"]["hf_noise_flatness"])
        for p in s["banding"]["peaks"]:
            print("    peak", p["freq_hz"], "Hz excess", p["excess_db"], "harmonic", p["harmonic"])


if __name__ == "__main__":
    main()
