#!/usr/bin/env python3
"""Build comparison figures for the MAGI-2 sample set (native sample rate).

Outputs:
  docs/figs/magi2_spectra_grid.png  - per-clip spectrograms, full Nyquist
  docs/figs/magi2_spectra_psd.png   - overlaid long-term spectra + detected cliffs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

from avqc.backend import welch_psd  # noqa: E402
from avqc.io import decode_audio  # noqa: E402
from avqc.metrics.artifacts import detect_spectral_banding  # noqa: E402
from avqc.metrics.bandwidth import effective_bandwidth  # noqa: E402

CLIPS = [
    ("magi2_15s_720p", "15.0 s · 720p25 · sparse"),
    ("magi2_16s_1080p_30fps", "16.9 s · 1080p30 · dense"),
    ("magi2_29s_1080p_a", "29.8 s · 1080p25 · music-ish"),
    ("magi2_29s_1080p_b", "29.8 s · 1080p25 · sparse"),
]
COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706"]


def load(path: Path):
    audio, sr = decode_audio(str(path), channels=2)
    return audio.mean(axis=0), sr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="examples/magi2")
    parser.add_argument("--out", default="docs/figs")
    args = parser.parse_args()
    in_dir, out_dir = Path(args.input), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = {}
    for stem, _ in CLIPS:
        audio, sr = load(in_dir / f"{stem}.mp4")
        cache[stem] = (audio, sr)

    # --- Figure 1: spectrogram grid, full Nyquist -------------------------
    fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=False)
    for ax, (stem, label), color in zip(axes, CLIPS, COLORS):
        audio, sr = cache[stem]
        f, t, S = spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536, mode="magnitude")
        Sdb = 20 * np.log10(S + 1e-12)
        mesh = ax.pcolormesh(t, f, Sdb, cmap="magma", vmin=-120, vmax=-55, shading="auto")
        bw = effective_bandwidth(cache[stem][0][None, :], sr)
        ax.axhline(bw["cutoff_hz"], color="#34d399", ls="--", lw=1.2)
        ax.set_ylim(0, sr / 2)
        ax.set_ylabel("Hz")
        ax.set_title(f"{stem}  ({label}, {sr} Hz native, Nyquist {sr/2:.0f} Hz)", fontsize=10)
        ax.set_xlim(0, audio.size / sr)
    axes[-1].set_xlabel("time (s)")
    fig.colorbar(mesh, ax=axes, label="magnitude (dB)", pad=0.01)
    fig.suptitle("MAGI-2 sample spectrograms (0 – Nyquist; green dashed = detected codec cliff)", y=0.995)
    fig.savefig(out_dir / "magi2_spectra_grid.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: overlaid long-term spectra ----------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    peaks_30 = None
    for (stem, label), color in zip(CLIPS, COLORS):
        audio, sr = cache[stem]
        psd = welch_psd(audio, 8192, backend="numpy")
        freqs = np.fft.rfftfreq(8192, d=1.0 / sr)
        psd_db = 10 * np.log10(np.maximum(psd, 1e-20))
        ax.plot(freqs, psd_db, lw=0.9, color=color, label=f"{stem} ({label})")
        bw = effective_bandwidth(audio[None, :], sr)
        ax.axvline(bw["cutoff_hz"], color=color, ls="--", lw=0.9, alpha=0.8)
        if stem == "magi2_16s_1080p_30fps":
            peaks_30 = detect_spectral_banding(audio[None, :], sr)
    if peaks_30:
        for p in peaks_30["narrowband_peaks"]:
            ax.axvline(p["freq_hz"], color="#f59e0b", ls=":", lw=0.9, alpha=0.75)
        ax.plot([], [], color="#f59e0b", ls=":", label="30 fps: narrowband peaks (warning)")
    ax.set_xlim(0, 22050)
    ax.set_ylim(-140, -30)
    ax.set_xlabel("frequency (Hz)   [native 44.1 kHz files → Nyquist 22.05 kHz]")
    ax.set_ylabel("PSD (dB)")
    ax.set_title("MAGI-2 long-term spectra — all four clips end in a hard cliff at 15–16 kHz (AAC 128 kbps delivery)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "magi2_spectra_psd.png", dpi=130)
    plt.close(fig)

    print("wrote", out_dir / "magi2_spectra_grid.png")
    print("wrote", out_dir / "magi2_spectra_psd.png")


if __name__ == "__main__":
    main()
