"""Evaluate side-SNR gap as a stereo-narrowing criterion (no flag yet).

The gap (mid SNR - side SNR) grows when a codec damages the difference signal,
but it also grows when a clip simply has little stereo content to begin with.
This script quantifies that confound and tests normalisations across the four
round-trip sets (H3 / SAO / SA3 / Encodec 48k).

    python scripts/side_gap_analysis.py
"""

from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avqc.metrics.stereo import align_pair, mid_side_snr  # noqa: E402

SETS = {
    "H3": "data/recon10_1020",
    "SAO": "data/recon_sao",
    "SA3": "data/recon_sa3",
    "Encodec48k": "data/recon_encodec48k",
}


def load(path):
    audio, sr = sf.read(path, always_2d=True)
    return audio.T.astype(np.float64), sr


def rms(x):
    return float(np.sqrt(np.mean(x**2)) + 1e-30)


def analyse_pair(ref_path, rec_path):
    ref, sr = load(ref_path)
    rec, _ = load(rec_path)
    ref, rec, _ = align_pair(ref, rec, sr)
    mid_ref, side_ref = ref[0] + ref[1], ref[0] - ref[1]
    mid_rec, side_rec = rec[0] + rec[1], rec[0] - rec[1]
    ms = mid_side_snr(ref, rec)
    mid_snr = ms["mid_snr_db"]
    side_snr = ms["side_snr_db"]
    side_content_db = 10.0 * np.log10((rms(side_ref) ** 2 + 1e-30) / (rms(mid_ref) ** 2 + 1e-30))
    gap = mid_snr - side_snr
    corr = float(np.corrcoef(side_ref, side_rec)[0, 1]) if np.std(side_ref) > 1e-12 else float("nan")
    return {
        "sr": sr,
        "side_content_db": float(side_content_db),
        "mid_snr_db": mid_snr,
        "side_snr_db": side_snr,
        "gap_db": gap,
        "gap_frac": gap / max(mid_snr, 1e-9),
        "side_energy_ratio_db": 10.0 * np.log10((rms(side_rec) ** 2 + 1e-30) / (rms(side_ref) ** 2 + 1e-30)),
        "side_corr": corr,
    }


def med(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(st.median(vals)) if vals else float("nan")


def corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]
    if len(pairs) < 3:
        return float("nan")
    x, y = zip(*pairs)
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    rows = []
    for enc, rel in SETS.items():
        for rec_path in sorted(glob.glob(os.path.join(ROOT, rel, "*", "rec.wav"))):
            ref_path = os.path.join(os.path.dirname(rec_path), "ref.wav")
            if not os.path.exists(ref_path):
                continue
            r = analyse_pair(ref_path, rec_path)
            r.update({"encoder": enc, "track": os.path.basename(os.path.dirname(rec_path))})
            rows.append(r)

    out = {"rows": rows, "per_encoder": {}}
    print("| 数据集 | n | side 含量 dB 中位 | gap dB 中位 | gap/中 SNR | side 能量比 dB | side 相关 |")
    print("|---|---|---|---|---|---|---|")
    for enc in SETS:
        sub = [r for r in rows if r["encoder"] == enc]
        out["per_encoder"][enc] = {
            "n": len(sub),
            "side_content_db": med([r["side_content_db"] for r in sub]),
            "gap_db": med([r["gap_db"] for r in sub]),
            "gap_frac": med([r["gap_frac"] for r in sub]),
            "side_energy_ratio_db": med([r["side_energy_ratio_db"] for r in sub]),
            "side_corr": med([r["side_corr"] for r in sub]),
            "corr_gap_vs_side_content": corr([r["gap_db"] for r in sub],
                                             [r["side_content_db"] for r in sub]),
        }
        e = out["per_encoder"][enc]
        print(f"| {enc} | {len(sub)} | {e['side_content_db']:.2f} | {e['gap_db']:.2f} | "
              f"{e['gap_frac']:.3f} | {e['side_energy_ratio_db']:.2f} | {e['side_corr']:.3f} |")

    out["confound"] = {
        "corr_gap_vs_side_content_all": corr([r["gap_db"] for r in rows],
                                             [r["side_content_db"] for r in rows]),
        "corr_gap_frac_vs_side_content_all": corr([r["gap_frac"] for r in rows],
                                                  [r["side_content_db"] for r in rows]),
        "corr_side_energy_ratio_vs_side_content_all": corr([r["side_energy_ratio_db"] for r in rows],
                                                           [r["side_content_db"] for r in rows]),
    }
    print("\n混淆检验（全部 %d 条）：" % len(rows))
    for k, v in out["confound"].items():
        print(f"  {k} = {v:.3f}")

    path = os.path.join(ROOT, "data/fullmetrics/side_gap_analysis.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
