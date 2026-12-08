"""Product-level reconstruction table from ``avqc compare`` outputs.

Reads the per-pair compare JSONs, prints one row per encoder/analysis-rate with
n / min / median / max for waveform SNR, correlation and log-mel distance, and
writes the same rows to JSON.  Reconstruction metrics only; full screening
metrics live in ``scripts/full_metric_report.py``.

    python scripts/recon_table.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAIRS = {
    "h3_32k_1020": {
        "label": "H3 AudioVAE @32 kHz (10-20 s window)",
        "path": "data/recon10_1020/compare_h3.json",
    },
    "sao_32k_1020": {
        "label": "SAO 1.0 VAE @32 kHz (10-20 s window, common rate)",
        "path": "data/recon_sao_32k/compare_sao_32k.json",
    },
    "sa3_44k_1020": {
        "label": "SA3 SAME codec @44.1 kHz (10-20 s window)",
        "path": "data/recon_sa3/compare_sa3.json",
    },
    "sao_44k_1020": {
        "label": "SAO 1.0 VAE @44.1 kHz (native)",
        "path": "data/recon_sao/compare_sao.json",
    },
    "h3_32k_20pct": {
        "label": "H3 AudioVAE @32 kHz (20% offset window, superseded)",
        "path": "data/recon10/compare_h3.json",
    },
}


def summarize(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": float(v.min()),
            "median": float(np.median(v)), "max": float(v.max())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(ROOT, "data/recon_aligned/recon_table.json"))
    args = ap.parse_args()

    rows = []
    for key, spec in PAIRS.items():
        path = os.path.join(ROOT, spec["path"])
        if not os.path.exists(path):
            print(f"skip {key}: {spec['path']} missing")
            continue
        with open(path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        snr = [e["metrics"]["snr"]["value"] for e in entries]
        r = [e["metrics"]["correlation"]["value"] for e in entries]
        mel = [e["metrics"]["mel_distance"]["value"] for e in entries]
        struct = [e["metrics"]["structure"]["value"] for e in entries]
        rows.append({
            "key": key,
            "label": spec["label"],
            "n": len(entries),
            "structure_mismatches": int(sum(struct)),
            "snr_db": summarize(snr),
            "correlation": summarize(r),
            "mel_distance_db": summarize(mel),
        })

    doc = {"source": {k: v["path"] for k, v in PAIRS.items()}, "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    print("\n| 编码器 / 口径 | n | 结构错 | SNR 中位 (min–max) dB | r 中位 (min–max) | mel 中位 (min–max) dB |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        s, r, m = row["snr_db"], row["correlation"], row["mel_distance_db"]
        print(
            f"| {row['label']} | {row['n']} | {row['structure_mismatches']} | "
            f"{s['median']:.2f} ({s['min']:.2f}–{s['max']:.2f}) | "
            f"{r['median']:.3f} ({r['min']:.3f}–{r['max']:.3f}) | "
            f"{m['median']:.2f} ({m['min']:.2f}–{m['max']:.2f}) |"
        )
    print(f"\nwrote {os.path.relpath(args.out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
