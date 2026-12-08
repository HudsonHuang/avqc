"""Analyse the HunyuanVideo-Foley DAC-VAE 48 kHz round-trip.

Two modes from ``scripts/recon_hunyuan48k.py``:
* ``delivered``   — mono decode duplicated to L/R (what the model actually ships);
* ``per_channel`` — diagnostic: encode L/R independently and reassemble.

Produces data/recon_hunyuan48k/report.json with both modes and a 48 kHz-class
comparison against Encodec 48k (data/recon_encodec48k/report.json).

    python scripts/hunyuan48k_report.py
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

from avqc.metrics.stereo import (  # noqa: E402
    align_pair,
    ild_per_band,
    interchannel_coherence_per_band,
    ipd_per_band,
    itd_lag,
    mid_side_snr,
    stereo_decorrelation,
)
from avqc.pipeline import analyze_pair  # noqa: E402

MODES = {
    "delivered": os.path.join(ROOT, "data/recon_hunyuan48k"),
    "per_channel": os.path.join(ROOT, "data/recon_hunyuan48k_pc"),
}
HIGH = ("2000-4000", "4000-8000")
ITD_BANDS = ("62.5-125", "125-250", "250-500", "500-1000")
ILD_BANDS = ("2000-4000", "4000-8000", "8000-14000")


def summarize(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min": float(min(vals)),
            "median": float(st.median(vals)), "max": float(max(vals))}


def load(path):
    audio, sr = sf.read(path, always_2d=True)
    return audio.T.astype(np.float64), sr


def rms(x):
    return float(np.sqrt(np.mean(x**2) + 1e-30))


def analyse_pair_dir(dir_path: str) -> list:
    rows = []
    for rec_path in sorted(glob.glob(os.path.join(dir_path, "*", "rec.wav"))):
        ref_path = os.path.join(os.path.dirname(rec_path), "ref.wav")
        rep = analyze_pair(ref_path, rec_path)
        ref, sr = load(ref_path)
        rec, _ = load(rec_path)
        ref_a, rec_a, align = align_pair(ref, rec, sr)
        decorr = stereo_decorrelation(ref_a, rec_a, sr)
        ipd = ipd_per_band(ref_a, rec_a, sr)
        ild = ild_per_band(ref_a, rec_a, sr)
        ms = mid_side_snr(ref_a, rec_a)
        itd = itd_lag(ref_a, rec_a, sr)
        side_ref = ref_a[0] - ref_a[1]
        side_rec = rec_a[0] - rec_a[1]
        side_energy = 10.0 * np.log10((rms(side_rec) ** 2 + 1e-30) / (rms(side_ref) ** 2 + 1e-30))
        rows.append({
            "track": os.path.basename(os.path.dirname(rec_path)),
            "score_audio": rep.score_audio,
            "score_audio_pair": rep.score_audio_pair,
            "flags": list(rep.flags),
            "pair_flags": list(rep.pair_flags),
            "snr_db": rep.metrics["snr"]["value"],
            "correlation": rep.metrics["correlation"]["value"],
            "mel_db": rep.metrics["mel_distance"]["value"],
            "mid_side": ms,
            "side_energy_ratio_db": None if side_rec.max() == 0 and side_ref.max() != 0
            else float(side_energy),
            "decorr": decorr,
            "ipd": ipd,
            "ild": ild,
            "itd": itd,
        })
    return rows


def aggregate(rows: list) -> dict:
    ratios = {b: [r["decorr"]["bands"][b]["ratio"] for r in rows
                  if r["decorr"]["bands"].get(b, {}).get("ratio") is not None] for b in HIGH}
    ipd_ok = {b: [r["ipd"][b]["mae_deg"] for r in rows
                  if r["ipd"].get(b, {}).get("status") == "ok"] for b in HIGH}
    dec = {f: sum(1 for r in rows if f in r["pair_flags"]) for f in ("stereo_decorrelated",)}
    side_energy = summarize([r["side_energy_ratio_db"] for r in rows])
    return {
        "n": len(rows),
        "score_audio": summarize([r["score_audio"] for r in rows]),
        "score_audio_pair": summarize([r["score_audio_pair"] for r in rows]),
        "snr_db": summarize([r["snr_db"] for r in rows]),
        "correlation": summarize([r["correlation"] for r in rows]),
        "mel_db": summarize([r["mel_db"] for r in rows]),
        "mid_snr_db": summarize([r["mid_side"]["mid_snr_db"] for r in rows]),
        "side_snr_db": summarize([r["mid_side"]["side_snr_db"] for r in rows]),
        "gap_db": summarize([r["mid_side"]["gap_db"] for r in rows]),
        "side_energy_ratio_db": side_energy,
        "coherence_ratio_2_4k": summarize(ratios["2000-4000"]),
        "coherence_ratio_4_8k": summarize(ratios["4000-8000"]),
        "ipd_mae_4_8k": summarize(ipd_ok["4000-8000"]),
        "ild_mae_itd_group": summarize([
            st.median([r["ild"][b]["mae_db"] for b in ITD_BANDS if b in r["ild"]]) for r in rows]),
        "ild_mae_ild_group": summarize([
            st.median([r["ild"][b]["mae_db"] for b in ILD_BANDS if b in r["ild"]]) for r in rows]),
        "itd_delta_us": summarize([abs(r["itd"]["delta_us"]) for r in rows]),
        "stereo_decorrelated_tracks": dec["stereo_decorrelated"],
        "near_dual_mono_tracks": sum(1 for r in rows if "near_dual_mono" in r["flags"]),
        "dual_mono_tracks": sum(1 for r in rows if "dual_mono" in r["flags"]),
    }


def encodec_aggregate() -> dict:
    path = os.path.join(ROOT, "data/recon_encodec48k/report.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["aggregate"]


def fmt(summary, digits=2, suffix=""):
    if not summary or summary.get("n", 0) == 0:
        return "n/a"
    return f"{summary['median']:.{digits}f}{suffix}"


def main() -> int:
    out = {"modes": {}, "run": {}}
    for mode, dir_path in MODES.items():
        rows = analyse_pair_dir(dir_path)
        out["modes"][mode] = {"rows": rows, "aggregate": aggregate(rows)}
        run_path = os.path.join(dir_path, "run.json")
        if os.path.exists(run_path):
            with open(run_path, "r", encoding="utf-8") as f:
                out["run"][mode] = json.load(f).get("structure", {})

    enc = encodec_aggregate()
    out["encodec48k"] = enc

    print("| 模式 | n | mel-L1 dB | side SNR dB | gap dB | 4–8k 相干比 | IPD MAE 4–8k | side 能量比 dB | score_audio_pair | 脱钩 flag | near_dual_mono / dual_mono |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for mode in ("delivered", "per_channel"):
        a = out["modes"][mode]["aggregate"]
        print(f"| Hunyuan {mode} | {a['n']} | {fmt(a['mel_db'])} | {fmt(a['side_snr_db'])} | "
              f"{fmt(a['gap_db'])} | {fmt(a['coherence_ratio_4_8k'], 3)} | {fmt(a['ipd_mae_4_8k'], 1)} | "
              f"{fmt(a['side_energy_ratio_db'])} | {fmt(a['score_audio_pair'], 1)} | "
              f"{a['stereo_decorrelated_tracks']}/{a['n']} | "
              f"{a['near_dual_mono_tracks']}/{a['n']} / {a['dual_mono_tracks']}/{a['n']} |")
    if enc:
        enc_rows = json.load(open(os.path.join(ROOT, "data/recon_encodec48k/report.json")))["per_track"]
        near = sum(1 for r in enc_rows if "near_dual_mono" in r["flags"])
        dual = sum(1 for r in enc_rows if "dual_mono" in r["flags"])
        side_energy = "n/a"
        side_path = os.path.join(ROOT, "data/fullmetrics/side_gap_analysis.json")
        if os.path.exists(side_path):
            side = json.load(open(side_path))["per_encoder"].get("Encodec48k", {})
            side_energy = fmt({"n": side.get("n", 0), "median": side.get("side_energy_ratio_db")}, 2)
        print(f"| Encodec 48k | {enc['n']} | {fmt(enc['mel_db'])} | {fmt(enc['side_snr_db'])} | "
              f"{fmt(enc['gap_db'])} | {fmt(enc['coherence_ratio']['4000-8000'], 3)} | "
              f"{fmt(enc['ipd_mae_deg_4_8k'], 1)} | {side_energy} | "
              f"{fmt(enc['score_audio_pair'], 1)} | 0/10 | {near}/10 (dual {dual}) |")

    path = os.path.join(ROOT, "data/recon_hunyuan48k/report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
