"""Analyse the Encodec 48 kHz round-trip: scores, flags, band stereo metrics.

Reads data/recon_encodec48k/(ref,rec).wav, runs the pair scoring path
(analyze_pair) and the band stereo metrics, then writes
data/recon_encodec48k/report.json and prints markdown tables for the report.

    python scripts/encodec48k_report.py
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

DATA = os.path.join(ROOT, "data/recon_encodec48k")
HIGH = ("2000-4000", "4000-8000")
ITD_BANDS = ("62.5-125", "125-250", "250-500", "500-1000")
ILD_BANDS = ("2000-4000", "4000-8000", "8000-14000")


def summarize(values) -> dict:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min": float(min(vals)),
            "median": float(st.median(vals)), "max": float(max(vals))}


def load(path):
    audio, sr = sf.read(path, always_2d=True)
    return audio.T.astype(np.float64), sr


def analyse_pair_dir(track_dir: str) -> dict:
    ref_path = os.path.join(track_dir, "ref.wav")
    rec_path = os.path.join(track_dir, "rec.wav")
    rep = analyze_pair(ref_path, rec_path)
    ref, sr = load(ref_path)
    rec, _ = load(rec_path)
    ref_a, rec_a, align = align_pair(ref, rec, sr)
    decorr = stereo_decorrelation(ref_a, rec_a, sr)
    ipd = ipd_per_band(ref_a, rec_a, sr)
    ild = ild_per_band(ref_a, rec_a, sr)
    coh_ref = interchannel_coherence_per_band(ref_a, sr)
    coh_rec = interchannel_coherence_per_band(rec_a, sr)
    ms = mid_side_snr(ref_a, rec_a)
    itd = itd_lag(ref_a, rec_a, sr)
    m = {k: v for k, v in rep.metrics.items()}
    return {
        "track": os.path.basename(track_dir),
        "sample_rate": sr,
        "align_lag_samples": align["lag_samples"],
        "score_audio": rep.score_audio,
        "score_audio_pair": rep.score_audio_pair,
        "flags": list(rep.flags),
        "pair_flags": list(rep.pair_flags),
        "structure_mismatches": m["structure"]["value"],
        "snr_db": m["snr"]["value"],
        "correlation": m["correlation"]["value"],
        "mel_db": m["mel_distance"]["value"],
        "mel_silent_fraction": m["mel_distance"]["details"].get("silent_frames_fraction"),
        "decorr": decorr,
        "mid_side": ms,
        "itd": itd,
        "ild": ild,
        "ipd": ipd,
        "coherence_per_frame_ref": coh_ref,
        "coherence_per_frame_rec": coh_rec,
    }


def main() -> int:
    tracks = sorted(p for p in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(p))
    if not tracks:
        raise SystemExit("no recon dirs; run scripts/recon_encodec48k.py first")
    rows = [analyse_pair_dir(t) for t in tracks]

    with open(os.path.join(DATA, "run.json"), "r", encoding="utf-8") as f:
        run = json.load(f)

    ratios = {band: [r["decorr"]["bands"][band]["ratio"] for r in rows
                     if r["decorr"]["bands"].get(band, {}).get("ratio") is not None]
              for band in HIGH}
    ipd_ok = {band: [r["ipd"][band]["mae_deg"] for r in rows
                     if r["ipd"].get(band, {}).get("status") == "ok"] for band in HIGH}
    aggregate = {
        "n": len(rows),
        "score_audio": summarize([r["score_audio"] for r in rows]),
        "score_audio_pair": summarize([r["score_audio_pair"] for r in rows]),
        "snr_db": summarize([r["snr_db"] for r in rows]),
        "correlation": summarize([r["correlation"] for r in rows]),
        "mel_db": summarize([r["mel_db"] for r in rows]),
        "mid_snr_db": summarize([r["mid_side"]["mid_snr_db"] for r in rows]),
        "side_snr_db": summarize([r["mid_side"]["side_snr_db"] for r in rows]),
        "gap_db": summarize([r["mid_side"]["gap_db"] for r in rows]),
        "coherence_ratio": {band: summarize(v) for band, v in ratios.items()},
        "ipd_mae_deg_4_8k": summarize(ipd_ok["4000-8000"]),
        "itd_delta_us": summarize([abs(r["itd"]["delta_us"]) for r in rows]),
        "ild_mae_db_itd_group": summarize([
            st.median([r["ild"][b]["mae_db"] for b in ITD_BANDS if b in r["ild"]]) for r in rows
        ]),
        "ild_mae_db_ild_group": summarize([
            st.median([r["ild"][b]["mae_db"] for b in ILD_BANDS if b in r["ild"]]) for r in rows
        ]),
        "flagged_tracks": [r["track"] for r in rows if "stereo_decorrelated" in r["pair_flags"]],
        "structure": run.get("structure", {}),
    }
    out = {"run": run, "aggregate": aggregate, "per_track": rows}
    path = os.path.join(DATA, "report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("| 曲目 | score_audio | score_audio_pair | SNR dB | r | mel dB | side SNR | gap dB | coh ratio 4–8k | IPD 4–8k | flag |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        band = r["decorr"]["bands"]["4000-8000"]
        ipd = r["ipd"]["4000-8000"]
        ipd_txt = "n/a" if ipd["status"] != "ok" else f"{ipd['mae_deg']:.1f}°"
        print(f"| {r['track']} | {r['score_audio']:.1f} | {r['score_audio_pair']:.1f} | "
              f"{r['snr_db']:.2f} | {r['correlation']:.3f} | {r['mel_db']:.2f} | "
              f"{r['mid_side']['side_snr_db']:.2f} | {r['mid_side']['gap_db']:.2f} | "
              f"{band['ratio'] if band['ratio'] is not None else 'n/a'} | {ipd_txt} | "
              f"{'YES' if 'stereo_decorrelated' in r['pair_flags'] else '—'} |")
    print("\naggregate:", json.dumps(aggregate, ensure_ascii=False, indent=1)[:1500])
    print(f"wrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
