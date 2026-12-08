"""Pair reference/reconstruction AVQC scans and report product-level rows.

The reconstruction metrics (SNR/r/mel) only say how close the waveform is.
This script reads two full ``avqc scan`` reports per analysis-rate pair and
reports what the *screening* metrics say about the reconstructed audio, plus
the delta against its own reference so the encoder is not blamed for what the
analysis rate already did.

One row per (encoder, analysis rate).  Sample rate is never mixed: H3 is
measured at 32 kHz (its native rate), SAO at 44.1 kHz (its native rate); the
32 kHz SAO run is kept only as an appendix.

    python scripts/full_metric_report.py            # both pairs
    python scripts/full_metric_report.py --pairs h3_32k sao_44k
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: (encoder, analysis rate, scan report).  The rate is part of the row identity:
#: mixing 32 kHz and 44.1 kHz numbers in one column would be a category error.
PAIRS = {
    "h3_1020_32k": {"encoder": "H3 AudioVAE", "rate_hz": 32000,
                    "report": "data/fullmetrics/h3_1020_32k/report.json"},
    "h3_32k": {"encoder": "H3 AudioVAE (appendix: 20% offset, superseded)", "rate_hz": 32000,
               "report": "data/fullmetrics/h3_32k/report.json"},
    "sa3_44k": {"encoder": "SA3 SAME codec", "rate_hz": 44100,
                "report": "data/fullmetrics/sa3_44k/report.json"},
    "sao_44k": {"encoder": "SAO 1.0 VAE", "rate_hz": 44100,
                "report": "data/fullmetrics/sao_44k/report.json"},
    "sao_32k": {"encoder": "SAO 1.0 VAE (appendix: forced to 32 kHz)", "rate_hz": 32000,
                "report": "data/fullmetrics/sao_32k/report.json"},
}


def load(report_path: str) -> tuple:
    with open(report_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    by_dir = {}
    for entry in doc["files"]:
        path = entry["path"]
        folder = os.path.dirname(path)
        name = os.path.basename(path)
        by_dir.setdefault(folder, {})[name] = entry
    return doc, by_dir


def metric(entry: dict, name: str) -> dict:
    return entry.get("metrics", {}).get(name, {})


def details(entry: dict, name: str) -> dict:
    return metric(entry, name).get("details", {}) or {}


def extract(entry: dict) -> dict:
    loud = details(entry, "loudness")
    bw = details(entry, "bandwidth")
    st = details(entry, "stereo")
    ph = details(entry, "phase")
    art = details(entry, "artifacts")
    clip = art.get("clipping", {})
    sil = art.get("silence", {})
    hum = art.get("hum", {})
    banding = art.get("spectral_banding", {})
    stripes = art.get("spectral_stripes", {})
    return {
        "score_audio": entry.get("score_audio"),
        "flags": sorted(entry.get("flags", [])),
        "lufs": loud.get("integrated_lufs"),
        "lra": loud.get("loudness_range_lu"),
        "true_peak": loud.get("true_peak_dbtp"),
        "bandwidth_hz": bw.get("bandwidth_hz"),
        "cutoff_hz": bw.get("cutoff_hz"),
        "rolloff999_hz": bw.get("rolloff999_hz"),
        "nyquist_hz": bw.get("nyquist_hz"),
        "icc": st.get("icc"),
        "ild_db": st.get("ild_db"),
        "stereo_width_db": st.get("stereo_width_db"),
        "mono_sum_loss_db": ph.get("mono_sum_loss_db"),
        "polarity_inverted": ph.get("polarity_inverted"),
        "clip_events": clip.get("clip_events"),
        "clip_ratio": clip.get("clip_ratio"),
        "dropouts": len(sil.get("dropouts", [])),
        "silent": sil.get("silent"),
        "hum": hum.get("present"),
        "spectral_banding": banding.get("flag"),
        "spectral_stripes": len(stripes.get("stripes", [])),
    }


def delta(rec: dict, ref: dict) -> dict:
    def d(key):
        a, b = rec.get(key), ref.get(key)
        return None if a is None or b is None else a - b

    return {
        "score_audio": d("score_audio"),
        "lufs": d("lufs"),
        "true_peak": d("true_peak"),
        "bandwidth_hz": d("bandwidth_hz"),
        "icc": d("icc"),
        "mono_sum_loss_db": d("mono_sum_loss_db"),
        "stereo_width_db": d("stereo_width_db"),
    }


def summarize(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": float(v.min()),
            "median": float(np.median(v)), "max": float(v.max())}


def build_row(key: str, spec: dict, allowed: set) -> dict:
    doc, by_dir = load(os.path.join(ROOT, spec["report"]))
    rows = []
    skipped = []
    for folder in sorted(by_dir):
        files = by_dir[folder]
        if "ref.wav" not in files or "rec.wav" not in files:
            continue
        if os.path.basename(folder) not in allowed:
            # stray pairs left in the export root (e.g. an old single-clip
            # pilot) must not silently change the sample size
            skipped.append(folder)
            continue
        ref, rec = extract(files["ref.wav"]), extract(files["rec.wav"])
        rows.append({"track": os.path.basename(folder), "ref": ref, "rec": rec,
                     "delta": delta(rec, ref)})
    if skipped:
        print(f"[{key}] skipped non-track folders: {skipped}", file=sys.stderr)
    if not rows:
        raise SystemExit(f"{key}: no ref/rec pairs in {spec['report']}")

    new_flags = {}
    for r in rows:
        for f in r["rec"]["flags"]:
            if f not in r["ref"]["flags"]:
                new_flags[f] = new_flags.get(f, 0) + 1
    lost_flags = {}
    for r in rows:
        for f in r["ref"]["flags"]:
            if f not in r["rec"]["flags"]:
                lost_flags[f] = lost_flags.get(f, 0) + 1

    return {
        "encoder": spec["encoder"],
        "analysis_rate_hz": spec["rate_hz"],
        "report": spec["report"],
        "n": len(rows),
        "score_audio_rec": summarize(r["rec"]["score_audio"] for r in rows),
        "score_audio_ref": summarize(r["ref"]["score_audio"] for r in rows),
        "score_audio_delta": summarize(r["delta"]["score_audio"] for r in rows),
        "flags_rec": summarize_counts([r["rec"]["flags"] for r in rows]),
        "flags_ref": summarize_counts([r["ref"]["flags"] for r in rows]),
        "new_flags_in_rec": new_flags,
        "flags_lost_in_rec": lost_flags,
        "lufs_rec": summarize(r["rec"]["lufs"] for r in rows),
        "lufs_delta": summarize(r["delta"]["lufs"] for r in rows),
        "true_peak_rec": summarize(r["rec"]["true_peak"] for r in rows),
        "true_peak_delta": summarize(r["delta"]["true_peak"] for r in rows),
        "bandwidth_rec_hz": summarize(r["rec"]["bandwidth_hz"] for r in rows),
        "bandwidth_ref_hz": summarize(r["ref"]["bandwidth_hz"] for r in rows),
        "nyquist_hz": rows[0]["rec"]["nyquist_hz"],
        "icc_rec": summarize(r["rec"]["icc"] for r in rows),
        "icc_ref": summarize(r["ref"]["icc"] for r in rows),
        "icc_delta": summarize(r["delta"]["icc"] for r in rows),
        "mono_sum_loss_rec_db": summarize(r["rec"]["mono_sum_loss_db"] for r in rows),
        "mono_sum_loss_delta_db": summarize(r["delta"]["mono_sum_loss_db"] for r in rows),
        "clipping_events_rec": int(sum(r["rec"]["clip_events"] or 0 for r in rows)),
        "dropouts_rec": int(sum(r["rec"]["dropouts"] for r in rows)),
        "hum_rec": int(sum(1 for r in rows if r["rec"]["hum"])),
        "per_track": rows,
    }


def summarize_counts(flag_lists) -> dict:
    counts = {}
    for flags in flag_lists:
        for f in flags:
            counts[f] = counts.get(f, 0) + 1
    return dict(sorted(counts.items()))


def fmt(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def print_table(rows: list) -> None:
    print("\n| 编码器 | 口径 | n | score_audio 中位 (min–max) | 参考 score 中位 | Δscore 中位 | ΔLUFS 中位 | 带宽中位 (Hz) | ICC 中位 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r["score_audio_rec"]
        ref = r["score_audio_ref"]
        d = r["score_audio_delta"]
        print(
            f"| {r['encoder']} | {r['analysis_rate_hz']} Hz | {r['n']} | "
            f"{fmt(s.get('median'),1)} ({fmt(s.get('min'),1)}–{fmt(s.get('max'),1)}) | "
            f"{fmt(ref.get('median'),1)} | {fmt(d.get('median'),1)} | "
            f"{fmt(r['lufs_delta'].get('median'),2)} | "
            f"{fmt(r['bandwidth_rec_hz'].get('median'),0)} | "
            f"{fmt(r['icc_rec'].get('median'),3)} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", nargs="+", default=["h3_1020_32k", "sao_44k", "sa3_44k", "sao_32k"],
                    choices=list(PAIRS))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/fullmetrics/full_metric_report.json"))
    args = ap.parse_args()

    with open(os.path.join(ROOT, "data/musdb10/tracks.json"), "r", encoding="utf-8") as f:
        allowed = {t.replace("/", "_") for t in json.load(f)}
    rows = [build_row(k, PAIRS[k], allowed) for k in args.pairs]
    doc = {
        "generated_from": {k: PAIRS[k]["report"] for k in args.pairs},
        "note": "one row per (encoder, analysis rate); rates are never mixed",
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    print_table(rows)
    print("\n新出现的 flags（rec 有、ref 无）：")
    for r in rows:
        print(f"- {r['encoder']} @ {r['analysis_rate_hz']} Hz: {r['new_flags_in_rec'] or '无'}")
        print(f"  ref flags: {r['flags_ref']}")
        print(f"  rec flags: {r['flags_rec']}")
    print(f"\nwrote {os.path.relpath(args.out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
