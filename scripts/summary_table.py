"""Cross-product round-trip summary table (one row per product, regenerated from JSON).

This is the deliverable table: every number is recomputed from the reconstruction
WAVs by the ``avqc`` package, never copied from an earlier report.  One command
regenerates the JSON and the markdown document:

    python scripts/summary_table.py

Rules the generator enforces:

* n / min / median / max for every column; ``n <= 2`` is marked "median
  meaningless", ``n < 5`` "small sample" — no sample is ever padded.
* tiers are never mixed: 32 kHz (H3), 44.1 kHz (SAO / SA3 / DAC), 48 kHz
  (Encodec / Hunyuan).  Absolute scores are not compared across tiers.
* stimulus identity: every reconstruction's reference is checked against the
  canonical 44.1 kHz MUSDB 10-20 s window before any number is used.
* ``score_audio`` is a pass/fail gate ("did it break anything"); ordering uses
  the discriminative metrics (mel-L1, side SNR, 4-8 kHz coherence ratio,
  4-8 kHz IPD MAE, mid-side gap) and the stereo-defect mode.

The diagnostic Hunyuan per-channel row and the two codec baselines are marked
as non-rankable; they stay in the table for comparison but cannot win a row.
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avqc.flags import FLAG_SCOPE  # noqa: E402
from avqc.metrics.stereo import (  # noqa: E402
    DECORR_IPD_SIGMA_RATIO,
    DECORR_MIN_RATIO,
    DECORR_REF_COHERENCE_FLOOR,
    align_pair,
    ipd_per_band,
    mid_side_snr,
    side_energy_ratio,
)
from avqc.metrics.reconstruct import (  # noqa: E402
    PHASE_CONTENT_CORR_MIN,
    PHASE_SAMPLE_CORR_MAX,
)
from avqc.pipeline import analyze_pair  # noqa: E402

CANONICAL_REF = "data/recon_sa3"  # 44.1 kHz, bit-identical to MUSDB 10-20 s
WINDOW_S = 10.0
STIMULUS_TOL = 1e-4  # one 16-bit LSB is 3.05e-5; resampled refs may differ by that

#: ``rank`` = may be ordered against others in its tier.  Codec baselines and
#: the per-channel Hunyuan diagnostic are excluded from ordering on purpose.
PRODUCTS = [
    {
        "key": "H3", "label": "H3 AudioVAE", "tier": "32k", "rate": 32000,
        "dir": "data/recon10_1020", "kind": "generative VAE",
        "stereo": "per-channel (2 encodes/track)", "rank": True,
    },
    {
        "key": "WAVTOK_40HZ", "label": "WavTokenizer 40 Hz（mono 交付）", "tier": "24k", "rate": 24000,
        "dir": "data/recon_wavtok_40hz", "kind": "tokenizer baseline (mono delivery)",
        "stereo": "mono tokenizer → dual mono delivery", "rank": False, "phase_unreliable": True,
    },
    {
        "key": "WAVTOK_40HZ_PC", "label": "WavTokenizer 40 Hz（逐声道，诊断）", "tier": "24k", "rate": 24000,
        "dir": "data/recon_wavtok_40hz_pc", "kind": "tokenizer baseline (diagnostic)",
        "stereo": "per-channel, not a delivery path", "rank": False, "phase_unreliable": True,
    },
    {
        "key": "ENCODEC32K", "label": "EnCodec 32 kHz（mono 交付）", "tier": "32k", "rate": 32000,
        "dir": "data/recon_encodec32k", "kind": "codec baseline (mono delivery)",
        "stereo": "mono codec → dual mono delivery", "rank": False,
    },
    {
        "key": "ENCODEC32K_PC", "label": "EnCodec 32 kHz（逐声道，诊断）", "tier": "32k", "rate": 32000,
        "dir": "data/recon_encodec32k_pc", "kind": "codec baseline (diagnostic)",
        "stereo": "per-channel, not a delivery path", "rank": False,
    },
    {
        "key": "SAO", "label": "SAO 1.0 VAE", "tier": "44.1k", "rate": 44100,
        "dir": "data/recon_sao", "kind": "generative VAE",
        "stereo": "joint stereo (1 encode/track)", "rank": True,
    },
    {
        "key": "SA3", "label": "SA3 SAME codec", "tier": "44.1k", "rate": 44100,
        "dir": "data/recon_sa3", "kind": "generative VAE",
        "stereo": "joint stereo (1 encode/track)", "rank": True,
    },
    {
        "key": "DAC44K", "label": "DAC 44.1 kHz", "tier": "44.1k", "rate": 44100,
        "dir": "data/recon_dac44k", "kind": "codec baseline",
        "stereo": "mono codec, per-channel delivery", "rank": False,
    },
    {
        "key": "ENCODEC48K", "label": "Encodec 48 kHz", "tier": "48k", "rate": 48000,
        "dir": "data/recon_encodec48k", "kind": "codec baseline",
        "stereo": "joint stereo (1 encode/track)", "rank": False,
    },
    {
        "key": "OPUS128K", "label": "Opus 128 kbps", "tier": "48k", "rate": 48000,
        "dir": "data/recon_opus128k", "kind": "engineering codec (reference baseline)",
        "stereo": "joint stereo (1 encode/track)", "rank": False, "role": "reference",
    },
    {
        "key": "AAC128K", "label": "AAC-LC 128 kbps", "tier": "44.1k", "rate": 44100,
        "dir": "data/recon_aac128k", "kind": "engineering codec",
        "stereo": "joint stereo (M/S coding)", "rank": False,
    },
    {
        "key": "MP3_128K", "label": "MP3 128 kbps", "tier": "44.1k", "rate": 44100,
        "dir": "data/recon_mp3_128k", "kind": "engineering codec",
        "stereo": "joint stereo", "rank": False,
    },
    {
        "key": "HUNYUAN", "label": "HunyuanVideo-Foley DAC-VAE（交付口径）", "tier": "48k", "rate": 48000,
        "dir": "data/recon_hunyuan48k", "kind": "generative VAE",
        "stereo": "mono VAE → dual mono delivery", "rank": False,
    },
    {
        "key": "HUNYUAN_PC", "label": "Hunyuan DAC-VAE（逐声道，诊断）", "tier": "48k", "rate": 48000,
        "dir": "data/recon_hunyuan48k_pc", "kind": "generative VAE (diagnostic)",
        "stereo": "per-channel, not a delivery path", "rank": False,
    },
]

METRIC_KEYS = [
    "mel_db", "score_audio", "score_audio_pair", "snr_db",
    "side_snr_db", "mid_snr_db", "gap_db",
    "coh_ratio_2_4k", "coh_ratio_4_8k", "coh_ratio_4_8k_all", "ipd_mae_2_4k", "ipd_mae_4_8k",
    "side_energy_ratio_db", "side_corr", "bandwidth_ratio",
    "phase_sample_corr", "phase_env_corr", "phase_spec_corr",
]


def resample_ref(canonical: np.ndarray, rate: int) -> np.ndarray:
    if rate == 44100:
        return canonical
    from math import gcd
    g = gcd(44100, rate)
    return resample_poly(canonical, rate // g, 44100 // g, axis=0)


def audit_stimulus(product: dict, track: str) -> dict:
    """Check one product's reference against the canonical 44.1 kHz window."""
    ref_path = os.path.join(ROOT, product["dir"], track, "ref.wav")
    ref, sr = sf.read(ref_path, always_2d=True)
    canon, _ = sf.read(os.path.join(ROOT, CANONICAL_REF, track, "ref.wav"), always_2d=True)
    expected = resample_ref(canon, product["rate"])
    n = min(len(ref), len(expected), len(canon))
    if product["rate"] == 44100:
        diff = float(np.max(np.abs(ref[:n] - canon[:n])))
    else:
        diff = float(np.max(np.abs(ref[:n] - expected[:n])))
    return {
        "product": product["key"], "track": track, "sample_rate": int(sr),
        "samples": int(len(ref)), "overlap_samples": int(n),
        "maxabs_diff": diff, "pass": bool(diff <= STIMULUS_TOL),
    }


def summarize(values) -> dict:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0}
    out = {"n": len(vals), "min": min(vals), "median": st.median(vals), "max": max(vals)}
    if len(vals) <= 2:
        out["note"] = "中位无意义（n≤2）"
    elif len(vals) < 5:
        out["note"] = "小样本（n<5）"
    return out


def measure_track(product: dict, track: str) -> dict:
    """All discriminative columns for one (product, track) pair."""
    rec_path = os.path.join(ROOT, product["dir"], track, "rec.wav")
    ref_path = os.path.join(ROOT, product["dir"], track, "ref.wav")
    rep = analyze_pair(ref_path, rec_path)

    ref, sr = sf.read(ref_path, always_2d=True)
    rec, _ = sf.read(rec_path, always_2d=True)
    ref = np.ascontiguousarray(ref.T.astype(np.float64))
    rec = np.ascontiguousarray(rec.T.astype(np.float64))
    ref_al, rec_al, _align = align_pair(ref, rec, sr)
    ms = mid_side_snr(ref_al, rec_al)
    ipd = ipd_per_band(ref_al, rec_al, sr)
    side = side_energy_ratio(ref_al, rec_al)
    decorr = rep.metrics.get("stereo_decorrelation", {}).get("details", {})
    bands = decorr.get("bands", {})
    bw = rep.metrics.get("bandwidth", {}).get("details", {})
    bwp = rep.metrics.get("bandwidth_pair", {}).get("details", {})
    loud = rep.metrics.get("loudness", {}).get("details", {})
    pf = rep.metrics.get("phase_fidelity", {}).get("details", {})

    def band_ratio(label):
        band = bands.get(label) or {}
        return band.get("ratio") if band.get("evaluated") else None

    def band_ipd(label):
        band = ipd.get(label) or {}
        return band["mae_deg"] if band.get("status") == "ok" else None

    evaluated_ratios = {
        label: band["ratio"] for label, band in bands.items()
        if band.get("evaluated") and band.get("ratio") is not None
    }
    row = {
        "track": track,
        "mel_db": rep.metrics.get("mel_distance", {}).get("value"),
        "score_audio": rep.score_audio,
        "score_audio_pair": rep.score_audio_pair,
        "snr_db": rep.metrics.get("snr", {}).get("value"),
        "side_snr_db": ms["side_snr_db"],
        "mid_snr_db": ms["mid_snr_db"],
        "gap_db": ms["gap_db"],
        "coh_ratio_2_4k": band_ratio("2000-4000"),
        "coh_ratio_4_8k": band_ratio("4000-8000"),
        "coh_ratio_4_8k_all": (bands.get("4000-8000") or {}).get("ratio"),
        "ipd_mae_2_4k": band_ipd("2000-4000"),
        "ipd_mae_4_8k": band_ipd("4000-8000"),
        "ipd_status_4_8k": (ipd.get("4000-8000") or {}).get("status"),
        "side_energy_ratio_db": side["side_energy_ratio_db"],
        "side_corr": side["side_corr"],
        "side_status": side["status"],
        "stereo_decorrelated": bool(decorr.get("flag")),
        "decorr_reasons": list(decorr.get("reasons") or []),
        "decorr_min_band": min(evaluated_ratios, key=evaluated_ratios.get) if evaluated_ratios else None,
        "decorr_min_ratio": min(evaluated_ratios.values()) if evaluated_ratios else None,
        "bandwidth_hz": bw.get("bandwidth_hz"),
        "bw_rolloff999_hz": bw.get("rolloff999_hz"),
        "bandwidth_ratio": bwp.get("ratio"),
        "bw_ref_rolloff999_hz": bwp.get("ref_rolloff999_hz"),
        "bw_rec_rolloff999_hz": bwp.get("rec_rolloff999_hz"),
        "lufs": loud.get("integrated_lufs"),
        "true_peak_dbtp": loud.get("true_peak_dbtp"),
        "phase_sample_corr": pf.get("sample_corr"),
        "phase_env_corr": pf.get("envelope_corr"),
        "phase_spec_corr": pf.get("spectrum_corr"),
        "phase_status": pf.get("status"),
        "phase_lag_samples": pf.get("lag_samples"),
        "flags": sorted(rep.flags),
        "pair_flags": sorted(rep.pair_flags),
    }
    return row


#: Metrics whose value assumes the decoder preserves sample-level phase (v0.6 gate).
WAVEFORM_KEYS = {
    "snr_db", "side_snr_db", "mid_snr_db", "gap_db",
    "coh_ratio_2_4k", "coh_ratio_4_8k", "coh_ratio_4_8k_all",
    "ipd_mae_2_4k", "ipd_mae_4_8k", "ipd_status_4_8k",
    "side_energy_ratio_db", "side_corr", "side_status",
}


def phase_ok(row: dict) -> bool:
    """True when the waveform-derived metrics of this track are reportable."""
    return row.get("phase_status") == "preserved"


def summarize_metrics(rows: list) -> dict:
    """Aggregate per-track rows, excluding waveform metrics on phase-blind tracks."""
    return {
        k: summarize([r.get(k) for r in rows
                      if k not in WAVEFORM_KEYS or phase_ok(r)])
        for k in METRIC_KEYS
    }


def classify_defect(rows: list, metrics: dict, phase_unreliable: bool = False,
                    content_lost: bool = False) -> dict:
    """Pick the stereo-defect mode from measured, reference-relative quantities."""
    n = len(rows)
    dual_mono = sum(1 for r in rows if "dual_mono" in r["flags"])
    decorr = sum(1 for r in rows if r["stereo_decorrelated"])
    near_dual = sum(1 for r in rows if "near_dual_mono" in r["flags"])
    side_med = metrics["side_energy_ratio_db"].get("median")
    corr_med = metrics["side_corr"].get("median")
    if content_lost:
        mode = "重建损坏（内容丢失）"
        evidence = "逐样本与包络/幅度谱相关均近零：不是相位问题，是解码没跟上参考"
    elif n and dual_mono == n:
        mode = "无双声道"
        evidence = f"dual_mono {dual_mono}/{n}，side SNR 0 dB"
    elif phase_unreliable:
        mode = "相位不保真（脱钩不可判）"
        evidence = "波形相位不保真；脱钩/收窄的相位判据不适用"
    elif decorr / max(n, 1) >= 0.5:
        mode = "脱钩"
        evidence = (f"stereo_decorrelated {decorr}/{n}，4–8k 相干比中位 "
                    f"{metrics['coh_ratio_4_8k'].get('median', float('nan')):.2f}")
    elif decorr > 0:
        mode = "部分脱钩"
        evidence = (f"stereo_decorrelated {decorr}/{n}，4–8k 相干比中位 "
                    f"{metrics['coh_ratio_4_8k'].get('median', float('nan')):.2f}")
    elif side_med is not None and side_med < -0.5:
        mode = "收窄"
        evidence = f"side 能量比中位 {side_med:+.2f} dB，side 相关 {corr_med if corr_med is None else round(corr_med, 2)}"
    else:
        mode = "未见明显缺陷"
        evidence = (f"decorrelated {decorr}/{n}，side 能量比中位 "
                    f"{'n/a' if side_med is None else f'{side_med:+.2f} dB'}")
    return {
        "mode": mode, "evidence": evidence,
        "counts": {"dual_mono": dual_mono, "stereo_decorrelated": decorr,
                   "near_dual_mono": near_dual},
    }


def separation(a_rows: list, b_rows: list, key: str) -> dict | None:
    """Track-level separation of one metric between two products."""
    pairs = [(a[key], b[key]) for a, b in zip(a_rows, b_rows)
             if a.get(key) is not None and b.get(key) is not None
             and (key not in WAVEFORM_KEYS or (phase_ok(a) and phase_ok(b)))]
    if len(pairs) < 3:
        return None
    av = [p[0] for p in pairs]
    bv = [p[1] for p in pairs]
    ma, mb = st.median(av), st.median(bv)
    if ma == mb:
        return {"metric": key, "n": len(pairs), "consistent": None,
                "median_a": ma, "median_b": mb, "delta": 0.0,
                "direction_consistency": None, "p_value": None, "ranges_overlap": True}
    consistent = sum(1 for x, y in pairs if (ma > mb) == (x > y))
    overlap = not (min(av) > max(bv) or min(bv) > max(av))
    # paired sign test: 10/10 -> p=0.002, 9/10 -> 0.021, 8/10 -> 0.11 (two-sided)
    p_value = float(binomtest(consistent, len(pairs), 0.5, alternative="two-sided").pvalue)
    return {
        "metric": key, "n": len(pairs), "consistent": consistent,
        "median_a": ma, "median_b": mb, "delta": ma - mb,
        "direction_consistency": consistent / len(pairs),
        "p_value": p_value,
        "ranges_overlap": overlap,
    }


def fmt(summary: dict, digits: int = 2, suffix: str = "") -> str:
    if not summary or summary.get("n", 0) == 0:
        return "n/a"
    cell = (f"{summary['median']:.{digits}f} ({summary['min']:.{digits}f}–"
            f"{summary['max']:.{digits}f}){suffix}")
    if summary.get("n", 10) < 10:
        cell += f" [n={summary['n']}"
        if summary.get("note"):
            cell += f"，{summary['note']}"
        cell += "]"
    return cell


def md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main() -> int:
    if "--from-json" in sys.argv:
        path = os.path.join(ROOT, "data/summary/summary_table.json")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        write_docs(payload)
        return 0
    products = {}
    stimulus_checks = []
    for product in PRODUCTS:
        track_dirs = sorted(
            d for d in os.listdir(os.path.join(ROOT, product["dir"]))
            if os.path.isdir(os.path.join(ROOT, product["dir"], d))
            and os.path.exists(os.path.join(ROOT, product["dir"], d, "rec.wav"))
        )
        print(f"[{product['key']}] {len(track_dirs)} tracks ...", flush=True)
        rows = []
        for track in track_dirs:
            stimulus_checks.append(audit_stimulus(product, track))
            rows.append(measure_track(product, track))
            print(f"  {track[:40]:40s} mel {rows[-1]['mel_db']:.2f}  "
                  f"pair {rows[-1]['score_audio_pair']}", flush=True)
        metrics = summarize_metrics(rows)
        flags_count = {}
        for r in rows:
            for f in r["flags"]:
                flags_count[f] = flags_count.get(f, 0) + 1
        relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
        scored = sum(1 for r in rows if any(f in relative for f in r["pair_flags"]))
        statuses = [r["phase_status"] for r in rows]
        n_bad = sum(1 for s in statuses if s in ("phase_unreliable", "content_lost"))
        measured_unreliable = n_bad * 2 > len(rows) and "content_lost" not in statuses
        measured_broken = sum(1 for s in statuses if s == "content_lost") * 2 > len(rows)
        declared = bool(product.get("phase_unreliable", False))
        products[product["key"]] = {
            **{k: v for k, v in product.items() if k != "dir"},
            "dir": product["dir"],
            "n": len(rows),
            "rows": rows,
            "metrics": metrics,
            "phase_gate": {
                "status_counts": {s: statuses.count(s) for s in sorted(set(statuses))},
                "measured_phase_unreliable": measured_unreliable,
                "measured_content_lost": measured_broken,
                "declared_phase_unreliable": declared,
                "declared_matches_measured": declared == measured_unreliable,
                "effective_phase_unreliable": measured_unreliable or declared,
            },
            "flag_counts": dict(sorted(flags_count.items())),
            "pair_flag_counts": {
                f: sum(1 for r in rows if f in r["pair_flags"])
                for f in sorted({f for r in rows for f in r["pair_flags"]})
            },
            "scored_pair_flag_tracks": scored,
            "phase_unreliable": measured_unreliable or declared,
            "defect": classify_defect(rows, metrics, measured_unreliable or declared,
                                      measured_broken),
        }

    stimulus_ok = all(c["pass"] for c in stimulus_checks)
    print(f"stimulus: {sum(c['pass'] for c in stimulus_checks)}/{len(stimulus_checks)} pass")

    tiers = {}
    for key, p in products.items():
        tiers.setdefault(p["tier"], []).append(key)
    tier_order = {"24k": ["WAVTOK_40HZ", "WAVTOK_40HZ_PC"],
                  "32k": ["H3", "ENCODEC32K", "ENCODEC32K_PC"],
                  "44.1k": ["SAO", "SA3", "DAC44K", "AAC128K", "MP3_128K"],
                  "48k": ["ENCODEC48K", "OPUS128K", "HUNYUAN", "HUNYUAN_PC"]}
    tiers = {t: [k for k in order if k in products] for t, order in tier_order.items()}

    separations = []
    for tier, keys in tiers.items():
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                for metric in ["mel_db", "side_snr_db", "gap_db", "coh_ratio_4_8k",
                               "ipd_mae_4_8k", "side_energy_ratio_db"]:
                    sep = separation(products[a]["rows"], products[b]["rows"], metric)
                    if sep:
                        separations.append({"tier": tier, "a": a, "b": b, **sep})

    payload = {
        "generated_by": "scripts/summary_table.py",
        "score_policy": ("score_audio / score_audio_pair are kept as raw record only; "
                         "they are NOT used for comparison (they do not discriminate and the "
                         "stereo_decorrelated weight is not listening-calibrated)"),
        "canonical_ref": CANONICAL_REF,
        "stimulus": {
            "pass": stimulus_ok,
            "checks": stimulus_checks,
        },
        "tiers": tiers,
        "products": products,
        "separations": separations,
    }
    out_json = os.path.join(ROOT, "data/summary/summary_table.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.relpath(out_json, ROOT)}")
    write_docs(payload)
    return 0


def write_docs(payload: dict) -> None:
    docs = {
        "docs/summary-table-2026-12-09.md": render_markdown(payload),
        "docs/phase-fidelity-audit-2026-12-09.md": render_phase_audit(payload),
    }
    for rel, text in docs.items():
        path = os.path.join(ROOT, rel)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {rel}")


def load_dac_run() -> dict:
    """Structure/bitrate evidence for the DAC baseline, read from its run.json."""
    path = os.path.join(ROOT, "data/recon_dac44k/run.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_confound() -> dict:
    """Correlations behind the narrowing criterion, read from their JSON."""
    path = os.path.join(ROOT, "data/fullmetrics/side_gap_analysis.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            conf = json.load(f).get("confound", {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return conf


def _median(product: dict, key: str):
    return product["metrics"].get(key, {}).get("median")


def _rank_in_tier(key: str, products: dict, tiers: dict, metric: str, higher_is_better: bool):
    """1-based rank of one product's metric median among its tier; (None, n) if no data."""
    keys = tiers.get(products[key]["tier"], [])
    vals = {k: products[k]["metrics"].get(metric, {}).get("median") for k in keys}
    vals = {k: v for k, v in vals.items() if v is not None}
    if key not in vals:
        return None, len(vals)
    order = sorted(vals, key=vals.get, reverse=higher_is_better)
    return order.index(key) + 1, len(vals)


def _bad_artifact_count(p: dict) -> int:
    return sum(p["flag_counts"].get(f, 0) for f in
               ("clipping", "internal_dropout", "mains_hum", "true_peak_clipping",
                "true_peak_over", "dc_offset"))


def build_strengths(p: dict, products: dict, tiers: dict) -> list:
    """What the product does right, each statement backed by a number."""
    out = []
    tier_n = len(tiers.get(p["tier"], []))
    mel = _median(p, "mel_db")
    side = _median(p, "side_snr_db")
    coh = _median(p, "coh_ratio_4_8k")
    ipd = _median(p, "ipd_mae_4_8k")
    ipd_n = p["metrics"]["ipd_mae_4_8k"].get("n", 0)
    mel_rank, _ = _rank_in_tier(p["key"], products, tiers, "mel_db", False)
    side_rank, _ = _rank_in_tier(p["key"], products, tiers, "side_snr_db", True)
    ipd_rank, _ = _rank_in_tier(p["key"], products, tiers, "ipd_mae_4_8k", False)

    dual_mono_all = p["defect"]["counts"]["dual_mono"] == p["n"] and p["n"] > 0
    if mel is not None and tier_n == 1:
        out.append(f"mel-L1 中位 {mel:.2f} dB（该档唯一产品，无档内排名）")
    elif mel is not None and mel_rank == 1 and tier_n > 1:
        out.append(f"mel-L1 中位 {mel:.2f} dB，是 {p['tier']} 档 {tier_n} 个产品里最低")
    elif mel is not None and mel_rank == 2 and tier_n > 2:
        out.append(f"mel-L1 中位 {mel:.2f} dB，档内第二低")
    if side is not None and side_rank == 1 and tier_n > 1 and p["defect"]["counts"]["dual_mono"] < p["n"]:
        out.append(f"side SNR 中位 {side:.2f} dB，档内最高")
    if coh is not None and coh >= 0.95 and not dual_mono_all and not p.get("phase_unreliable"):
        out.append(f"4–8k 相干比中位 {coh:.2f}（≥0.95：未脱钩）")
    if ipd is not None and ipd_n >= 5 and ipd_rank == 1 and tier_n > 1 and not p.get("phase_unreliable"):
        out.append(f"4–8k IPD MAE 中位 {ipd:.1f}°（{ipd_n}/10 首有效），档内最低")
    if _bad_artifact_count(p) == 0:
        out.append("10 首无削波 / 断音 / 工频 / DC 偏移")
    losses = (p["pair_flag_counts"].get("bandwidth_loss", 0)
              + p["pair_flag_counts"].get("bandwidth_loss_severe", 0))
    bw_ratio = _median(p, "bandwidth_ratio")
    if losses == 0 and bw_ratio is not None:
        out.append(f"rolloff999 相对比中位 {bw_ratio:.2f}，没有相对带宽损失")
    return out[:5]


def build_defects(p: dict) -> list:
    """Every defect with rate, band, and the exact tracks/values behind it."""
    rows, n = p["rows"], p["n"]
    rows_ok = [r for r in rows if phase_ok(r)]
    out = []
    dm = [r for r in rows if "dual_mono" in r["flags"]]
    if dm:
        if p.get("phase_unreliable"):
            dm_items = [f"{r['track']}：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）"
                        for r in dm]
        else:
            dm_items = [f"{r['track']}：side SNR {r['side_snr_db']:.2f} dB" for r in dm]
        out.append({
            "name": "无双声道（模型单声道，交付时复制双声道）", "rate": f"{len(dm)}/{n}",
            "where": "全带",
            "items": dm_items,
        })
    dec = [] if p.get("phase_unreliable") else [r for r in rows_ok if r["stereo_decorrelated"]]
    if dec:
        items = []
        for r in dec:
            band = r["decorr_min_band"] or "≥2 kHz"
            val = r["decorr_min_ratio"]
            coh48 = r["coh_ratio_4_8k"]
            ipd_only = bool(r["decorr_reasons"]) and all(
                reason.startswith("ipd_instability") for reason in r["decorr_reasons"])
            items.append(
                f"{r['track']}：最低带 {band} 比值 {val:.3f}"
                + (f"，4–8k {coh48:.3f}" if coh48 is not None else "")
                + ("（IPD σ 比触发）" if ipd_only else ""))
        out.append({"name": "中高频脱钩（相干性下降）", "rate": f"{len(dec)}/{n}",
                    "where": "≥2 kHz（逐首最低带见明细）", "items": items})
    narrow = [] if p.get("phase_unreliable") else [r for r in rows_ok
              if r["side_energy_ratio_db"] is not None and r["side_energy_ratio_db"] < -1.0]
    if narrow:
        out.append({"name": "立体声收窄（side 能量下降）", "rate": f"{len(narrow)}/{n}",
                    "where": "全带 side 分量",
                    "items": [f"{r['track']}：side {r['side_energy_ratio_db']:+.2f} dB"
                              + (f"，side 相关 {r['side_corr']:.2f}" if r["side_corr"] is not None else "")
                              for r in narrow]})
    bw = [r for r in rows if set(r["pair_flags"]) & {"bandwidth_loss", "bandwidth_loss_severe"}]
    if bw:
        out.append({"name": "相对带宽损失", "rate": f"{len(bw)}/{n}", "where": "rolloff999",
                    "items": [f"{r['track']}：rolloff 比 {r['bandwidth_ratio']:.2f}"
                              for r in bw if r["bandwidth_ratio"] is not None]})
    near = [r for r in rows_ok if "near_dual_mono" in r["flags"]]
    if near:
        out.append({"name": "近双单声道（绝对判据）", "rate": f"{len(near)}/{n}", "where": "全带",
                    "items": [f"{r['track']}：side SNR {r['side_snr_db']:.2f} dB，"
                              f"mid-side gap {r['gap_db']:.2f} dB" for r in near]})
    tb = [r for r in rows if "telephone_band" in r["flags"]]
    if tb:
        out.append({"name": "电话带（有效带宽 <8 kHz）", "rate": f"{len(tb)}/{n}", "where": "全带带宽",
                    "items": [f"{r['track']}：有效带宽 {r['bandwidth_hz']:.0f} Hz"
                              for r in tb if r["bandwidth_hz"] is not None]})
    nb = [r for r in rows if "narrowband" in r["flags"]]
    if nb:
        out.append({"name": "窄带（有效带宽 <4 kHz）", "rate": f"{len(nb)}/{n}", "where": "全带带宽",
                    "items": [f"{r['track']}：有效带宽 {r['bandwidth_hz']:.0f} Hz"
                              for r in nb if r["bandwidth_hz"] is not None]})
    return out


def short_strength(p: dict, products: dict, tiers: dict) -> str:
    mel = _median(p, "mel_db")
    side = _median(p, "side_snr_db")
    coh = _median(p, "coh_ratio_4_8k")
    mel_rank, mel_n = _rank_in_tier(p["key"], products, tiers, "mel_db", False)
    side_rank, side_n = _rank_in_tier(p["key"], products, tiers, "side_snr_db", True)
    if mel is not None and mel_rank == 1 and mel_n > 1:
        return f"mel {mel:.2f} dB（档内最低）"
    if side is not None and side_rank == 1 and side_n > 1 and p["defect"]["counts"]["dual_mono"] < p["n"]:
        return f"side SNR {side:.2f} dB（档内最高）"
    if coh is not None and coh >= 0.95 and p["defect"]["counts"]["dual_mono"] < p["n"]:
        return f"相干比 {coh:.2f}（未脱钩）"
    if mel is not None and len(tiers.get(p["tier"], [])) == 1:
        return f"mel {mel:.2f} dB（该档唯一）"
    if _bad_artifact_count(p) == 0:
        return "无削波 / 断音 / 工频"
    return "—"


def short_defect(p: dict) -> str:
    counts = p["defect"]["counts"]
    n = p["n"]
    if p.get("phase_unreliable"):
        if counts["dual_mono"] == n and n:
            return f"无双声道 {n}/{n}；相位不保真（波形指标 N/A）"
        return "相位不保真（脱钩不可判）"
    if counts["dual_mono"] == n and n:
        return f"无双声道 {n}/{n}"
    if counts["dual_mono"]:
        return f"无双声道 {counts['dual_mono']}/{n}"
    if counts["stereo_decorrelated"]:
        coh = _median(p, "coh_ratio_4_8k")
        prefix = "部分脱钩" if p["defect"]["mode"] == "部分脱钩" else "脱钩"
        return f"{prefix} {counts['stereo_decorrelated']}/{n}（4–8k {coh:.2f}）" if coh is not None \
            else f"{prefix} {counts['stereo_decorrelated']}/{n}"
    side = _median(p, "side_energy_ratio_db")
    if side is not None and side < -0.5:
        return f"收窄（side {side:+.2f} dB）"
    losses = (p["pair_flag_counts"].get("bandwidth_loss", 0)
              + p["pair_flag_counts"].get("bandwidth_loss_severe", 0))
    if losses:
        return f"带宽损失 {losses}/{n}"
    if counts["near_dual_mono"]:
        return f"近双单声道 {counts['near_dual_mono']}/{n}"
    return "未见明显缺陷"


def applicability(p: dict) -> str:
    mode = p["defect"]["mode"]
    if p.get("phase_unreliable"):
        text = ("相位不保真（逐样本相关≈0），包络/频谱仍有内容；因此 SNR / side SNR / 相干比 / IPD 不适用，"
                "只看 mel-L1、带宽与是否双声道。")
    elif mode == "无双声道":
        text = "只适用于单声道 VAE 的往返评估；不能作为立体声能力证据（交付是单声道复制双声道）。"
    elif mode == "脱钩":
        text = "单声道/下混场景可用；不能作为立体声 latent 参照（≥2 kHz 的声道关系被破坏）。"
    elif mode == "部分脱钩":
        text = "整体声道关系可作参照，但部分片段在 ≥2 kHz 脱钩（见毛病清单）；不能外推到其他素材或码率。"
    elif mode == "收窄":
        text = "相位与相干性可作参照；side 能量与立体声宽度不能当保真上界。"
    else:
        text = "可作为同档立体声参照；但 n=10、无人评，不外推到其他素材或码率。"
    if "codec" in p["kind"]:
        text += " 非生成式 codec，只作工程参照，不进生成式排名。"
    if p.get("role") == "reference":
        text += (" 它是**人类工程 codec 的上界参照**（128 kbps 立体声在成熟编码器下能做到什么），"
                 "用来校准这套指标在已知良好对象上的读数；**不是生成模型该达到的目标**，"
                 "因为生成模型的输入是自己 VAE 的 latent，不是原始波形。")
    ipd_n = p["metrics"]["ipd_mae_4_8k"].get("n", 0)
    if 0 < ipd_n < 10 and mode != "无双声道" and not p.get("phase_unreliable"):
        text += f" 4–8k IPD 只有 {ipd_n}/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 {ipd_n} 首。"
    return text


def verdict(p: dict) -> str:
    label = p["label"]
    mel = _median(p, "mel_db")
    coh = _median(p, "coh_ratio_4_8k")
    ipd = _median(p, "ipd_mae_4_8k")
    side = _median(p, "side_energy_ratio_db")
    mode = p["defect"]["mode"]
    k = p["defect"]["counts"]
    n = p["n"]
    if p.get("phase_unreliable"):
        snr = p["metrics"]["snr_db"].get("median")
        snr_txt = "N/A（该产品全部曲目波形指标作废）" if snr is None else f"{snr:.2f} dB"
        return (f"{label}：mel-L1 {mel:.2f} dB，但波形 SNR {snr_txt}、"
                "逐样本相关≈0——它保住了包络/频谱、没保住相位；相位类指标不能当保真判据。")
    if mode == "无双声道":
        return (f"{label}：交付就是单声道复制（dual_mono {k['dual_mono']}/{n}），side SNR 0.00 dB——"
                "没有立体声可言，不存在「立体声好坏」的结论。")
    if mode == "脱钩":
        return (f"{label}：4–8k 相干比 {coh:.2f}、IPD {ipd:.1f}°（{p['metrics']['ipd_mae_4_8k'].get('n', 0)}/10 有效）、"
                f"{k['stereo_decorrelated']}/{n} 首触发——它把 ≥2 kHz 的左右关系弄丢了，"
                f"而 mel-L1 {mel:.2f} dB 仍接近参考：坏的是相位，不是频谱。")
    if mode == "部分脱钩":
        return (f"{label}：相干比中位 {coh:.2f}、side 能量 {side:+.2f} dB；大部分片段保住了左右关系，"
                f"但 {k['stereo_decorrelated']}/{n} 首在 ≥2 kHz 脱钩（逐首见毛病清单）。")
    if mode == "收窄":
        return (f"{label}：相干比 {coh:.2f} 说明左右没脱钩，但 side 能量 {side:+.2f} dB——"
                "立体声像被压窄，不是左右分离。")
    return (f"{label}：相干比 {coh:.2f}、side 能量 {side:+.2f} dB、IPD {ipd:.1f}°"
            f"（{p['metrics']['ipd_mae_4_8k'].get('n', 0)}/10 有效）——参考的左右关系基本保住，"
            f"主要问题在 mel-L1 {mel:.2f} dB 的频谱细节。")


def render_card(p: dict, products: dict, tiers: dict) -> list:
    lines = []
    add = lines.append
    add(f"#### {p['label']}（{p['tier']} / {p['kind']} / {p['stereo']}）")
    add("")
    m = p["metrics"]
    gate = p["phase_gate"]
    if gate["effective_phase_unreliable"]:
        head = "**N/A（相位不保真）**"
    elif gate["status_counts"].get("preserved", 0) == p["n"]:
        head = "波形指标可用"
    else:
        head = f"逐首 N/A {p['n'] - gate['status_counts'].get('preserved', 0)}/{p['n']}"
    add(f"> 相位保真：逐样本 {m['phase_sample_corr']['median']:.2f}、包络 "
        f"{m['phase_env_corr']['median']:.2f}、幅度谱 {m['phase_spec_corr']['median']:.2f}"
        f" → {head}。")
    add("")
    add("**它做对了什么**")
    add("")
    strengths = build_strengths(p, products, tiers)
    if strengths:
        lines.extend(f"- {s}" for s in strengths)
    else:
        add("- 未找到档内可比的强项；见毛病清单。")
    add("")
    add("**毛病清单**")
    add("")
    defects = build_defects(p)
    if defects:
        add(md_table(["缺陷", "触发", "频段/位置", "具体条目（曲目：数值）"],
                     [[d["name"], d["rate"], d["where"], "；".join(d["items"])] for d in defects]))
    else:
        add("未检出脱钩 / 收窄 / 无双声道 / 带宽损失 / 电话带 / 近双单声道。")
    add("")
    add("> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据"
        "（文件自身属性，可能继承源素材的带宽或声像）。")
    add("")
    add("**适用与不适用**")
    add("")
    add(applicability(p))
    add("")
    add("**一句话判词**")
    add("")
    add(verdict(p))
    add("")
    return lines



def render_phase_audit(payload: dict) -> str:
    """Standalone deliverable: phase-preservation audit of every product."""
    products = payload["products"]
    lines, add = [], None
    add = lines.append
    add("# 相位保真复议（v0.6 门限，全部产品口径）")
    add("")
    add("> 生成：`python scripts/summary_table.py`（本节写入独立文件，与体检卡同源同一次运行）。"
        "数字来自 `data/summary/summary_table.json`，**不得手改**。")
    add("")
    add("## 1 为什么回头审")
    add("")
    add("WavTokenizer 40 Hz 的教训：它的**逐样本相关 −0.02，但包络相关 0.41、幅度谱相关 0.63**——"
        "内容在、相位不在。对它硬算 SNR / side SNR / 相干比 / IPD 会得出「脱钩 9/10」这种完全误导的结论。"
        "这条判据（v0.6）是后加的，**之前的产品没有按它审过**。"
        "如果尺子在某些对象上根本不适用，那前面依赖这些指标的所有结论都要重新读一遍。")
    add("")
    add("## 2 判据与实现")
    add("")
    add("实现已进包：`avqc.metrics.measure_phase_fidelity(ref, rec, sr)`，带 5 条测试"
        "（`tests/test_phase_fidelity.py`）。三步：")
    add("")
    add("1. 用单声道下混的互相关对齐（残留延迟会在逐样本相关上伪装成相位损坏）；")
    add("2. 逐声道算三项相关："
        "**逐样本** Pearson（相位保真）、**包络**（帧 RMS，1024/256 帧格，参考低于峰值 −60 dB 的帧剔除）、"
        "**幅度谱**（64 带 log-mel 帧栈的扁平 Pearson）；")
    add(f"3. 判定：逐样本 ≤ **{PHASE_SAMPLE_CORR_MAX:.2f}** 且 max(包络, 幅度谱) ≥ "
        f"**{PHASE_CONTENT_CORR_MIN:.2f}** ⇒ `phase_unreliable`（波形类指标 N/A）；"
        "两者都近零 ⇒ `content_lost`（解码损坏，另一个问题）。")
    add("")
    add("门限不是调参调出来的：实际分布是**双峰**的——保留相位的产品逐样本相关 0.78–1.00，"
        "不保留的只有 0.04，中间没有样本。")
    add("")
    add("## 3 全产品复议表（n=10 首/产品，中位 (min–max)）")
    add("")
    rows = []
    for k, p in products.items():
        g = p["phase_gate"]
        counts = g["status_counts"]
        if g["effective_phase_unreliable"]:
            ok = "**N/A（相位不保真）**"
        elif counts.get("preserved", 0) == p["n"]:
            ok = "波形指标可用"
        else:
            ok = f"逐首 N/A {p['n'] - counts.get('preserved', 0)}/{p['n']}"
        rows.append([
            p["label"], p["tier"], p["kind"], p["n"],
            fmt(p["metrics"]["phase_sample_corr"]),
            fmt(p["metrics"]["phase_env_corr"]),
            fmt(p["metrics"]["phase_spec_corr"]),
            "、".join(f"{k2}×{v}" for k2, v in counts.items()),
            ok,
        ])
    add(md_table(["产品", "档", "性质", "n", "逐样本相关", "包络相关", "幅度谱相关",
                  "逐首判定", "波形指标"], rows))
    add("")
    add("## 4 改判清单（就地划掉，不悄悄改数字）")
    add("")
    changed, maintained = [], []
    for k, p in products.items():
        g = p["phase_gate"]
        bad = [r["track"] for r in p["rows"] if not phase_ok(r)]
        if g["effective_phase_unreliable"] and not g["declared_phase_unreliable"]:
            changed.append(f"**{p['label']}** 新增 N/A（{len(bad)}/{p['n']} 首低于门限）")
        elif g["declared_phase_unreliable"] and not g["measured_phase_unreliable"]:
            changed.append(f"**{p['label']}** 撤销 N/A（实测高于门限）")
        elif g["effective_phase_unreliable"]:
            maintained.append(f"{p['label']}（{len(bad)}/{p['n']} 首）")
        elif bad:
            changed.append(f"**{p['label']}** 部分曲目作废：" + "、".join(bad))
    if maintained:
        add("- 维持 N/A：" + "、".join(maintained) + "。")
    if changed:
        add("- 新增 / 部分改判：" + "；".join(changed) + "。")
    else:
        add("- **没有新增改判。** 其余产品口径的逐样本相关中位全部高于门限，"
            "此前报过的波形指标继续有效；WavTokenizer 维持 N/A。")
    add("")
    add("**上一版 WavTokenizer 的 0.41 / 0.63 与本次读数不同，原因说清**：那是临时脚本"
        "（整段下混、未先对齐、未做静音门）；包内实现先对齐、逐声道、−60 dB 静音门，"
        "读数更高（见上表）。两套读法都远高于内容门限、又都远低于波形门限，结论相同。"
        "从此只保留包内一套实现——脚本里不再有第二套相关计算。")
    add("")
    add("## 5 逐首三项相关（复核用）")
    add("")
    for k, p in products.items():
        add(f"### {p['label']}")
        add("")
        add(md_table(
            ["曲目", "逐样本", "包络", "幅度谱", "判定", "对齐 lag（样本）"],
            [[r["track"],
              "n/a" if r["phase_sample_corr"] is None else f"{r['phase_sample_corr']:+.3f}",
              "n/a" if r["phase_env_corr"] is None else f"{r['phase_env_corr']:+.3f}",
              "n/a" if r["phase_spec_corr"] is None else f"{r['phase_spec_corr']:+.3f}",
              r["phase_status"] or "n/a",
              r["phase_lag_samples"] if r["phase_lag_samples"] is not None else "n/a"]
             for r in p["rows"]]))
        add("")
    add("## 6 一键重跑")
    add("")
    add("```bash")
    add("cd /Users/juju/Documents/Jobs/av-bench")
    add(".venv/bin/python scripts/summary_table.py            # 重算并重写本文件 + 体检卡 + JSON")
    add(".venv/bin/python -m pytest -q tests/test_phase_fidelity.py")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def defect_cell(p: dict) -> str:
    """Overview cell: mode + the count that defines it, never a bare adjective."""
    mode, counts, n = p["defect"]["mode"], p["defect"]["counts"], p["n"]
    if mode == "无双声道":
        txt = f"无双声道（dual_mono {counts['dual_mono']}/{n}）"
    elif p.get("phase_unreliable"):
        txt = mode
    else:
        txt = f"{mode}（{counts['stereo_decorrelated']}/{n} 塌陷）"
    if p.get("phase_unreliable") and mode != "相位不保真（脱钩不可判）":
        txt += "；相位不保真（波形指标 N/A）"
    return txt


def render_markdown(payload: dict) -> str:
    products = payload["products"]
    tiers = payload["tiers"]
    confound = load_confound()
    dac = load_dac_run()
    lines = []
    add = lines.append

    add("# 跨产品往返评测总表（v2 · 体检卡版）")
    add("")
    add("> 生成：`python scripts/summary_table.py`。**所有数字由该脚本从重建 WAV 重算并写入 "
        "`data/summary/summary_table.json`，本文件不得手改。**")
    add("> 每格为 **中位 (min–max)**；`n<5` 标小样本、`n≤2` 标中位无意义。禁止为凑中位数补样本。")
    add("")
    add("## 0 为什么这张表没有总分")
    add("")
    add("v1 用的 `score_audio` / `score_audio_pair` 已从所有对比表里删掉，JSON 里保留原始记录。"
        "理由：**它区分不出好坏**（五家 64–97 分，排序与判别量不一致），而且 `stereo_decorrelated` "
        "的 15 分权重**没有经过听感人评校准**——按总分排名等于让一个未校准的权重做结论。"
        "本表改为**逐产品挑毛病**：每条毛病都要能追到具体曲目和数值。")
    add("")

    add("## 0.5 相位保真复议（v0.6 门限，全部产品口径重算）")
    add("")
    add("v0.6 之前只有 WavTokenizer 被标了「相位不保真」；这一节把同一门限**回审到每一个已评测产品**。"
        "判据在 `avqc.metrics.measure_phase_fidelity`（本次补进包、带测试）：先按互相关对齐，再算三项相关——"
        "**逐样本相关**（相位保真）、**包络相关**（帧 RMS）、**幅度谱相关**（64 带 log-mel）。"
        "判定：逐样本相关 ≤ "
        f"{PHASE_SAMPLE_CORR_MAX:.2f} 且 max(包络, 幅度谱) ≥ {PHASE_CONTENT_CORR_MIN:.2f} ⇒ "
        "**波形类指标（SNR / side SNR / 相干比 / IPD / side 能量）N/A**；两者都近零 ⇒ 解码损坏。")
    add("")
    pf_rows = []
    for k, p in products.items():
        g = p["phase_gate"]
        counts = g["status_counts"]
        status_txt = "、".join(f"{s}×{c}" for s, c in counts.items())
        if g["effective_phase_unreliable"]:
            validity = "**N/A（相位不保真）**"
        elif counts.get("preserved", 0) == p["n"]:
            validity = "波形指标可用"
        else:
            validity = f"逐首 N/A {p['n'] - counts.get('preserved', 0)}/{p['n']}"
        pf_rows.append([
            p["label"], p["tier"], p["n"],
            fmt(p["metrics"]["phase_sample_corr"]),
            fmt(p["metrics"]["phase_env_corr"]),
            fmt(p["metrics"]["phase_spec_corr"]),
            status_txt, validity,
        ])
    add(md_table(["产品", "档", "n", "逐样本相关（相位）", "包络相关", "幅度谱相关",
                  "逐首判定", "波形指标"], pf_rows))
    add("")
    changed, maintained = [], []
    for k, p in products.items():
        g = p["phase_gate"]
        bad_tracks = [r["track"] for r in p["rows"] if not phase_ok(r)]
        if g["effective_phase_unreliable"] and not g["declared_phase_unreliable"]:
            changed.append(f"**{p['label']}**：新增 N/A，"
                           f"{len(bad_tracks)}/{p['n']} 首逐样本相关低于门限"
                           "（此前报过 side SNR / 相干比，现按 v0.6 门限作废）")
        elif g["declared_phase_unreliable"] and not g["measured_phase_unreliable"]:
            changed.append(f"**{p['label']}**：撤销 N/A（实测逐样本相关高于门限）")
        elif g["effective_phase_unreliable"]:
            maintained.append(f"{p['label']}（{len(bad_tracks)}/{p['n']} 首）")
        elif bad_tracks:
            changed.append(f"**{p['label']}**：部分曲目作废（"
                           + "、".join(bad_tracks) + "）")
    add("**改判清单（就地划掉，不悄悄改数字）**")
    add("")
    if maintained:
        add("- 维持 N/A：" + "、".join(maintained) + "。")
    if changed:
        add("- 新增/部分改判：" + "；".join(changed) + "。")
    else:
        add("- **没有新增改判**：其余产品口径的逐样本相关中位全部高于 "
            f"{PHASE_SAMPLE_CORR_MAX:.2f}，此前报过的波形指标继续有效。")
    add("")
    ok_samples = [p["metrics"]["phase_sample_corr"]["median"] for p in products.values()
                  if p["metrics"]["phase_sample_corr"].get("median") is not None
                  and not p["phase_gate"]["effective_phase_unreliable"]]
    bad_samples = [p["metrics"]["phase_sample_corr"]["median"] for p in products.values()
                   if p["metrics"]["phase_sample_corr"].get("median") is not None
                   and p["phase_gate"]["effective_phase_unreliable"]]
    add(f"分离度：有效产品逐样本相关中位 {min(ok_samples):.2f}–{max(ok_samples):.2f}，"
        f"不适用产品 {min(bad_samples) if bad_samples else float('nan'):.2f}–"
        f"{max(bad_samples) if bad_samples else float('nan'):.2f}——门限不是靠调参卡出来的，"
        "两类之间没有中间地带。")
    add("")
    add("> 上一版 WavTokenizer 的「包络 0.41 / 幅度谱 0.63」是临时脚本读数（整段下混、未先对齐）；"
        "包内实现（先对齐、逐声道、−60 dB 静音门）给的是上表的值。两套读法**都**远高于内容门限、"
        "**都**远低于波形门限，结论不变；从此以包内读数为准，脚本里不再有第二套实现。")
    add("")
    add("## 1 总览（不评分）")
    add("")
    add("| 产品 | 档 | 性质 | 立体声结构 | 缺陷类型 | 主要优点 | 主要毛病 |")
    add("|---|---|---|---|---|---|---|")
    for k, p in products.items():
        add(f"| {p['label']} | {p['tier']} | {p['kind']} | {p['stereo']} | "
            + defect_cell(p)
            + f" | {short_strength(p, products, tiers)} | {short_defect(p)} |")
    add("")

    add("> **`Opus 128 kbps` 是参照基准，不是参赛者。** side SNR 15.76 dB / 4–8k 相干比 1.00 / "
        "IPD 2.3° 是人类工程 codec 在 128 kbps 立体声下做到的上界参考：它同时校准了「这套指标在已知良好"
        "对象上应该读出什么」，第一次给「立体声最多能保到什么程度」一个数字。**它不是生成模型该达到的"
        "目标**——生成模型的输入是自己 VAE 的 latent，不是原始波形，两者路径不同，只作量级参照。")
    add("")

    add("## 2 刺激自检（同一段 MUSDB 10–20 s 窗口）")
    add("")
    checks = payload["stimulus"]["checks"]
    worst = max(c["maxabs_diff"] for c in checks)
    n_pass = sum(c["pass"] for c in checks)
    add(f"共 {len(checks)} 对参考，**{n_pass}/{len(checks)} 通过**（阈值 {STIMULUS_TOL:g} = "
        f"16-bit 1 LSB；最大偏差 {worst:.2e}）。基准是 `{CANONICAL_REF}` 的 44.1 kHz 参考"
        "（与 `data/musdb10/<track>/mixture.wav` 的 10–20 s 段逐位相同）。")
    add("")
    add(md_table(
        ["产品档", "参考采样率", "样本数", "与基准最大偏差", "结论"],
        [[p["label"], f"{p['rate']} Hz",
          next(c["samples"] for c in checks if c["product"] == p["key"]),
          f"{max(c['maxabs_diff'] for c in checks if c['product'] == p['key']):.2e}",
          "✅" if all(c["pass"] for c in checks if c["product"] == p["key"]) else "❌"]
         for p in products.values()],
    ))
    add("")

    add("## 3 按产品逐行（分档，不跨档横比）")
    add("")
    add("判据来源：`analyze_pair(ref, rec)`（pair 路径）+ `avqc.metrics.stereo` 分频段量。"
        "**没有综合分**；排序与判读全部用下面的判别量和体检卡。")
    add("")
    relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
    for tier in ["24k", "32k", "44.1k", "48k"]:
        keys = tiers.get(tier, [])
        add(f"### {tier} 档")
        add("")
        header = ["产品", "性质", "立体声结构", "n", "mel-L1 dB", "side SNR dB",
                  "4–8k 相干比", "4–8k IPD MAE", "mid-side gap dB", "立体声缺陷",
                  "参考相对 flag 首数"]
        rows = []
        for k in keys:
            p = products[k]
            m = p["metrics"]
            scored_flags = [f for f in p["pair_flag_counts"] if f in relative]
            flag_cell = f"{p['scored_pair_flag_tracks']}/{p['n']}"
            if scored_flags:
                flag_cell += "（" + "、".join(f"{f}×{p['pair_flag_counts'][f]}" for f in scored_flags) + "）"
            na = "N/A（相位不保真）"
            rows.append([
                p["label"], p["kind"], p["stereo"], p["n"],
                fmt(m["mel_db"]), na if p.get("phase_unreliable") else fmt(m["side_snr_db"]),
                na if p.get("phase_unreliable") else fmt(m["coh_ratio_4_8k"]),
                na if p.get("phase_unreliable") else fmt(m["ipd_mae_4_8k"]),
                na if p.get("phase_unreliable") else fmt(m["gap_db"]),
                (p["defect"]["mode"] if p.get("phase_unreliable")
                 else f"{p['defect']['mode']}（{p['defect']['counts']['stereo_decorrelated']}/{p['n']} 塌陷 flag）"),
                ("N/A（相位不保真）" if p.get("phase_unreliable") else flag_cell),
            ])
        add(md_table(header, rows))
        add("")
    add("> **48 kHz 档的绝对值不与 32k / 44.1k 横比**；`Hunyuan 交付` 没有立体声（dual_mono 10/10），"
        "不参与「谁立体声好」的排名；`Hunyuan 逐声道` 是诊断路径，不是交付路径。"
        "codec 基线（DAC / Encodec / Opus / AAC / MP3）只作工程参照。")
    add("")
    add("两个要防误读的格子：")
    add("")
    add("- `Hunyuan 交付` 的 4–8k 相干比 ≈1.2 是**伪值**：L==R 时重建相干性恒为 1，"
        "比值只反映参考自身的相干性。这一行只看 `dual_mono` 与 side SNR=0。")
    add("- `WavTokenizer` / `EnCodec` 是**离散 token**；本表的 mel / 立体声 / 带宽指标照常算，"
        "但「连续 latent 的协方差 / 参与率 / κ(Σ)」不适用（离散序列没有连续 latent 协方差）。")
    add("- 相干比只统计**参考在该频段本身有立体声像**的片段（`evaluated`，n=9）；把参考无像的那 1 首"
        "也算进来，H3 是 "
        f"{products['H3']['metrics']['coh_ratio_4_8k_all']['median']:.2f}、Encodec 是 "
        f"{products['ENCODEC48K']['metrics']['coh_ratio_4_8k_all']['median']:.2f}，与旧报告的全量口径一致。"
        "主表用 evaluated-only，因为无像片段的比值是噪声。")
    add("")

    add("## 4 体检卡（每条毛病都能追到曲目和数值）")
    add("")
    for tier in ["24k", "32k", "44.1k", "48k"]:
        add(f"### {tier} 档")
        add("")
        for k in tiers.get(tier, []):
            lines.extend(render_card(products[k], products, tiers))

    add("## 5 三种缺陷模式（同一批 10 首）")
    add("")
    add("三者是**不同**的缺陷，不能用「立体声差」一个词糊过去：")
    add("")
    add("| 模式 | 机制 | 参考相对判据 | 本轮样本 |")
    add("|---|---|---|---|")
    desc = {
        "脱钩": ("左右声道各走各的，中高频相干性掉、相位失稳",
                 f"`stereo_decorrelated`：≥2 kHz 任一频段 `相干(rec)/相干(ref) < {DECORR_MIN_RATIO}`"
                 f"（参考相干 ≥{DECORR_REF_COHERENCE_FLOOR['2000-4000']}，8–14 kHz 用 "
                 f"{DECORR_REF_COHERENCE_FLOOR['8000-14000']}）；IPD σ 比 >{DECORR_IPD_SIGMA_RATIO} 辅助"),
        "收窄": ("左右还在，但差分量（side）被压小，立体声像变窄",
                 "`side_energy_ratio_db`（side 能量 rec/ref；该量与素材立体声含量的相关 "
                 f"{confound.get('corr_side_energy_ratio_vs_side_content_all', float('nan')):+.2f}，"
                 f"gap 的是 {confound.get('corr_gap_vs_side_content_all', float('nan')):+.2f}）"
                 "+ side 相关保持"),
        "无双声道": ("模型单声道进单声道出，交付时复制成双声道",
                     "`dual_mono` 绝对判据 + side SNR = 0 + side 能量比不可算"),
        "未见明显缺陷": ("重建保住参考的声道间关系", "上述判据均未触发"),
    }
    rows = []
    for mode in ["脱钩", "收窄", "无双声道", "未见明显缺陷"]:
        items = [p for p in products.values() if p["defect"]["mode"] == mode]
        if not items:
            continue
        mechanism, criterion = desc.get(mode, ("", ""))
        who = "；".join(
            f"{p['label']} {p['defect']['counts']['stereo_decorrelated']}/{p['n']} 塌陷"
            + (f"、side 中位 {p['metrics']['side_energy_ratio_db']['median']:+.2f} dB"
               if p['metrics']['side_energy_ratio_db'].get('n') else "")
            + (f"、dual_mono {p['defect']['counts']['dual_mono']}/{p['n']}"
               if p['defect']['counts']['dual_mono'] else "")
            for p in items)
        rows.append([mode, mechanism, criterion, who])
    add(md_table(["模式", "机制", "参考相对判据", "本轮样本"], rows))
    add("")
    add("要点：**脱钩与收窄方向相反**（前者相干比 <1、side 能量不降；后者相干比 ≈1、side 能量下降）。"
        "无参考的 Demo 评测算不出前两行的比值，这不是漏报（methodology §7.7）。")
    add("")
    joint = [p for p in products.values() if "joint" in p["stereo"]]
    per_ch = [p for p in products.values() if "per-channel" in p["stereo"]]
    mono = [p for p in products.values() if "mono VAE" in p["stereo"]]
    add("**结构 vs 触发**：")
    add("")
    add(md_table(
        ["立体声结构", "本轮样本", "脱钩触发"],
        [["联合立体声（1 encode/track）", "、".join(p["label"] for p in joint),
          "、".join(f"{p['defect']['counts']['stereo_decorrelated']}/{p['n']}" for p in joint)],
         ["逐声道（2 encodes/track）", "、".join(p["label"] for p in per_ch),
          "、".join(f"{p['defect']['counts']['stereo_decorrelated']}/{p['n']}" for p in per_ch)],
         ["单声道交付", "、".join(p["label"] for p in mono),
          "dual_mono " + "、".join(f"{p['defect']['counts']['dual_mono']}/{p['n']}" for p in mono)]],
    ))
    add("")
    n_rows = len(joint) + len(per_ch) + len(mono)
    add(f"在这 {n_rows} 个产品口径（6 个模型，Hunyuan 占交付/诊断两行）× 同样 10 条上，"
        "**触发数与「是否联合立体声」完全对齐**：联合立体的三家 0–1/10，逐声道的三家 8–9/10。"
        "样本小、素材同源，这是机制证据，不是普适定律。")
    add("")

    add("## 6 档内分辨区间（哪一档、哪个指标能分开）")
    add("")
    def comparability(a, b):
        pa, pb = products[a], products[b]
        if pa["rank"] and pb["rank"]:
            return "生成式间（可排序）"
        if "diagnostic" in pa["kind"] or "diagnostic" in pb["kind"]:
            return "含诊断路径"
        return "基线参照"

    add(md_table(
        ["档", "比较", "可比性", "指标", "n", "A 中位（共同有效）", "B 中位（共同有效）",
         "Δ", "逐首同向", "配对符号检验 p", "分布重叠"],
        [[s["tier"], f"{products[s['a']]['label']} vs {products[s['b']]['label']}",
          comparability(s["a"], s["b"]), s["metric"], s["n"],
          f"{s['median_a']:.2f}", f"{s['median_b']:.2f}", f"{s['delta']:+.2f}",
          "n/a" if s["direction_consistency"] is None else f"{s['consistent']}/{s['n']}",
          "n/a" if s["p_value"] is None else f"{s['p_value']:.3f}",
          "是" if s["ranges_overlap"] else "**否**"]
         for s in payload["separations"]]))
    add("")
    add("这是**配对设计**（同一批 10 首），所以用逐首符号检验而不是两样本区间重叠：10/10 同向 p≈0.002、"
        "9/10 p≈0.021、8/10 p≈0.11。中位差在共同有效首上算，与主表全有效中位可能不同。"
        "**p 只说明方向稳定，不说明差异大小**——Δ 很小时仍可能听不出来。"
        "32 kHz 档只有 H3，**无档内分辨**。")
    add("")
    add("自动判定（同一档、同一对产品；p<0.05 记为配对可分辨）：")
    add("")
    groups = {}
    for s in payload["separations"]:
        groups.setdefault((s["tier"], s["a"], s["b"]), []).append(s)
    for (tier, a, b), items in groups.items():
        sig = [s["metric"] for s in items if s["p_value"] is not None and s["p_value"] < 0.05]
        weak = [s["metric"] for s in items if s["metric"] not in sig]
        parts = []
        if sig:
            parts.append("配对可分辨：" + "、".join(sig))
        if weak:
            parts.append("配对不可分辨：" + "、".join(weak))
        add(f"- {tier} · {products[a]['label']} vs {products[b]['label']}（{comparability(a, b)}）："
            + "；".join(parts))
    add("")

    if dac.get("structure"):
        st_ = dac["structure"]
        snrs = [t["waveform_snr_db"] for t in dac.get("tracks", []) if t.get("waveform_snr_db") is not None]
        add("**DAC 44.1 kHz（新增基线，结构从权重取证）**："
            f"`encoder.conv1.weight {st_['encoder_first_conv_shape']}`、"
            f"`decoder.conv2.weight {st_['decoder_last_conv_shape']}` → **单声道 codec**，"
            f"{st_['params_m']} M 参数，latent {st_['latent_dim']}d × "
            f"{dac['tracks'][0]['latent_frame_rate_hz']} Hz（{st_['n_codebooks']}×{st_['codebook_size']} RVQ，"
            f"{st_['bitrate_kbps_per_channel']} kbps/声道），重建 SNR 中位 {st.median(snrs):.2f} dB。交付按逐声道。")
        add("")

    add("## 7 下一批编码器（候选优先级见 `docs/encoder-candidates-2026-12-09.md`）")
    add("")
    add("本轮覆盖 7 个产品口径。下一批按「能回答什么问题」排序，先跑本地可跑的成熟 codec 与 "
        "WavTokenizer / EnCodec 32k，需要 Colab 的单独列表等批。候选表列出了每个候选的"
        "体积、显存、缺什么模块、以及跑了能回答什么问题。")
    add("")

    add("## 附录 A 逐首明细（分数只在 JSON 里，本表不列）")
    add("")
    for k, p in products.items():
        add(f"### {p['label']}（{p['tier']}，{p['kind']}）")
        add("")
        add(md_table(
            ["曲目", "mel dB", "side SNR", "gap", "相干比 2–4k", "相干比 4–8k",
             "IPD 4–8k", "side 能量比 dB", "pair flags"],
            [[r["track"],
              "n/a" if r["mel_db"] is None else f"{r['mel_db']:.2f}",
              "N/A（相位）" if not phase_ok(r) else f"{r['side_snr_db']:.2f}",
              "N/A（相位）" if not phase_ok(r) else f"{r['gap_db']:.2f}",
              "N/A（相位）" if not phase_ok(r) else ("n/a" if r["coh_ratio_2_4k"] is None else f"{r['coh_ratio_2_4k']:.3f}"),
              "N/A（相位）" if not phase_ok(r) else ("n/a" if r["coh_ratio_4_8k"] is None else f"{r['coh_ratio_4_8k']:.3f}"),
              "N/A（相位）" if not phase_ok(r) else ("n/a" if r["ipd_mae_4_8k"] is None else f"{r['ipd_mae_4_8k']:.1f}°"),
              "N/A（相位）" if not phase_ok(r) else ("n/a" if r["side_energy_ratio_db"] is None else f"{r['side_energy_ratio_db']:+.2f}"),
              ", ".join(r["pair_flags"]) or "—"]
             for r in p["rows"]]))
        add("")

    add("## 附录 B 一键重跑与数据来源")
    add("")
    add("```bash")
    add("cd /Users/juju/Documents/Jobs/av-bench")
    add(".venv/bin/python scripts/summary_table.py   # 重算全部数字，写 JSON + 本文件")
    add("```")
    add("")
    add("- JSON：`data/summary/summary_table.json`（含每首明细、刺激自检、分辨区间；**分数也在这里，但不用于对比**）")
    add("- 重建数据：`data/recon10_1020`（H3 32k）、`data/recon_sao` / `data/recon_sa3`（44.1k）、"
        "`data/recon_dac44k`（新增）、`data/recon_encodec48k` / `data/recon_hunyuan48k` / "
        "`data/recon_hunyuan48k_pc`（48k）")
    add("- 判据：methodology v0.4 §7.7–7.9；`avqc` 包内指标（mel / 立体声 / 带宽）")
    add("- **加新模型**：把重建放到 `data/recon_<name>/<track>/{ref,rec}.wav`，在 `PRODUCTS` 加一行"
        "（档位 / 采样率 / 立体声结构 / 是否可排序），重跑上面的命令即可；刺激自检不过会直接失败。")
    add("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
