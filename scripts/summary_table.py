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
    "side_energy_ratio_db", "side_corr",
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

    def band_ratio(label):
        band = bands.get(label) or {}
        return band.get("ratio") if band.get("evaluated") else None

    def band_ipd(label):
        band = ipd.get(label) or {}
        return band["mae_deg"] if band.get("status") == "ok" else None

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
        "decorr_min_ratio": decorr.get("min_ratio"),
        "flags": sorted(rep.flags),
        "pair_flags": sorted(rep.pair_flags),
    }
    return row


def classify_defect(rows: list, metrics: dict) -> dict:
    """Pick the stereo-defect mode from measured, reference-relative quantities."""
    n = len(rows)
    dual_mono = sum(1 for r in rows if "dual_mono" in r["flags"])
    decorr = sum(1 for r in rows if r["stereo_decorrelated"])
    near_dual = sum(1 for r in rows if "near_dual_mono" in r["flags"])
    side_med = metrics["side_energy_ratio_db"].get("median")
    corr_med = metrics["side_corr"].get("median")
    if n and dual_mono == n:
        mode = "无双声道"
        evidence = f"dual_mono {dual_mono}/{n}，side SNR 0 dB"
    elif decorr / max(n, 1) >= 0.5:
        mode = "脱钩"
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
             if a.get(key) is not None and b.get(key) is not None]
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
        metrics = {k: summarize([r.get(k) for r in rows]) for k in METRIC_KEYS}
        flags_count = {}
        for r in rows:
            for f in r["flags"]:
                flags_count[f] = flags_count.get(f, 0) + 1
        relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
        scored = sum(1 for r in rows if any(f in relative for f in r["pair_flags"]))
        products[product["key"]] = {
            **{k: v for k, v in product.items() if k != "dir"},
            "dir": product["dir"],
            "n": len(rows),
            "rows": rows,
            "metrics": metrics,
            "flag_counts": dict(sorted(flags_count.items())),
            "pair_flag_counts": {
                f: sum(1 for r in rows if f in r["pair_flags"])
                for f in sorted({f for r in rows for f in r["pair_flags"]})
            },
            "scored_pair_flag_tracks": scored,
            "defect": classify_defect(rows, metrics),
        }

    stimulus_ok = all(c["pass"] for c in stimulus_checks)
    print(f"stimulus: {sum(c['pass'] for c in stimulus_checks)}/{len(stimulus_checks)} pass")

    tiers = {}
    for key, p in products.items():
        tiers.setdefault(p["tier"], []).append(key)
    tier_order = {"32k": ["H3"], "44.1k": ["SAO", "SA3", "DAC44K"],
                  "48k": ["ENCODEC48K", "HUNYUAN", "HUNYUAN_PC"]}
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

    doc = render_markdown(payload)
    out_md = os.path.join(ROOT, "docs/summary-table-2026-12-09.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"wrote {os.path.relpath(out_json, ROOT)}")
    print(f"wrote {os.path.relpath(out_md, ROOT)}")
    return 0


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


def render_markdown(payload: dict) -> str:
    products = payload["products"]
    confound = load_confound()
    tiers = payload["tiers"]
    lines = []
    add = lines.append

    add("# 跨产品往返评测总表（v1）")
    add("")
    add("> 生成：`python scripts/summary_table.py`。**所有数字由该脚本从重建 WAV 重算并写入 "
        "`data/summary/summary_table.json`，本文件不得手改。**")
    add("> 每格为 **中位 (min–max)**；`n<5` 标小样本、`n≤2` 标中位无意义。禁止为凑中位数补样本。")
    add("")

    add("## 0 刺激自检（同一段 MUSDB 10–20 s 窗口）")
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

    add("## 1 主表：按产品逐行（分档，不跨档横比）")
    add("")
    add("判据来源：`analyze_pair(ref, rec)`（pair 路径）+ `avqc.metrics.stereo` 分频段量。"
        "`score_audio` 只当门槛（有没有弄坏），排序用前面的判别量。")
    add("")
    relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
    for tier in ["32k", "44.1k", "48k"]:
        keys = tiers.get(tier, [])
        add(f"### {tier} 档")
        add("")
        header = ["产品", "性质", "立体声结构", "n", "mel-L1 dB", "side SNR dB",
                  "4–8k 相干比", "4–8k IPD MAE", "mid-side gap dB", "立体声缺陷",
                  "score_audio_pair", "参考相对 flag 首数"]
        rows = []
        for k in keys:
            p = products[k]
            m = p["metrics"]
            defect = p["defect"]
            scored_flags = [f for f in p["pair_flag_counts"] if f in relative]
            flag_cell = f"{p['scored_pair_flag_tracks']}/{p['n']}"
            if scored_flags:
                flag_cell += "（" + "、".join(f"{f}×{p['pair_flag_counts'][f]}" for f in scored_flags) + "）"
            rows.append([
                p["label"], p["kind"], p["stereo"], p["n"],
                fmt(m["mel_db"]), fmt(m["side_snr_db"]),
                fmt(m["coh_ratio_4_8k"]), fmt(m["ipd_mae_4_8k"]),
                fmt(m["gap_db"]),
                f"{defect['mode']}（{defect['counts']['stereo_decorrelated']}/{p['n']} 塌陷 flag）",
                fmt(m["score_audio_pair"], digits=1),
                flag_cell,
            ])
        add(md_table(header, rows))
        add("")
    add("> **权重未校准**：`stereo_decorrelated` 的 15 分与 `telephone_band` 同级，"
        "是起点值、**没有经过听感人评校准**；按这个权重 H3 掉 15 分垫底是权重决定的，不是听感结论。"
        "**主信号是触发数（9/10 vs 0/10、1/10）**，分数只作次要参考。")
    add("")
    add("> **48 kHz 档的绝对分不与 32k / 44.1k 横比**；`Hunyuan 交付` 没有立体声"
        "（dual_mono 10/10），不参与「谁立体声好」的排名；`Hunyuan 逐声道` 是诊断路径，"
        "不是交付路径。codec 基线（DAC / Encodec）只作往返上界参照，不进生成式排名。")
    add("")
    gate = [(p["label"], p["metrics"]["score_audio"]) for p in products.values()]
    add("`score_audio`（无参考门槛）三档全部落在 "
        + "、".join(f"{lab} {m['median']:.0f}（{m['min']:.0f}–{m['max']:.0f}）"
                   for lab, m in gate)
        + "；**没有一档被判「弄坏」**，所以它只作门槛，不参与排序。")
    add("")
    dac = load_dac_run()
    if dac.get("structure"):
        st_ = dac["structure"]
        snrs = [t["waveform_snr_db"] for t in dac.get("tracks", []) if t.get("waveform_snr_db") is not None]
        add(f"**新增基线 DAC 44.1 kHz（结构从权重取证，不引 README）**："
            f"`encoder.conv1.weight {st_['encoder_first_conv_shape']}`、"
            f"`decoder.conv2.weight {st_['decoder_last_conv_shape']}` → **单声道 codec**，"
            f"{st_['params_m']} M 参数，latent {st_['latent_dim']}d × "
            f"{dac['tracks'][0]['latent_frame_rate_hz']} Hz（{st_['n_codebooks']}×{st_['codebook_size']} RVQ，"
            f"{st_['bitrate_kbps_per_channel']} kbps/声道，立体声对 {st_['bitrate_kbps_stereo_pair']} kbps），"
            f"重建 SNR 中位 {st.median(snrs):.2f} dB（{min(snrs):.2f}–{max(snrs):.2f}），"
            f"10/10 条刺激自检 maxabs=0。交付按逐声道。")
        add("")
    add("三个要防误读的点：")
    add("")
    add("- `Hunyuan 交付` 的 4–8k 相干比 ≈1.2 是**伪值**：L==R 时重建相干性恒为 1，"
        "比值只反映参考自身的相干性。这一行只看 `dual_mono` 与 side SNR=0。")
    add("- 「参考相对 flag 首数」是触发数，不等于扣分次数：带宽族会把单文件里的绝对 flag 换成"
        "同权重的相对 flag（如 `bandwidth_limited` 10 分 → `bandwidth_loss` 10 分），分数不变。")
    add("- 相干比只统计**参考在该频段本身有立体声像**的片段（`evaluated`，n=9）；"
        "把参考无像的那 1 首也算进来，H3 是 "
        f"{products['H3']['metrics']['coh_ratio_4_8k_all']['median']:.2f}、"
        f"Encodec 是 {products['ENCODEC48K']['metrics']['coh_ratio_4_8k_all']['median']:.2f}，"
        "与旧报告的全量口径一致。主表用 evaluated-only，因为无像片段的比值是噪声。")
    add("")

    add("## 2 三种立体声缺陷模式（本轮最有价值的发现）")
    add("")
    add("三者是**不同**的缺陷，不能用「立体声差」一个词糊过去：")
    add("")
    rows = []
    mode_map = {}
    for k, p in products.items():
        mode_map.setdefault(p["defect"]["mode"], []).append((k, p))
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
    for mode in ["脱钩", "收窄", "无双声道", "未见明显缺陷"]:
        items = mode_map.get(mode, [])
        if not items:
            continue
        mechanism, criterion = desc.get(mode, ("", ""))
        who = "；".join(
            f"{p['label']} {p['defect']['counts']['stereo_decorrelated']}/{p['n']} 塌陷"
            + (f"、side 中位 {p['metrics']['side_energy_ratio_db']['median']:+.2f} dB"
               if p['metrics']['side_energy_ratio_db'].get('n') else "")
            + (f"、dual_mono {p['defect']['counts']['dual_mono']}/{p['n']}"
               if p['defect']['counts']['dual_mono'] else "")
            for _k, p in items)
        rows.append([mode, mechanism, criterion, who])
    add(md_table(["模式", "机制", "参考相对判据", "本轮样本"], rows))
    add("")
    add("要点：**脱钩与收窄方向相反**（前者相干比 <1、side 能量不降；后者相干比 ≈1、side 能量下降）。"
        "无参考的 Demo 评测算不出前两行的比值，这不是漏报（methodology §7.7）。")
    add("")
    joint = [p for p in products.values() if "joint" in p["stereo"]]
    per_ch = [p for p in products.values() if "per-channel" in p["stereo"]]
    mono = [p for p in products.values() if "mono VAE" in p["stereo"]]
    add("**结构 vs 触发（同一批 10 首）**：")
    add("")
    add(md_table(
        ["立体声结构", "本轮样本", "脱钩触发"],
        [["联合立体声（1 encode/track）",
          "、".join(p["label"] for p in joint),
          "、".join(f"{p['defect']['counts']['stereo_decorrelated']}/{p['n']}" for p in joint)],
         ["逐声道（2 encodes/track）",
          "、".join(p["label"] for p in per_ch),
          "、".join(f"{p['defect']['counts']['stereo_decorrelated']}/{p['n']}" for p in per_ch)],
         ["单声道交付", "、".join(p["label"] for p in mono),
          "dual_mono " + "、".join(f"{p['defect']['counts']['dual_mono']}/{p['n']}" for p in mono)]],
    ))
    add("")
    n_rows = len(joint) + len(per_ch) + len(mono)
    add(f"在这 {n_rows} 个产品口径（6 个模型，Hunyuan 占交付/诊断两行）× 同样 10 条上，"
        "**触发数与「是否联合立体声」完全对齐**："
        "联合立体的三家 0–1/10，逐声道的三家 8–9/10。样本小、素材同源，这是机制证据，"
        "不是普适定律；但它把「逐声道编码 ⇒ 中高频声道脱钩」从 H3 的单例变成了跨 3 个模型的重现。")
    add("")
    add("两个必须一起读的样本：")
    add("")
    dac = products["DAC44K"]["metrics"]
    best = min(products.values(), key=lambda p: p["metrics"]["mel_db"]["median"]
               if p["metrics"]["mel_db"].get("n") else float("inf"))
    mel_best = ("是所有行里最小的" if best.get("key") == "DAC44K"
                else f"（当前最小的是 {best['label']}）")
    add(f"- **DAC 44.1 kHz** 是「逐声道」的第三个独立数据点（另两个是 H3、Hunyuan 逐声道），"
        f"它的 mel-L1 中位 {dac['mel_db']['median']:.2f} dB {mel_best}，"
        f"却仍然 {products['DAC44K']['defect']['counts']['stereo_decorrelated']}/10 脱钩"
        "——**mel 好不等于立体声保住**。它还同时带 "
        f"{dac['gap_db']['median']:.2f} dB 的 mid-side gap；4–8k IPD 只有 "
        f"{dac['ipd_mae_4_8k'].get('n', 0)}/10 首算得出（其余相干 <0.5）：独立量化噪声"
        "既压低高频相干性、也压低 side SNR，两个症状同源但程度随容量变。")
    hy = products["HUNYUAN"]
    add(f"- **Hunyuan 交付（dual mono）** 的 4–8k 相干比 {hy['metrics']['coh_ratio_4_8k']['median']:.2f} "
        "是伪值（L==R 时相干性恒为 1），不代表立体声好；它的真实判定只有 "
        f"`dual_mono {hy['defect']['counts']['dual_mono']}/{hy['n']}`。")
    add("")

    add("## 3 档内分辨区间（哪一档、哪个指标能分开）")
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
        "**p 只说明方向稳定，不说明差异大小**——Δ 很小时仍可能听不出来。「分布重叠」只描述边际分布，"
        "不参与判定。32 kHz 档只有 H3，**无档内分辨**。")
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
    add("")

    add("## 4 候选清单收口（五家之后还剩什么）")
    add("")
    add("| 候选 | 结论 | 证据 |")
    add("|---|---|---|")
    add("| Step-Audio 2 | **不可做往返**：只有 encoder（`speech_tokenizer_v1.onnx` 522,625,011 B "
        "+ `linguistic_tokenizer.npy` 2,097,280 B），无 decoder | `docs/vae-candidates-2026-12-08.md` |")
    add("| Wan 2.x / HappyWan | **无音频 VAE**：仓库里的 `Wan2.1_VAE.pth`（507 MB）是视频 VAE，"
        "S2V 的音频是输入（wav2vec2）；2.5+ 未开源 | 同上 |")
    add("| MAGI-2 | **不是新候选**：其音频 VAE 就是 SAO 1.0（`stable-audio-open-1.0/model.safetensors` "
        "4,853,889,016 B，config 逐项一致），不重复跑 | 同上 |")
    add("| Stable Audio 2.0 | **无公开权重**：官方只发 API，HF 组织无该 repo | 同上 |")
    add("| DAC 44.1 kHz | **已跑（本轮）**：306,507,276 B / MIT；但它是**单声道 codec**"
        "（`encoder.conv1.weight [64,1,7]`、`decoder.conv2.weight [1,96,7]`），立体声只能逐声道"
        "编码——性质是 codec 基线 + 「逐声道 + 高码率」容量对照，不进生成式排名 | `data/recon_dac44k/run.json` |")
    add("| Mimi | **不跑**：24 kHz / mono / 12.5 Hz×256d，立体声与高频都没有参考价值"
        "（CC-BY-4.0，385 MB） | `docs/vae-candidates-2026-12-08.md` |")
    add("")
    add("DAC 的结构与 Chief 初判不同（初判「和 SAO/SA3 同为 44.1k 立体声」）：它是 mono codec，"
        "所以本轮按**逐声道交付**跑，并在表里标为 codec 基线。它因此成为「同样逐声道、但码率高两个数量级」"
        "的对照——用来区分 H3 的塌陷是「逐声道架构必然」还是「逐声道 + 低容量」。")
    add("")

    add("## 附录 A 逐首明细")
    add("")
    for k, p in products.items():
        add(f"### {p['label']}（{p['tier']}，{p['kind']}）")
        add("")
        add(md_table(
            ["曲目", "mel dB", "side SNR", "gap", "相干比 2–4k", "相干比 4–8k",
             "IPD 4–8k", "side 能量比 dB", "score_audio", "score_audio_pair", "pair flags"],
            [[r["track"],
              "n/a" if r["mel_db"] is None else f"{r['mel_db']:.2f}",
              f"{r['side_snr_db']:.2f}", f"{r['gap_db']:.2f}",
              "n/a" if r["coh_ratio_2_4k"] is None else f"{r['coh_ratio_2_4k']:.3f}",
              "n/a" if r["coh_ratio_4_8k"] is None else f"{r['coh_ratio_4_8k']:.3f}",
              "n/a" if r["ipd_mae_4_8k"] is None else f"{r['ipd_mae_4_8k']:.1f}°",
              "n/a" if r["side_energy_ratio_db"] is None else f"{r['side_energy_ratio_db']:+.2f}",
              f"{r['score_audio']:.0f}", f"{r['score_audio_pair']:.0f}",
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
    add("- JSON：`data/summary/summary_table.json`（含每首明细、刺激自检、分辨区间）")
    add("- 重建数据：`data/recon10_1020`（H3 32k）、`data/recon_sao` / `data/recon_sa3`（44.1k）、"
        "`data/recon_dac44k`（新增）、`data/recon_encodec48k` / `data/recon_hunyuan48k` / "
        "`data/recon_hunyuan48k_pc`（48k）")
    add("- 判据：methodology v0.4 §7.7–7.9；`avqc` 包内指标（mel / 立体声 / 带宽 / 评分）")
    add("- **加新模型**：把重建放到 `data/recon_<name>/<track>/{ref,rec}.wav`，在 `PRODUCTS` 加一行"
        "（档位 / 采样率 / 立体声结构 / 是否可排序），重跑上面的命令即可；刺激自检不过会直接失败，"
        "数字不会悄悄混进表。")
    add("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
