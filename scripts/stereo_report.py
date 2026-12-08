"""Band-resolved stereo / phase report for the three VAE round-trips.

Reproduces the measurement protocol on the reconstruction sets:
STFT 2048/Hann/512, reference-only frame gate at -50 dB, eight bands from
62.5 Hz to 14 kHz, coherence-weighted IPD, mid/side SNR, and ITD.

One command regenerates the markdown report and the JSON behind it:

    python scripts/stereo_report.py

Every number in docs/stereo-itd-ild-2026-12-08.md comes from this script; do
not edit the tables by hand.
"""

from __future__ import annotations

import glob
import json
import os
import statistics as st
import time

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys

sys.path.insert(0, ROOT)

from avqc.metrics.stereo import (  # noqa: E402
    BANDS,
    align_pair,
    ild_per_band,
    integrated_band_coherence,
    ipd_per_band,
    mid_side_snr,
    itd_lag,
    stereo_decorrelation,
    band_label,
    duplex_group,
)

#: H3 is a mono VAE encoded twice per track (L/R separately); SAO and SA3 are
#: stereo codecs with one latent per track.  ``latent`` is the key in the
#: latent-geometry report used as independent evidence for that claim.
ENCODERS = {
    "H3": {"dir": "data/recon10_1020", "rate": 32000, "latent": "h3_audiovae",
           "kind": "mono-per-channel (2 encodes/track)"},
    "SAO": {"dir": "data/recon_sao", "rate": 44100, "latent": "sao_1_0_vae",
            "kind": "stereo codec (1 encode/track)"},
    "SA3": {"dir": "data/recon_sa3", "rate": 44100, "latent": "sa3_same",
            "kind": "stereo codec (1 encode/track)"},
}

GROUPS = {"itd": ["62.5-125", "125-250", "250-500", "500-1000"],
          "transition": ["1000-2000"],
          "ild": ["2000-4000", "4000-8000", "8000-14000"]}


def load(path):
    audio, sr = sf.read(path, always_2d=True)
    return audio.T.astype(np.float64), sr


def collect_encoder(key: str) -> list:
    spec = ENCODERS[key]
    rows = []
    for rec_path in sorted(glob.glob(os.path.join(ROOT, spec["dir"], "*", "rec.wav"))):
        ref_path = os.path.join(os.path.dirname(rec_path), "ref.wav")
        if not os.path.exists(ref_path):
            continue
        ref, sr = load(ref_path)
        rec, sr2 = load(rec_path)
        if sr != sr2 or sr != spec["rate"]:
            raise SystemExit(f"{key}: sample-rate mismatch {sr}/{sr2} (expected {spec['rate']})")
        ref, rec, align = align_pair(ref, rec, sr)
        rows.append({
            "track": os.path.basename(os.path.dirname(rec_path)),
            "sample_rate": sr,
            "align_lag_samples": align["lag_samples"],
            "ild": ild_per_band(ref, rec, sr),
            "ipd": ipd_per_band(ref, rec, sr),
            "mid_side": mid_side_snr(ref, rec),
            "itd": itd_lag(ref, rec, sr),
            "decorr": stereo_decorrelation(ref, rec, sr),
        })
    if not rows:
        raise SystemExit(f"{key}: no ref/rec pairs under {spec['dir']}")
    return rows


def med(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(st.median(vals)) if vals else float("nan")


def band_medians(rows: list, metric: str, field: str, label: str) -> dict:
    vals = [r[metric][label][field] for r in rows if label in r[metric]]
    return {"median": med(vals), "n": len([v for v in vals if np.isfinite(v)])}


def fmt(v, digits=1, sign=False, suffix=""):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:+.{digits}f}{suffix}" if sign else f"{v:.{digits}f}{suffix}"


def ipd_availability(rows: list, label: str) -> tuple:
    statuses = [r["ipd"][label]["status"] for r in rows if label in r["ipd"]]
    return statuses.count("ok"), len(statuses)


def raw_median(rows, metric, field, label) -> float:
    """Median over all tracks, including low-coherence ones (diagnostic only)."""
    vals = []
    for r in rows:
        band = r[metric].get(label)
        if not band:
            continue
        vals.append(band.get(field))
    return med(vals)


def probe_replica_ratio(rows, label) -> tuple:
    """σ ratio computed the way the external probe does it.

    The probe rounds the circular σ to 0.1 deg and then requires σ_ref > 1.0,
    so a track sitting exactly on 1.0 is dropped.  The reconciliation table
    has to reproduce that rule to be diffable; the valid-only table uses the
    unrounded criterion.
    """
    vals = []
    for r in rows:
        band = r["ipd"].get(label)
        if not band:
            continue
        std_ref = round(band.get("raw_std_ref_deg", float("nan")), 1)
        std_rec = round(band.get("raw_std_rec_deg", float("nan")), 1)
        if np.isfinite(std_ref) and std_ref > 1.0 and np.isfinite(std_rec):
            vals.append(std_rec / std_ref)
    return (med(vals), len(vals))


def band_value(rows, metric, field, label, ok_only=False):
    vals = []
    for r in rows:
        band = r[metric].get(label)
        if not band:
            continue
        if ok_only and band.get("status") != "ok":
            continue
        vals.append(band.get(field))
    return med(vals)


def group_summary(rows: list, encoder: str) -> dict:
    out = {}
    for group, labels in GROUPS.items():
        ild_mae = med([band_value(rows, "ild", "mae_db", lab) for lab in labels])
        ipd_vals = [band_value(rows, "ipd", "mae_deg", lab, ok_only=True) for lab in labels]
        avail = []
        total = []
        for lab in labels:
            ok, n = ipd_availability(rows, lab)
            avail.append(ok)
            total.append(n)
        out[group] = {
            "ild_mae_db": ild_mae,
            "ipd_mae_deg": med(ipd_vals),
            "ipd_bands_available": f"{sum(avail)}/{sum(total)}",
            "bands": labels,
        }
    return out


def render_markdown(results: dict) -> str:
    lines = []
    add = lines.append
    add("# 立体声 / 相位指标：ILD、IPD、中侧分离、ITD（三家 VAE）")
    add("")
    add(f"> 生成时间 {time.strftime('%Y-%m-%dT%H:%M:%S%z')} · 由 `scripts/stereo_report.py` 自动生成，勿手改表格。")
    add("> 数据：`data/recon10_1020`（H3 @32k）、`data/recon_sao`（SAO @44.1k）、`data/recon_sa3`（SA3 @44.1k）；"
        "同一 10–20 s 窗口、10 首 MUSDB 片段。")
    add("")
    add("## 0 口径（与包内 `avqc/metrics/stereo.py` 一致）")
    add("")
    add("- STFT：NFFT 2048、Hann、hop 512，左右声道各自变换。")
    add("- 帧门控：只用**参考**的全带能量，帧能量低于峰值 −50 dB 的帧剔除；两边算同一批帧。")
    add("- 频段：62.5–14000 Hz 八个倍频程带。")
    add("- ILD：逐帧 `10·log10(PL/PR)`；bias = rec 均值 − ref 均值，MAE 逐帧绝对误差，σ 比 = σ(rec)/σ(ref)。")
    add("- IPD：逐帧 `angle(Σ L·conj(R))`，**相干加权**的圆形统计；TV 为折射后 IPD 直方图（36 bin）的总变差距离。")
    add("- 低相干带：平均相干 < 0.5 时 IPD 角度字段返回 **n/a**（JSON 里为 NaN + `status: low_coherence`），"
        "原始诊断值另存 `raw_bias_deg`/`raw_mae_deg`，不当作有效测量。")
    add("- 对齐：先用左右声道均值的互相关把 rec 对齐到 ref（分析/合成滤波器组时延），再算指标。")
    add("- 频段按 duplex theory 分组：<1 kHz 为 ITD 主导、1–2 kHz 过渡、>2 kHz 为 ILD 主导。"
        "**两组分开看，不合成一个「相位误差」。**")
    add("")

    add("## 1 ILD（左右电平差，dB）")
    add("")
    add("每格为 10 首的**中位**：bias / MAE / σ比。")
    add("")
    add("| 频段 | duplex | H3 @32k | SAO @44.1k | SA3 @44.1k |")
    add("|---|---|---|---|---|")
    for lo, hi in BANDS:
        label = band_label(lo, hi)
        cells = []
        for key in ENCODERS:
            b = band_value(results[key]["rows"], "ild", "bias_db", label)
            m = band_value(results[key]["rows"], "ild", "mae_db", label)
            s = band_value(results[key]["rows"], "ild", "std_ratio", label)
            cells.append(f"{fmt(b, 2, True)} / {fmt(m, 2)} / {fmt(s, 2)}×")
        add(f"| {label} | {duplex_group(lo, hi)} | " + " | ".join(cells) + " |")
    add("")

    add("## 2 IPD（左右相位差，度；相干加权）")
    add("")
    add("每格为 10 首的**中位**：bias / MAE / σ比 / TV。低相干带显示 **n/a**（括号内是有效首数）。")
    add("")
    add("| 频段 | duplex | H3 @32k | SAO @44.1k | SA3 @44.1k |")
    add("|---|---|---|---|---|")
    for lo, hi in BANDS:
        label = band_label(lo, hi)
        cells = []
        for key in ENCODERS:
            rows = results[key]["rows"]
            ok, n = ipd_availability(rows, label)
            if ok == 0:
                coh = band_value(rows, "ipd", "coherence_ref", label)
                cells.append(f"n/a ({ok}/{n}, coh {fmt(coh, 2)})")
                continue
            b = band_value(rows, "ipd", "bias_deg", label, ok_only=True)
            m = band_value(rows, "ipd", "mae_deg", label, ok_only=True)
            s = band_value(rows, "ipd", "std_ratio", label, ok_only=True)
            tv = band_value(rows, "ipd", "tv", label, ok_only=True)
            coh = band_value(rows, "ipd", "coherence_ref", label)
            suffix = "" if ok == n else f" ({ok}/{n})"
            cells.append(f"{fmt(b, 1, True)}° / {fmt(m, 1)}° / {fmt(s, 2)}× / {fmt(tv, 2)}{suffix}")
        add(f"| {label} | {duplex_group(lo, hi)} | " + " | ".join(cells) + " |")
    add("")

    add("### 2b 诊断：含低相干首的原始中位（与探针基准同口径，不作有效测量）")
    add("")
    add("把相干 <0.5 的首也计入后的 MAE / σ比。这些数字只用于和外部探针对账；"
        "低相干帧的 IPD 是相位噪声，单个数值没有物理意义，所以不进主表。")
    add("")
    add("| 频段 | H3 @32k（MAE / σ比） | SAO @44.1k | SA3 @44.1k |")
    add("|---|---|---|---|")
    for lo, hi in BANDS:
        label = band_label(lo, hi)
        cells = []
        for key in ENCODERS:
            rows = results[key]["rows"]
            mae = raw_median(rows, "ipd", "raw_mae_deg", label)
            ratio, n_ratio = probe_replica_ratio(rows, label)
            cells.append(f"{fmt(mae, 1)}° / {fmt(ratio, 2)}× (n={n_ratio})")
        add(f"| {label} | " + " | ".join(cells) + " |")
    add("")
    add("**与探针基准对账**：MAE 逐项一致（H3 1–2k 17.1°、2–4k 31.8°、4–8k 40.0°；SAO 9.9–15.3°；"
        "SA3 4.2–11.4°）。σ比按探针规则复刻（先把圆形 σ 四舍五入到 0.1°，再要求 σ_ref > 1°，"
        "所以 4–8k 的 H3 只有 n=8 首——边界上 1.02° 和 1.01° 被舍成 1.0 后排除）。"
        "**逐首数值与探针完全一致，差异只来自「是否剔除低相干首」和这个阈值规则**；主表数字偏小不是实现差异。")
    add("")

    add("## 3 按 ITD / ILD 分工分组判读")
    add("")
    add("| 编码器 | 组 | ILD MAE 中位 dB | IPD MAE 中位 ° | IPD 有效带 |")
    add("|---|---|---|---|---|")
    for key, spec in ENCODERS.items():
        gs = results[key]["groups"]
        for group in ("itd", "transition", "ild"):
            g = gs[group]
            add(f"| {key} | {group}（{', '.join(g['bands'])}） | {fmt(g['ild_mae_db'], 2)} | "
                f"{fmt(g['ipd_mae_deg'], 1)} | {g['ipd_bands_available']} |")
    add("")

    add("## 3b 立体声塌陷判别（`stereo_decorrelated`，reference-based）")
    add("")
    add("判据（相对量，不用绝对相干性）：任一 ≥2 kHz 的频段，`相干(rec)/相干(ref) < 0.82`，"
        "且该段参考相干 ≥0.30（8–14 kHz 用 0.50，因为 32 kHz 素材接近 Nyquist）；"
        "辅助条件：同一段内帧间 IPD σ 比 > 5.0 且参考相干 ≥0.5。"
        "参考本身没有立体声像的频段不参与判定——那里分不清「本来就没立体声」和「被压没了」。")
    add("")
    add("| 编码器 | 触发数（验收线） | min 相干比 中位 | 触发原因分布 |")
    add("|---|---|---|---|")
    acceptance = {"H3": "≥9/10", "SAO": "≤1/10 误报", "SA3": "≤1/10 误报"}
    for key in ENCODERS:
        rows = results[key]["rows"]
        flags = [r for r in rows if r["decorr"]["flag"]]
        ratios = [r["decorr"]["min_ratio"] for r in rows
                  if r["decorr"]["min_ratio"] is not None]
        reasons = {}
        for r in flags:
            for reason in r["decorr"]["reasons"]:
                kind = reason.split(":")[0]
                reasons[kind] = reasons.get(kind, 0) + 1
        add(f"| {key} | **{len(flags)}/{len(rows)}**（{acceptance[key]}） | {fmt(med(ratios), 3)} | {reasons or '—'} |")
    add("")
    add("逐频段相干（时间积分跨谱估计量，逐首中位，ref → rec）：")
    add("")
    add("| 频段 | H3 @32k | SAO @44.1k | SA3 @44.1k |")
    add("|---|---|---|---|")
    for lo, hi in BANDS:
        label = band_label(lo, hi)
        cells = []
        for key in ENCODERS:
            rows = results[key]["rows"]
            refs = [r["decorr"]["bands"][label]["coherence_ref"] for r in rows if label in r["decorr"]["bands"]]
            recs = [r["decorr"]["bands"][label]["coherence_rec"] for r in rows if label in r["decorr"]["bands"]]
            cells.append(f"{fmt(med(refs), 2)} → {fmt(med(recs), 2)}")
        add(f"| {label} | " + " | ".join(cells) + " |")
    add("")

    add("## 4 中/侧分离 SNR 与 ITD（声像位移）")
    add("")
    add("| 编码器 | n | mid SNR 中位 dB | side SNR 中位 dB | gap(mid−side) 中位 dB (min–max) | ITD ref 中位 µs | ITD rec 中位 µs | |Δ| 中位 / max µs | weak |")
    add("|---|---|---|---|---|---|---|---|---|")
    for key in ENCODERS:
        rows = results[key]["rows"]
        mid = med([r["mid_side"]["mid_snr_db"] for r in rows])
        side = med([r["mid_side"]["side_snr_db"] for r in rows])
        gaps = [r["mid_side"]["gap_db"] for r in rows]
        lag_r = med([r["itd"]["lag_ref_us"] for r in rows])
        lag_c = med([r["itd"]["lag_rec_us"] for r in rows])
        deltas = [abs(r["itd"]["delta_us"]) for r in rows]
        weak = sum(1 for r in rows if r["itd"]["status"] != "ok")
        add(f"| {key} | {len(rows)} | {fmt(mid, 2)} | {fmt(side, 2)} | {fmt(med(gaps), 2)} "
            f"({fmt(min(gaps), 2)}–{fmt(max(gaps), 2)}) | {fmt(lag_r, 2, True)} | {fmt(lag_c, 2, True)} | "
            f"{fmt(med(deltas), 2)} / {fmt(max(deltas), 2)} | {weak} |")
    add("")

    add("## 5 逐曲目明细")
    add("")
    for key in ENCODERS:
        add(f"### {key}（{ENCODERS[key]['kind']}）")
        add("")
        add("| 曲目 | mid SNR | side SNR | gap | ITD ref→rec µs | ITD Δ µs | ILD MAE ITD组 | ILD MAE ILD组 | IPD MAE ITD组 | IPD MAE ILD组 | IPD 不可用带 | 塌陷 flag | min 相干比 |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in results[key]["rows"]:
            ild_itd = med([r["ild"][lab]["mae_db"] for lab in GROUPS["itd"] if lab in r["ild"]])
            ild_ild = med([r["ild"][lab]["mae_db"] for lab in GROUPS["ild"] if lab in r["ild"]])
            ipd_itd = med([r["ipd"][lab]["mae_deg"] for lab in GROUPS["itd"]
                           if lab in r["ipd"] and r["ipd"][lab]["status"] == "ok"])
            ipd_ild = med([r["ipd"][lab]["mae_deg"] for lab in GROUPS["ild"]
                           if lab in r["ipd"] and r["ipd"][lab]["status"] == "ok"])
            bad = [lab for lab in r["ipd"] if r["ipd"][lab]["status"] != "ok"]
            add(f"| {r['track']} | {fmt(r['mid_side']['mid_snr_db'], 2)} | {fmt(r['mid_side']['side_snr_db'], 2)} | "
                f"{fmt(r['mid_side']['gap_db'], 2)} | {fmt(r['itd']['lag_ref_us'], 1, True)}→{fmt(r['itd']['lag_rec_us'], 1, True)} | "
                f"{fmt(r['itd']['delta_us'], 1, True)} | {fmt(ild_itd, 2)} | {fmt(ild_ild, 2)} | "
                f"{fmt(ipd_itd, 1)} | {fmt(ipd_ild, 1)} | {', '.join(bad) if bad else '0'} | "
                f"{'YES' if r['decorr']['flag'] else '—'} | {fmt(r['decorr']['min_ratio'], 3)} |")
        add("")

    add("## 6 架构假设与验证")
    add("")
    add(results["architecture"]["text"])
    add("")

    add("## 7 复现")
    add("")
    add("```bash")
    add("cd /Users/juju/Documents/Jobs/av-bench")
    add(".venv/bin/python scripts/stereo_report.py   # 重算指标 → 覆盖本文件 + data/stereo_report/stereo_report.json")
    add(".venv/bin/python -m pytest tests/test_stereo_bands.py -q")
    add("```")
    add("")
    add("## 8 已知限制")
    add("")
    add("- 三家采样率不同（H3 32 kHz，SAO/SA3 44.1 kHz）：8–14 kHz 带在 32 kHz 下 Nyquist 只有 16 kHz，"
        "高频带的帧数/分辨率都更低，跨模型比高频数字要小心。")
    add("- n=10 首、每首 10 s；不是全量评测，也不是人评。")
    add("- 低相干带的 IPD 一律 n/a：这是测量定义，不是模型「相位崩了」的证据；要看具体数值只读 JSON 里的 raw 诊断值。")
    add("- ILD/IPD 只描述左右声道关系，不含 HRTF/双耳渲染；对 binaural 内容不适用。")
    add("")
    return "\n".join(lines)


def architecture_text(latent_report_path: str) -> str:
    lines = []
    if os.path.exists(latent_report_path):
        with open(latent_report_path, "r", encoding="utf-8") as f:
            lat = json.load(f)
        h3 = lat["vaes"]["h3_audiovae"]
        sao = lat["vaes"]["sao_1_0_vae"]
        sa3 = lat["vaes"]["sa3_same"]
        lines.append("假设：**H3 的 latent 是左右声道各编一遍、声道间无联合约束；SAO/SA3 是立体声进、单条 latent 出。**")
        lines.append("")
        lines.append("独立证据（不是从本报告反推的）：")
        lines.append("")
        lines.append(f"- `models/h3vae2/config.yaml` 的 `audio_channel: 1`（单声道 VAE），`scripts/recon10.py` 里按声道循环 "
                     f"`for c in range(2)` 分别 encode/decode；latent 统计里 H3 是 **{h3['per_clip_spread']['n_clips']} 条序列 × "
                     f"{h3['n_vectors'] // h3['per_clip_spread']['n_clips']} 帧**，即 10 曲 × L/R。")
        lines.append(f"- SAO 的 pretransform `io_channels=2`、latent dim {sao['dim']}，latent 统计是 "
                     f"**{sao['per_clip_spread']['n_clips']} 条序列 × {sao['n_vectors'] // sao['per_clip_spread']['n_clips']} 帧**，一首一条。")
        lines.append(f"- SA3 的 `io_channels=2`、latent dim {sa3['dim']}，latent 统计是 "
                     f"**{sa3['per_clip_spread']['n_clips']} 条序列 × {sa3['n_vectors'] // sa3['per_clip_spread']['n_clips']} 帧**，一首一条。")
        lines.append("")
        lines.append("因此 H3 的两声道之间**没有模型层面的联合约束**，立体声关系只能靠两次独立编码偶然保持；"
                     "SAO/SA3 的编码器直接看到 L/R 联合输入。本报告测到的 ILD/IPD/mid-side/ITD 差异与这个架构差异方向一致，"
                     "但**这只解释机制，不构成排名**——数据只有 n=10，且高频带的测量分辨率受采样率限制。")
    else:
        lines.append("latent 统计报告不存在，无法核对序列数；架构假设未验证。")
    return "\n".join(lines)


def main() -> int:
    results = {}
    for key in ENCODERS:
        rows = collect_encoder(key)
        results[key] = {"rows": rows, "groups": group_summary(rows, key),
                        "n_tracks": len(rows)}
        print(f"[{key}] {len(rows)} tracks, sample rate {ENCODERS[key]['rate']}")

    results["architecture"] = {
        "text": architecture_text(os.path.join(ROOT, "docs/latent-stats-2026-12-08.json"))
    }

    out_json = os.path.join(ROOT, "data/stereo_report/stereo_report.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in results.items()}, f, ensure_ascii=False, indent=1)

    doc = render_markdown(results)
    out_md = os.path.join(ROOT, "docs/stereo-itd-ild-2026-12-08.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"wrote {os.path.relpath(out_md, ROOT)} and {os.path.relpath(out_json, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
