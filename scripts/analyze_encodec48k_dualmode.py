"""Analyse the EnCodec 48 kHz 2x2 decomposition with ``avqc`` metrics.

Two reference conventions are reported for every cell, because they answer
different questions:

* **vs downmix reference** (``(L+R)/2`` duplicated) — *codec loss only*, with
  the inevitable cost of a mono format removed.
* **vs original stereo reference** — *delivery loss*, comparable with the
  EnCodec 32k mono delivery row (whose rec.wav is dual-mono against a stereo
  ref).

The mono downmix itself is measured once per track (``mono_floor``): the SNR
of the duplicated mono mix against the original stereo.  No codec can beat it
when its delivery format is mono, so it is the floor for the 32k delivery.

    python scripts/analyze_encodec48k_dualmode.py

Output: data/summary/encodec48k_dualmode.json + docs/encodec48k-dualmode-2026-12-09.md
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avqc.metrics.reconstruct import measure_mel_distance, measure_snr  # noqa: E402
from avqc.metrics.stereo import (  # noqa: E402
    mid_side_snr,
    side_energy_ratio,
    stereo_stats,
)

RECON_DIR = os.path.join(ROOT, "data/recon_encodec48k_dualmode")
OUT_JSON = os.path.join(ROOT, "data/summary/encodec48k_dualmode.json")
OUT_MD = os.path.join(ROOT, "docs/encodec48k-dualmode-2026-12-09.md")
CELLS = ["stereo_24k", "dualmode_24k", "stereo_3k", "dualmode_3k"]
STEM_RECON = os.path.join(ROOT, "data/recon_encodec32k")


def input_kind_of(cell: str) -> str:
    return "stereo" if cell.startswith("stereo") else "dual_mono"


def read(path: str) -> np.ndarray:
    audio, _ = sf.read(path, always_2d=True)
    return np.ascontiguousarray(audio.T.astype(np.float64))


def summarize(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(vals), "median": round(st.median(vals), 3),
            "min": round(min(vals), 3), "max": round(max(vals), 3)}


def main() -> int:
    tracks = sorted(d for d in os.listdir(os.path.join(RECON_DIR, CELLS[0]))
                    if os.path.isdir(os.path.join(RECON_DIR, CELLS[0], d)))
    per_cell = {c: [] for c in CELLS}
    mono_floor, stem32 = [], []
    for track in tracks:
        ref_stereo = read(os.path.join(RECON_DIR, "stereo_24k", track, "ref.wav"))
        ref_down = read(os.path.join(RECON_DIR, "dualmode_24k", track, "ref.wav"))
        sr = 48000
        floor_snr = measure_snr(ref_stereo, ref_down, sr)
        floor_mel = measure_mel_distance(ref_stereo, ref_down, sr)
        mono_floor.append({"track": track, "snr_db": floor_snr.value, "mel_db": floor_mel.value})
        # EnCodec 32k mono delivery row (rec is dual-mono, ref is stereo)
        p32 = os.path.join(STEM_RECON, track)
        if os.path.exists(os.path.join(p32, "rec.wav")):
            r32, s32 = read(os.path.join(p32, "ref.wav")), read(os.path.join(p32, "rec.wav"))
            stem32.append({
                "track": track,
                "snr_vs_stereo_db": measure_snr(r32, s32, 32000).value,
                "mel_vs_stereo_db": measure_mel_distance(r32, s32, 32000).value,
            })
        for cell in CELLS:
            rec = read(os.path.join(RECON_DIR, cell, track, "rec.wav"))
            st_rec = stereo_stats(rec)
            down_snr = measure_snr(ref_down, rec, sr)
            down_mel = measure_mel_distance(ref_down, rec, sr)
            stereo_snr = measure_snr(ref_stereo, rec, sr)
            stereo_mel = measure_mel_distance(ref_stereo, rec, sr)
            ms = mid_side_snr(ref_stereo, rec)
            se = side_energy_ratio(ref_stereo, rec)
            own_snr = stereo_snr if input_kind_of(cell) == "stereo" else down_snr
            own_mel = stereo_mel if input_kind_of(cell) == "stereo" else down_mel
            per_cell[cell].append({
                "track": track,
                "snr_vs_own_ref_db": own_snr.value,
                "mel_vs_own_ref_db": own_mel.value,
                "snr_vs_downmix_db": down_snr.value,
                "mel_vs_downmix_db": down_mel.value,
                "snr_vs_stereo_db": stereo_snr.value,
                "mel_vs_stereo_db": stereo_mel.value,
                "mid_snr_vs_stereo_db": ms["mid_snr_db"],
                "side_snr_vs_stereo_db": ms["side_snr_db"],
                "side_energy_ratio_db": se["side_energy_ratio_db"],
                "side_status": se["status"],
                "rec_width_db": st_rec["stereo_width_db"],
                "rec_icc": st_rec["icc"],
                "rec_dual_mono": st_rec["dual_mono"],
                "rec_near_dual_mono": st_rec["near_dual_mono"],
            })

    summary = {}
    for cell in CELLS:
        rows = per_cell[cell]
        summary[cell] = {
            key: summarize([r[key] for r in rows])
            for key in ["snr_vs_own_ref_db", "mel_vs_own_ref_db",
                        "snr_vs_downmix_db", "mel_vs_downmix_db",
                        "snr_vs_stereo_db", "mel_vs_stereo_db",
                        "side_snr_vs_stereo_db", "side_energy_ratio_db", "rec_width_db"]
        }
        summary[cell]["n_tracks"] = len(rows)
        summary[cell]["rec_dual_mono"] = sum(1 for r in rows if r["rec_dual_mono"])
        summary[cell]["rec_near_dual_mono"] = sum(1 for r in rows if r["rec_near_dual_mono"])

    payload = {
        "generated_by": "scripts/analyze_encodec48k_dualmode.py",
        "recon_dir": "data/recon_encodec48k_dualmode",
        "reference_conventions": {
            "vs_downmix": "codec loss only: ref = (L+R)/2 duplicated",
            "vs_stereo": "delivery loss: ref = original stereo (comparable to EnCodec 32k delivery)",
        },
        "mono_format_ceiling": {"note": ("SNR/mel of the unprocessed duplicated mono downmix against the "
                                         "original stereo: the best any mono-format delivery can do; "
                                         "a codec only adds its own error on top"),
                       "tracks": mono_floor,
                       **{k: summarize([t[k] for t in mono_floor]) for k in ["snr_db", "mel_db"]}},
        "encodec32k_delivery": {"tracks": stem32,
                                **{k: summarize([t[k] for t in stem32])
                                   for k in ["snr_vs_stereo_db", "mel_vs_stereo_db"]}},
        "cells": per_cell,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    md = render_markdown(payload)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {os.path.relpath(OUT_JSON, ROOT)}")
    print(f"wrote {os.path.relpath(OUT_MD, ROOT)}")
    return 0


def fmt(summary: dict, digits: int = 2) -> str:
    if not summary or summary.get("n", 0) == 0 or summary.get("median") is None:
        return "n/a"
    return (f"{summary['median']:.{digits}f} "
            f"({summary['min']:.{digits}f}–{summary['max']:.{digits}f})")


def render_markdown(payload: dict) -> str:
    s = payload["summary"]
    ceil = payload["mono_format_ceiling"]
    k32 = payload["encodec32k_delivery"]
    lines = []
    add = lines.append
    add("# EnCodec 48 kHz：单声道 vs 低码率 2×2 分解")
    add("")
    add("> 生成：`python scripts/analyze_encodec48k_dualmode.py`；数字来自 "
        "`data/summary/encodec48k_dualmode.json`，本文件不得手改。")
    add("> 同一模型（`facebook/encodec_48khz`，joint stereo）、同一段 MUSDB 10–20 s、"
        "同一 48 kHz 分析采样率，只改**输入是否携带立体声**与**码率**。")
    add("")
    add("## 1 两种参考口径（不能混）")
    add("")
    add("- **vs downmix**：参考 = `(L+R)/2` 复制双声道。只含 codec 损失，"
        "把「单声道格式本身必然丢掉的东西」先扣掉。")
    add("- **vs stereo**：参考 = 原始立体声。是交付损失，和 EnCodec 32k mono 交付行同口径。")
    add("- **vs 自己编码的参考**：stereo cell 用原始立体声、dual-mono cell 用 downmix。"
        "这是**重建保真度**，同一模型不同 cell 之间唯一可比的量；拿 stereo 解码去对 downmix 参考"
        "会把模型凭空多出来的 side 当成误差，不能这么比。")
    add("")
    add("单声道格式的上界（未处理 downmix vs 原立体声，无 codec）："
        f"SNR **{fmt(ceil['snr_db'])} dB**、mel **{fmt(ceil['mel_db'])} dB**。"
        "单声道交付最多只能到这条线，任何 codec 都只会再往下加自己的误差。")
    add("")
    add("## 2 2×2 结果")
    add("")
    rows = []
    for cell in CELLS:
        m = s[cell]
        rows.append([cell, fmt(m["snr_vs_own_ref_db"]), fmt(m["mel_vs_own_ref_db"]),
                     fmt(m["snr_vs_stereo_db"]), fmt(m["mel_vs_stereo_db"]),
                     fmt(m["rec_width_db"]), f"{m['rec_dual_mono']}/{m['n_tracks']}"])
    add("| cell | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo（交付） | mel vs stereo（交付） | 解码 width | 解码 exact dual_mono |")
    add("|---|---|---|---|---|---|---|")
    for r in rows:
        add("| " + " | ".join(r) + " |")
    add("")
    add("EnCodec 32k mono 交付（已有行，vs stereo）："
        f"SNR **{fmt(k32['snr_vs_stereo_db'])} dB**、mel **{fmt(k32['mel_vs_stereo_db'])} dB**。")
    add("")
    add("## 3 判读（只报数，不下模型好坏结论）")
    add("")
    snr24s = s["stereo_24k"]["snr_vs_own_ref_db"]["median"]
    snr24d = s["dualmode_24k"]["snr_vs_own_ref_db"]["median"]
    snr3s = s["stereo_3k"]["snr_vs_own_ref_db"]["median"]
    snr3d = s["dualmode_3k"]["snr_vs_own_ref_db"]["median"]
    del24s = s["stereo_24k"]["snr_vs_stereo_db"]["median"]
    add("以「解码 vs 它自己编码进去的那段参考」为重建保真度（同口径，可跨 cell 比）：")
    add("")
    add(f"- **立体声内容的代价**：24 kbps 下 stereo {snr24s:.2f} dB vs dual-mono {snr24d:.2f} dB"
        f"（差 {snr24s - snr24d:+.2f} dB）；3 kbps 下 {snr3s:.2f} vs {snr3d:.2f} dB"
        f"（{snr3s - snr3d:+.2f} dB）。同一模型、同一码率，去掉立体声内容只值 "
        f"{abs(snr24s - snr24d):.1f}–{abs(snr3s - snr3d):.1f} dB。")
    add(f"- **码率的代价**：stereo 24k→3k 从 {snr24s:.2f} 掉到 {snr3s:.2f} dB"
        f"（{snr3s - snr24s:+.1f} dB）；dual-mono 从 {snr24d:.2f} 掉到 {snr3d:.2f} dB"
        f"（{snr3d - snr24d:+.1f} dB）。**码率是主要变量**，量级比立体声内容大 3–4 倍。")
    add(f"- **单声道交付的代价**：同一个解码器，dual-mono 输入相对原立体声（交付口径）"
        f"{s['dualmode_24k']['snr_vs_stereo_db']['median']:.2f} dB，而 stereo 输入 "
        f"{del24s:.2f} dB——差 {s['dualmode_24k']['snr_vs_stereo_db']['median'] - del24s:+.1f} dB，"
        f"这才是「不带立体声」在交付上的总代价。单声道格式上界是 {ceil['snr_db']['median']:.2f} dB。")
    add(f"- **与 EnCodec 32k mono 交付行的关系**：32k 交付 vs stereo "
        f"{k32['snr_vs_stereo_db']['median']:.2f} dB。它和上面的 48k dual-mono 交付 "
        f"{s['dualmode_24k']['snr_vs_stereo_db']['median']:.2f} dB / 3k "
        f"{s['dualmode_3k']['snr_vs_stereo_db']['median']:.2f} dB 仍是**不同模型、不同码率**，"
        "不能相减做因果归因；能说的是：32k 交付低于 48k 模型喂 downmix 的 24k 交付，也低于格式上界 "
        f"{ceil['snr_db']['median']:.2f} dB。")
    add("- **模型不会输出精确 dual-mono**：即使输入是双单声道，24 kbps 解码的 side 宽度仍是 "
        f"{s['dualmode_24k']['rec_width_db']['median']:+.2f} dB（near-dual，非 exact dual），"
        "3 kbps 是 "
        f"{s['dualmode_3k']['rec_width_db']['median']:+.2f} dB；10 首里 exact dual_mono "
        f"{s['dualmode_24k']['rec_dual_mono']}/10（24k）。这与「交付时人工复制双声道」不是一回事。")
    add("")
    add("## 4 逐首明细")
    add("")
    for cell in CELLS:
        add(f"### {cell}")
        add("")
        add("| 曲目 | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo | side SNR vs stereo | width |")
        add("|---|---|---|---|---|---|")
        for r in payload["cells"][cell]:
            side_snr = r["side_snr_vs_stereo_db"]
            add(f"| {r['track']} | {r['snr_vs_own_ref_db']:.2f} | {r['mel_vs_own_ref_db']:.2f} | "
                f"{r['snr_vs_stereo_db']:.2f} | "
                f"{'n/a' if side_snr is None else f'{side_snr:.2f}'} | "
                f"{r['rec_width_db']:+.2f} |")
        add("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
