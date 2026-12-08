# 重建音频的完整 AVQC 指标（H3 AudioVAE vs SAO 1.0 VAE）

> 2026-12-08 · 评测工 · 对应 `docs/roundtrip-h3-vs-sao-2026-12-08.md`（重建指标）
> 目的：重建指标只看波形/频谱保真，**完整指标看响度、带宽、立体声、相位、伪影**。这里只报数字和哪条没过，不下「谁更好」的结论。
> 数据：MUSDB18-HQ 10 首子集，10 s 立体声；**统一 10–20 s 固定窗**。

---

## 0 先说一个口径修正（重要）

原 `docs/roundtrip-h3-vs-sao-2026-12-08.md` 的主表里，H3 用的是**每首 20% 起点**的 10 s（`scripts/recon10.py`），SAO 用的是**绝对 10–20 s** 的 10 s（`scripts/recon_sao10.py`）——两家的「同一首」根本不是同一段音频，跨编码器比较不成立。

本次把 H3 在 10–20 s 窗口重跑（`scripts/recon_h3_window.py`，本地有 checkpoint，无需下载），两家刺激对齐后再出指标。对齐后的重建指标见 §3，与旧表的数字有差异（H3 SNR 中位 7.09 → 8.74），旧表按历史数据保留，不再用于跨模型比较。

## 1 主表（产品级一行；两套采样率分开，不混）

| 编码器 | 口径 | n | score_audio 中位 (min–max) | 参考 score 中位 | Δscore 中位 (min–max) | ΔLUFS 中位 dB | 有效带宽 中位 Hz (ref→rec) | ICC 中位 (ref→rec) |
|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | **32 kHz**（原生） | 10 | **86.5**（79.0–90.0） | 89.0 | 0.0（−5.0–0.0） | +0.06 | 8605 → **8105** | 0.757 → 0.755 |
| SAO 1.0 VAE | **44.1 kHz**（原生） | 10 | **85.0**（79.0–90.0） | 89.0 | 0.0（−5.0–0.0） | +0.14 | 8759 → **7865** | 0.757 → 0.750 |

**口径纪律**：H3 是 32 kHz 模型，参考音频也降到 32 kHz 后比较；SAO 是 44.1 kHz，参考也用 44.1 kHz。两行**不可直接横比**（见 §4）。SAO 额外再降到 32 kHz 的同口径结果放附录 A。

## 2 各指标关键值（n / 中位 / min–max）

| 指标 | H3 @32k | SAO @44.1k |
|---|---|---|
| score_audio（rec） | 10 / 86.5 / 79–90 | 10 / 85.0 / 79–90 |
| score_audio（ref） | 10 / 89.0 / 80–90 | 10 / 89.0 / 80–90 |
| ΔLUFS | 10 / +0.06 / −0.26–+0.35 dB | 10 / +0.14 / −0.23–+0.37 dB |
| Δ真峰值 | 10 / +0.21 / −1.10–+1.27 dB | 10 / +0.33 / −1.24–+0.92 dB |
| 有效带宽（rec） | 10 / 8105 / 2070–11414 Hz | 10 / 7865 / 2186–12263 Hz |
| ΔICC | 10 / −0.012 / −0.030–+0.003 | 10 / −0.010 / −0.044–+0.001 |
| mono sum loss（rec） | 10 / −0.59 / −1.15–−0.01 dB | 10 / −0.59 / −1.21–−0.01 dB |
| 削波事件（rec） | 0 | 0 |
| 断音/静音缺口（rec） | 0 | 0 |
| 工频哼声（rec） | 0 | 0 |

**rec 相对 ref 新增的 flags**（flag 集合逐条对比）：

- H3 @32k：`telephone_band` ×2（Velvet Curtain、Invisible Familiars）——带宽掉到 8 kHz 以下被判成电话带。
- SAO @44.1k：`telephone_band` ×3（Velvet Curtain、Atlantis Bound、Invisible Familiars）。
- 两边都没有新增 `clipping` / `internal_dropout` / `mains_hum` / `true_peak_over`。

## 3 重建指标（刺激对齐后重算，供对照）

| 编码器 / 口径 | n | 结构错 | SNR 中位 (min–max) dB | r 中位 | mel-L1 中位 dB |
|---|---|---|---|---|---|
| H3 @32 kHz（10–20 s 窗） | 10 | 0 | **8.74**（6.48–13.63） | **0.935**（0.886–0.979） | **2.24**（0.77–2.43） |
| SAO @32 kHz（同口径重采样） | 10 | 0 | 5.00（4.26–11.41） | 0.843（0.819–0.965） | 2.76（1.44–3.30） |
| SAO @44.1 kHz（原生，附录） | 10 | 0 | 5.00（4.27–11.41） | 0.842（0.818–0.965） | 2.87（1.39–3.62） |

## 4 读表要小心的地方

1. **score_audio 是分诊分，不是 MOS**。它按 flags 扣分；本批 10 首里有 7 首参考音频本身就带 `bandwidth_limited`（音乐内容在 8–16 kHz 的自然滚降），所以两行的绝对分都被压低到 85–90 区间，**绝对分差异不代表模型差异**。
2. **两套采样率不可横比**：32 kHz 的 Nyquist 只有 16 kHz，带宽天然吃亏；44.1 kHz 有 22.05 kHz。主表的两行各自内部可比（ref→rec），跨行只能看方向。
3. **Δscore 分辨率很低**：只有 0 和 −5 两档（flag 是二值的），中位数 0 不代表「无损」。
4. **真峰值系统性抬高**（+0.2 / +0.3 dB 中位，最大 +1.27 dB）：两个 VAE 解码都在瞬态上过冲；本窗口未触发 `true_peak_over`，但换窗口/更响的素材可能触发（旧 20% 窗口的 H3 就出现过 2 例）。
5. **n=10，小样本**；这是 10 首 MUSDB 片段，不是全量评测，也没有人评。
6. 执行中修了一个包内 bug：`loudness` 的绝对门限掩码索引错位，素材带极静段时抛 IndexError（Atlantis Bound 一条 ref/rec 全挂，LUFS/真峰值缺测）。已修 `avqc/metrics/loudness.py` 并加回归测试，本表是修复后重扫的结果（n=10 齐全）。

## 5 复现

```bash
cd /Users/juju/Documents/Jobs/av-bench
# 1) H3 在 10-20 s 窗口重建（SAO 那一侧已有 data/recon_sao）
.venv/bin/python scripts/recon_h3_window.py
# 2) 三套扫描 + 产品级汇总
.venv/bin/avqc scan -i data/recon10_1020     -o data/fullmetrics/h3_1020_32k
.venv/bin/avqc scan -i data/recon_sao        -o data/fullmetrics/sao_44k
.venv/bin/avqc scan -i data/recon_sao_32k    -o data/fullmetrics/sao_32k
.venv/bin/python scripts/full_metric_report.py
# 3) 重建指标（对齐口径）
.venv/bin/avqc compare --ref data/recon10_1020/*/ref.wav --rec data/recon10_1020/*/rec.wav \
  --out data/recon10_1020/compare_h3.json
.venv/bin/python scripts/recon_table.py
```

结果文件：`data/fullmetrics/full_metric_report.json`、`data/recon_aligned/recon_table.json`；
扫描明细：`data/fullmetrics/{h3_1020_32k,sao_44k,sao_32k}/`。

---

## 附录 A：SAO 再降到 32 kHz（同口径附录，不进主表）

| 编码器 | 口径 | n | score_audio 中位 (min–max) | 参考 score 中位 | Δscore 中位 | ΔLUFS 中位 | 带宽中位 (ref→rec) | ICC 中位 |
|---|---|---|---|---|---|---|---|---|
| SAO 1.0 VAE | 32 kHz | 10 | 85.0（79–90） | 89.0 | 0.0 | +0.13 | 8605 → 7824 | 0.757 → 0.750 |

## 附录 B：逐曲目明细（H3 @32k / SAO @44.1k）

| 曲目 | H3 score ref→rec | SAO score ref→rec | H3 ΔICC | SAO ΔICC | 新增 flag（H3 / SAO） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | 90→90 | 90→90 | −0.030 | −0.005 | — / — |
| Alexander Ross - Goodbye Bolero | 90→90 | 90→90 | −0.008 | +0.001 | — / — |
| Alexander Ross - Velvet Curtain | 90→85 | 90→85 | +0.003 | −0.016 | telephone_band / telephone_band |
| Atlantis Bound - It Was My Fault | 88→88 | 88→83 | −0.020 | −0.021 | — / telephone_band |
| Auctioneer - Our Future Faces | 90→90 | 90→90 | −0.016 | −0.001 | — / — |
| Celestial Shore - Die For Us | 90→90 | 90→90 | −0.014 | −0.021 | — / — |
| Faces On Film - Waiting For Ga | 80→80 | 80→80 | −0.009 | −0.001 | — / — |
| Helado Negro - Mitad Del Mundo | 80→80 | 80→80 | −0.020 | −0.044 | — / — |
| Hop Along - Sister Cities | 85→85 | 85→85 | +0.003 | −0.017 | — / — |
| Invisible Familiars - Disturbing Wildlife | 84→79 | 84→79 | −0.002 | +0.000 | telephone_band / telephone_band |
