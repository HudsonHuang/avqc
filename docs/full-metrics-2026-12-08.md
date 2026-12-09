# 重建音频的完整 AVQC 指标（H3 AudioVAE / SAO 1.0 VAE / SA3 SAME codec）

 > 本文只覆盖 32k/44.1k 的三家 VAE。**注意：本文主表的 `score_audio` / `score_audio_pair` 已弃用于跨产品比较**，v2 改为逐产品体检卡（见下）。**跨产品总表（含 Encodec 48k、Hunyuan、DAC 44.1k 基线）见
> [`docs/summary-table-2026-12-09.md`](summary-table-2026-12-09.md)**，由 `scripts/summary_table.py` 一键重算。

> 2026-12-08 · 评测工 · 对应 `docs/roundtrip-h3-vs-sao-2026-12-08.md`（重建指标）
> 目的：重建指标只看波形/频谱保真，**完整指标看响度、带宽、立体声、相位、伪影**。这里只报数字和哪条没过，不下「谁更好」的结论。
> 数据：MUSDB18-HQ 10 首子集，10 s 立体声，**统一 10–20 s 固定窗**；每家模型按自己的原生采样率测，口径不混。

---

## 0 先说两个口径修正（重要）

1. **刺激不一致**：原 `docs/roundtrip-h3-vs-sao-2026-12-08.md` 主表里，H3 用**每首 20% 起点**的 10 s（`scripts/recon10.py`），SAO 用**绝对 10–20 s** 的 10 s（`scripts/recon_sao10.py`）——两家的「同一首」根本不是同一段音频。本次把 H3 在 10–20 s 重跑（`scripts/recon_h3_window.py`），三家刺激对齐。
2. **mel 距离的静音缺陷**：`mel_distance` 在参考音频含数字静音时会爆掉（ref 被地板到 −120 dB，重建的噪声地板 −100 dB，差值被放大到几十 dB）。本次给指标加了**静音帧门限**（−60 dB 相对峰值，`silent_frames_fraction` 会记录被剔除比例），并加了回归测试。Atlantis Bound 那条参考前 6 s 是数字静音，修复前 SA3 的 mel 是 **38.25 dB**，修复后 2.46 dB。**旧表的 mel 数字（尤其 SAO 1.44 的最小值）已被此修复替代。**

## 1 主表（判别用的量；每行按各自原生采样率，不混口径）

`score_audio` 已**降级为「有没有弄坏」的门槛**；主表用 **`score_audio_pair`**（pair 路径，含参考 flag），它才是真正反映塌陷 flag 的分数。能区分三家的是中间几列。

| 编码器 | 口径 | n | mel-L1 中位 dB | side SNR 中位 dB | 相干比 4–8k（逐首中位） | IPD MAE 4–8k（有效首） | `stereo_decorrelated` | **score_audio_pair** 中位 (min–max) |
|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | **32 kHz** | 10 | 2.24 | 4.91 | **0.64** | **26.4°**（6/10） | **9/10** | **74.0**（64.0–85.0） |
| SAO 1.0 VAE | **44.1 kHz** | 10 | 2.98 | 4.10 | 0.997 | 8.3°（7/10） | 0/10 | 85.0（79.0–90.0） |
| SA3 SAME codec | **44.1 kHz** | 10 | 2.69 | 6.79 | 0.982 | 6.4°（7/10） | 1/10 | 85.0（65.0–90.0） |

**重算前后对照**（同一批重建，`scripts/pair_score_report.py`）：

| 编码器 | `score_audio`（单文件、无参考） | `score_audio_pair`（含参考 flag） | Δ 中位 | 计分 flag 首数 |
|---|---|---|---|---|
| H3 AudioVAE | 86.5（79.0–90.0） | **74.0**（64.0–85.0） | −15.0 | 9/10 |
| SAO 1.0 VAE | 85.0（79.0–90.0） | 85.0（79.0–90.0） | 0.0 | 0/10（另有 1 首仅诊断 flag） |
| SA3 SAME codec | 85.0（79.0–90.0） | 85.0（65.0–90.0） | 0.0 | 1/10（另有 1 首仅诊断 flag） |

> ⚠️ **权重未校准，分数只作次要参考。** `stereo_decorrelated` 的 15 分（与 `telephone_band` 同级）是起点值，**没有经过听感人评校准**；按这个权重 H3 中位直接掉 15 分垫底，是权重决定的，不是听感结论。**主信号是触发数（9/10 vs 0/10、1/10）**，分数要等听感数据再定。

说明：

- **相干比 4–8k** 是「参考有立体声像的频段里，重建相干性 / 参考相干性」的逐首中位（时间积分跨谱估计量）；H3 0.64 vs 另外两家 ≈0.98，差距比全带 `icc` 的 −0.012 大一个量级。
- **IPD MAE 4–8k** 只统计相干 ≥0.5 的首数（括号内为有效首数）；低相干帧的相位没有物理意义，按指标定义返回 n/a。
- **两套分数**：`score_audio` 是单文件、无参考的分数（Demo 用）；`score_audio_pair` 由 `analyze_pair(ref, rec)` 生成，把参考 flag 与单文件 flag 合并后**只跑一次** `apply_scores`，重建横评用后者。主表右列是 pair 分数，单文件分数见上面的对照表。
- **带宽判据已相对化（v0.3）**：pair 路径不再用绝对带宽 flag，改用 `bandwidth_pair`（rec/ref rolloff999 比，`<0.90` 记 `bandwidth_loss`、`<0.75` 记 severe），并把参考自己的带宽判定作为严重度下限——「重建不可能凭空增加带宽」。三家 VAE 的 pair 中位不变（H3 74 / SAO 85 / SA3 85）；48k 的 Encodec 反例从 96 修正到 85。详见 methodology §7.8。
- **立体声缺陷有两种模式**：脱钩（`stereo_decorrelated` 抓）vs 收窄（side 能量比候选，暂未加 flag）。评估见 [`docs/stereo-narrowing-analysis-2026-12-08.md`](stereo-narrowing-analysis-2026-12-08.md)。
- **`stereo_decorrelated`** 是新增的分诊 flag：`≥2 kHz` 任一频段的相干比 < 0.82（且参考相干 ≥0.30；8–14 kHz 用 0.50）即报，IPD σ比 >5.0 作辅助条件。判据是**相对量**，不用绝对相干性——绝对量分不清「本来就没立体声」和「立体声被压没了」。判别力：H3 9/10 触发，SAO 0/10、SA3 1/10 误报（验收线：H3 ≥9、另两家 ≤1）。
- **适用范围**：这一列必须对着参考算，**只适用于重建评测**；无参考的 Demo 评测算不出相干比，自然也不会有这个 flag（见 methodology §7.7）。

辅表（原主表里的工程指标，保留作「有没有弄坏」）：

| 编码器 | 参考 score 中位 | Δscore 中位 (min–max) | ΔLUFS 中位 dB | 有效带宽 中位 Hz (ref→rec) | ICC 中位 (ref→rec) |
|---|---|---|---|---|---|
| H3 AudioVAE | 89.0 | 0.0（−5.0–0.0） | +0.06 | 8605 → 8105 | 0.757 → 0.755 |
| SAO 1.0 VAE | 89.0 | 0.0（−5.0–0.0） | +0.13 | 8759 → 7865 | 0.757 → 0.750 |
| SA3 SAME codec | 89.0 | 0.0（−6.0–0.0） | −0.02 | 8759 → 8296 | 0.757 → 0.757 |

**口径纪律**：H3 是 32 kHz 模型（参考降到 32 kHz 比较）；SAO / SA3 是 44.1 kHz（参考同率）。三行里 SAO 与 SA3 同一口径，H3 单独一行；**32 kHz 与 44.1 kHz 的绝对分不可横比**（见 §4）。SAO 再降到 32 kHz 的附录在 §附录 A。

## 2 各指标关键值（n / 中位 / min–max）

| 指标 | H3 @32k | SAO @44.1k | SA3 @44.1k |
|---|---|---|---|
| score_audio（rec） | 10 / 86.5 / 79–90 | 10 / 85.0 / 79–90 | 10 / 85.0 / 79–90 |
| score_audio（ref） | 10 / 89.0 / 80–90 | 10 / 89.0 / 80–90 | 10 / 89.0 / 80–90 |
| ΔLUFS | 10 / +0.06 / −0.26–+0.35 | 10 / +0.13 / −0.23–+0.37 | 10 / −0.02 / −0.09–+0.11 |
| Δ真峰值 dBTP | 10 / +0.21 / −1.10–+1.27 | 10 / +0.33 / −1.24–+0.92 | 10 / −0.09 / −1.34–+0.81 |
| 有效带宽（rec） | 10 / 8105 / 2070–11414 | 10 / 7865 / 2186–12263 | 10 / 8296 / 2304–13060 |
| ΔICC | 10 / −0.012 / −0.030–+0.003 | 10 / −0.010 / −0.044–+0.001 | 10 / **+0.001** / −0.007–+0.002 |
| mono sum loss（rec） | 10 / −0.59 / −1.15–−0.01 | 10 / −0.59 / −1.21–−0.01 | 10 / −0.59 / −1.18–−0.01 |
| 削波 / 断音 / 工频（rec） | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

**rec 相对 ref 新增的 flags**（逐条对比 flag 集合）：

- H3 @32k：`telephone_band` ×2（Velvet Curtain、Invisible Familiars）。
- SAO @44.1k：`telephone_band` ×3（Velvet Curtain、Atlantis Bound、Invisible Familiars）。
- SA3 @44.1k：`telephone_band` ×2（Velvet Curtain、Invisible Familiars）、`near_dual_mono` ×1（Auctioneer，ICC 变高触发，扣 6 分）。
- 三家都没有新增 `clipping` / `internal_dropout` / `mains_hum` / `true_peak_over`。

## 3 重建指标（刺激对齐 + 静音门限修复后重算）

| 编码器 / 口径 | n | 结构错 | SNR 中位 (min–max) dB | r 中位 | mel-L1 中位 dB |
|---|---|---|---|---|---|
| H3 @32 kHz | 10 | 0 | 8.74（6.48–13.63） | 0.935（0.886–0.979） | 2.24（2.07–2.43） |
| SAO @32 kHz（同口径重采样） | 10 | 0 | 5.00（4.26–11.41） | 0.843（0.819–0.965） | 2.86（2.48–3.30） |
| SAO @44.1 kHz（原生） | 10 | 0 | 5.00（4.27–11.41） | 0.842（0.818–0.965） | 2.98（2.49–3.62） |
| SA3 @44.1 kHz（原生） | 10 | 0 | **11.15**（7.39–18.38） | **0.961**（0.909–0.993） | 2.69（2.46–3.07） |

## 4 读表要小心的地方

1. **score_audio 是分诊分，不是 MOS**。它按 flags 扣分；本批 10 首里有 7 首参考本身就带 `bandwidth_limited`（音乐内容 8–16 kHz 的自然滚降），三行的绝对分都被压到 85–90 区间，**绝对分差异不代表模型差异**。
2. **32 kHz 与 44.1 kHz 不可横比**：32 kHz 的 Nyquist 只有 16 kHz，带宽天然吃亏；44.1 kHz 有 22.05 kHz。主表 H3 一行只能自己内部看 ref→rec。
3. **Δscore 分辨率很低**：只有 0 和 −5/−6 两档（flag 是二值的），中位 0 不代表「无损」。
4. **真峰值**：H3 +0.21、SAO +0.33 dB 中位（最大 +1.27），SA3 −0.09（没有系统性过冲）。本窗口三家都没触发 `true_peak_over`，但换窗口/更响素材可能触发。
5. **n=10，小样本**，10 首 MUSDB 片段，不是全量评测，也没有人评。
6. **mel 距离已改口径**（静音帧掩码），旧报告里的 mel 数字不能和新数字直接比。
7. **`stereo_decorrelated` 只对参考算**：重建评测可用，无参考的 Demo 评测不可用（不是漏报）。阈值是 3 个编码器 × 10 条的初步标定，不是普适常数。
7. 执行中修了两个包内 bug：`loudness` 门限掩码索引错位（带极静段素材抛 IndexError，LUFS 缺测）、`mel_distance` 静音帧污染（见 §0）。两处都加了回归测试，本表是修复后重扫的结果。

## 5 SA3 是怎么来的（可复现）

ModelScope 上只有 `stabilityai/stable-audio-3-medium` 一个 **9.2 GB 合并 checkpoint**（DiT + SAME codec），没有独立 codec。做法：

1. `scripts/sa3_extract_codec.py` 先用 HTTP Range 只取 **133 KB 的 safetensors header**，确认 codec（`pretransform.model.*`）472 个张量在文件里是**连续 3.409 GB**；
2. 用官方代码（jsdelivr 拉到 `vendor/sa3/`，GitHub 直连不通）按 config 构建 codec，与 header 做键/形状比对 → **472/472 全对，852.1 M 参数**；
3. 只下这 3.409 GB 字节段，重打包成 `data/sa3/same_codec.safetensors`，加载后 10 s 编解码验证 `(1,2,440320) → (1,256,108) → (1,2,442368)`，SNR 8.95 dB；
4. 10 首跑完重建与 latent 后**删除**权重（保留 `models/checkpoints.json` 里的 md5 与来源）。

## 6 复现

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/recon_h3_window.py          # H3 在 10-20 s 窗口重建
.venv/bin/python scripts/sa3_extract_codec.py extract # SA3: 3.4 GB codec 段（需 ModelScope 可达）
.venv/bin/python scripts/sa3_run.py                   # SA3 重建 + latent
.venv/bin/avqc scan -i data/recon10_1020  -o data/fullmetrics/h3_1020_32k
.venv/bin/avqc scan -i data/recon_sao     -o data/fullmetrics/sao_44k
.venv/bin/avqc scan -i data/recon_sa3     -o data/fullmetrics/sa3_44k
.venv/bin/python scripts/full_metric_report.py        # 产品级全指标表
.venv/bin/python scripts/recon_table.py               # 重建指标表
.venv/bin/python scripts/stereo_report.py             # 立体声/相位 + 塌陷判别（写 docs/stereo-itd-ild-2026-12-08.md）
```

结果：`data/fullmetrics/full_metric_report.json`、`data/recon_aligned/recon_table.json`，
扫描明细 `data/fullmetrics/{h3_1020_32k,sao_44k,sa3_44k}/`。

---

## 附录 A：SAO 再降到 32 kHz（同口径附录，不进主表）

| 编码器 | 口径 | n | score_audio 中位 (min–max) | 参考 score 中位 | Δscore 中位 | ΔLUFS 中位 | 带宽中位 (ref→rec) | ICC 中位 |
|---|---|---|---|---|---|---|---|---|
| SAO 1.0 VAE | 32 kHz | 10 | 85.0（79–90） | 89.0 | 0.0 | +0.13 | 8605 → 7824 | 0.757 → 0.750 |

## 附录 B：逐曲目明细（score ref→rec / ΔICC / 新增 flag）

| 曲目 | H3 @32k score | SAO @44.1k score | SA3 @44.1k score | H3 ΔICC | SAO ΔICC | SA3 ΔICC | 新增 flag（H3 / SAO / SA3） |
|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 90→90 | 90→90 | 90→90 | −0.030 | −0.005 | +0.002 | — / — / — |
| Alexander Ross - Goodbye Bolero | 90→90 | 90→90 | 90→90 | −0.008 | +0.001 | −0.002 | — / — / — |
| Alexander Ross - Velvet Curtain | 90→85 | 90→85 | 90→85 | +0.003 | −0.016 | +0.002 | telephone_band / telephone_band / telephone_band |
| Atlantis Bound - It Was My Fault | 88→88 | 88→83 | 88→88 | −0.020 | −0.021 | −0.001 | — / telephone_band / — |
| Auctioneer - Our Future Faces | 90→90 | 90→90 | 90→84 | −0.016 | −0.001 | +0.002 | — / — / near_dual_mono |
| Celestial Shore - Die For Us | 90→90 | 90→90 | 90→90 | −0.014 | −0.021 | −0.003 | — / — / — |
| Faces On Film - Waiting For Ga | 80→80 | 80→80 | 80→80 | −0.009 | −0.001 | +0.001 | — / — / — |
| Helado Negro - Mitad Del Mundo | 80→80 | 80→80 | 80→80 | −0.020 | −0.044 | +0.001 | — / — / — |
| Hop Along - Sister Cities | 85→85 | 85→85 | 85→85 | +0.003 | −0.017 | −0.007 | — / — / — |
| Invisible Familiars - Disturbing Wildlife | 84→79 | 84→79 | 84→79 | −0.002 | +0.000 | +0.000 | telephone_band / telephone_band / telephone_band |
