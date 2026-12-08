# 跨产品往返评测总表（v1）

> 生成：`python scripts/summary_table.py`。**所有数字由该脚本从重建 WAV 重算并写入 `data/summary/summary_table.json`，本文件不得手改。**
> 每格为 **中位 (min–max)**；`n<5` 标小样本、`n≤2` 标中位无意义。禁止为凑中位数补样本。

## 0 刺激自检（同一段 MUSDB 10–20 s 窗口）

共 70 对参考，**70/70 通过**（阈值 0.0001 = 16-bit 1 LSB；最大偏差 3.05e-05）。基准是 `data/recon_sa3` 的 44.1 kHz 参考（与 `data/musdb10/<track>/mixture.wav` 的 10–20 s 段逐位相同）。

| 产品档 | 参考采样率 | 样本数 | 与基准最大偏差 | 结论 |
|---|---|---|---|---|
| H3 AudioVAE | 32000 Hz | 320000 | 3.05e-05 | ✅ |
| SAO 1.0 VAE | 44100 Hz | 440320 | 0.00e+00 | ✅ |
| SA3 SAME codec | 44100 Hz | 441000 | 0.00e+00 | ✅ |
| DAC 44.1 kHz | 44100 Hz | 440832 | 0.00e+00 | ✅ |
| Encodec 48 kHz | 48000 Hz | 480000 | 3.05e-05 | ✅ |
| HunyuanVideo-Foley DAC-VAE（交付口径） | 48000 Hz | 480000 | 3.05e-05 | ✅ |
| Hunyuan DAC-VAE（逐声道，诊断） | 48000 Hz | 480000 | 3.05e-05 | ✅ |

## 1 主表：按产品逐行（分档，不跨档横比）

判据来源：`analyze_pair(ref, rec)`（pair 路径）+ `avqc.metrics.stereo` 分频段量。`score_audio` 只当门槛（有没有弄坏），排序用前面的判别量。

### 32k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | score_audio_pair | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | generative VAE | per-channel (2 encodes/track) | 10 | 2.24 (2.07–2.43) | 4.91 (-3.07–10.91) | 0.67 (0.21–1.07) [n=9] | 26.41 (10.69–40.02) [n=6] | 3.97 (2.57–10.34) | 脱钩（9/10 塌陷 flag） | 74.0 (64.0–85.0) | 9/10（bandwidth_loss×1、stereo_decorrelated×9） |

### 44.1k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | score_audio_pair | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SAO 1.0 VAE | generative VAE | joint stereo (1 encode/track) | 10 | 2.98 (2.49–3.62) | 4.10 (-0.87–10.54) | 1.00 (0.91–1.12) [n=9] | 8.33 (2.82–13.60) [n=7] | 1.68 (-1.67–5.62) | 未见明显缺陷（0/10 塌陷 flag） | 85.0 (79.0–90.0) | 1/10（bandwidth_loss×1） |
| SA3 SAME codec | generative VAE | joint stereo (1 encode/track) | 10 | 2.69 (2.46–3.07) | 6.79 (1.67–15.66) | 0.98 (0.79–1.01) [n=9] | 6.41 (2.64–15.85) [n=7] | 4.89 (0.33–8.38) | 未见明显缺陷（1/10 塌陷 flag） | 85.0 (65.0–90.0) | 1/10（stereo_decorrelated×1） |
| DAC 44.1 kHz | codec baseline | mono codec, per-channel delivery | 10 | 2.14 (1.97–2.33) | 5.89 (-6.96–11.31) | 0.54 (0.23–0.83) [n=9] | 8.66 (7.96–9.85) [n=3，小样本（n<5）] | 5.66 (3.94–18.93) | 脱钩（9/10 塌陷 flag） | 75.0 (65.0–85.0) | 9/10（stereo_decorrelated×9） |

### 48k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | score_audio_pair | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Encodec 48 kHz | codec baseline | joint stereo (1 encode/track) | 10 | 3.04 (2.82–3.58) | 7.00 (1.52–10.34) | 1.17 (1.00–2.77) [n=9] | 4.82 (3.08–25.33) [n=7] | 5.73 (1.29–13.78) | 收窄（0/10 塌陷 flag） | 85.0 (80.0–90.0) | 0/10 |
| HunyuanVideo-Foley DAC-VAE（交付口径） | generative VAE | mono VAE → dual mono delivery | 10 | 3.80 (3.19–5.19) | 0.00 (0.00–0.00) | 1.18 (1.00–2.79) [n=9] | 5.11 (2.19–24.39) [n=7] | 17.13 (12.88–34.88) | 无双声道（0/10 塌陷 flag） | 82.0 (72.0–82.0) | 2/10（bandwidth_loss×2） |
| Hunyuan DAC-VAE（逐声道，诊断） | generative VAE (diagnostic) | per-channel, not a delivery path | 10 | 2.97 (2.24–3.22) | 11.79 (2.45–31.12) | 0.80 (0.47–0.94) [n=9] | 7.35 (5.15–26.08) [n=6] | 4.52 (-0.62–12.83) | 脱钩（8/10 塌陷 flag） | 75.0 (65.0–85.0) | 8/10（stereo_decorrelated×8） |

> **权重未校准**：`stereo_decorrelated` 的 15 分与 `telephone_band` 同级，是起点值、**没有经过听感人评校准**；按这个权重 H3 掉 15 分垫底是权重决定的，不是听感结论。**主信号是触发数（9/10 vs 0/10、1/10）**，分数只作次要参考。

> **48 kHz 档的绝对分不与 32k / 44.1k 横比**；`Hunyuan 交付` 没有立体声（dual_mono 10/10），不参与「谁立体声好」的排名；`Hunyuan 逐声道` 是诊断路径，不是交付路径。codec 基线（DAC / Encodec）只作往返上界参照，不进生成式排名。

`score_audio`（无参考门槛）三档全部落在 H3 AudioVAE 86（79–90）、SAO 1.0 VAE 85（79–90）、SA3 SAME codec 85（79–90）、DAC 44.1 kHz 89（80–90）、Encodec 48 kHz 96（80–97）、HunyuanVideo-Foley DAC-VAE（交付口径） 89（72–89）、Hunyuan DAC-VAE（逐声道，诊断） 97（90–97）；**没有一档被判「弄坏」**，所以它只作门槛，不参与排序。

**新增基线 DAC 44.1 kHz（结构从权重取证，不引 README）**：`encoder.conv1.weight [64, 1, 7]`、`decoder.conv2.weight [1, 96, 7]` → **单声道 codec**，76.62 M 参数，latent 1024d × 86.1 Hz（9×1024 RVQ，7.75 kbps/声道，立体声对 15.5 kbps），重建 SNR 中位 10.55 dB（8.22–14.99），10/10 条刺激自检 maxabs=0。交付按逐声道。

三个要防误读的点：

- `Hunyuan 交付` 的 4–8k 相干比 ≈1.2 是**伪值**：L==R 时重建相干性恒为 1，比值只反映参考自身的相干性。这一行只看 `dual_mono` 与 side SNR=0。
- 「参考相对 flag 首数」是触发数，不等于扣分次数：带宽族会把单文件里的绝对 flag 换成同权重的相对 flag（如 `bandwidth_limited` 10 分 → `bandwidth_loss` 10 分），分数不变。
- 相干比只统计**参考在该频段本身有立体声像**的片段（`evaluated`，n=9）；把参考无像的那 1 首也算进来，H3 是 0.64、Encodec 是 1.23，与旧报告的全量口径一致。主表用 evaluated-only，因为无像片段的比值是噪声。

## 2 三种立体声缺陷模式（本轮最有价值的发现）

三者是**不同**的缺陷，不能用「立体声差」一个词糊过去：

| 模式 | 机制 | 参考相对判据 | 本轮样本 |
|---|---|---|---|
| 脱钩 | 左右声道各走各的，中高频相干性掉、相位失稳 | `stereo_decorrelated`：≥2 kHz 任一频段 `相干(rec)/相干(ref) < 0.82`（参考相干 ≥0.3，8–14 kHz 用 0.5）；IPD σ 比 >5.0 辅助 | H3 AudioVAE 9/10 塌陷、side 中位 +0.52 dB；DAC 44.1 kHz 9/10 塌陷、side 中位 +0.43 dB；Hunyuan DAC-VAE（逐声道，诊断） 8/10 塌陷、side 中位 +0.05 dB |
| 收窄 | 左右还在，但差分量（side）被压小，立体声像变窄 | `side_energy_ratio_db`（side 能量 rec/ref；该量与素材立体声含量的相关 +0.04，gap 的是 -0.74）+ side 相关保持 | Encodec 48 kHz 0/10 塌陷、side 中位 -0.94 dB |
| 无双声道 | 模型单声道进单声道出，交付时复制成双声道 | `dual_mono` 绝对判据 + side SNR = 0 + side 能量比不可算 | HunyuanVideo-Foley DAC-VAE（交付口径） 0/10 塌陷、dual_mono 10/10 |
| 未见明显缺陷 | 重建保住参考的声道间关系 | 上述判据均未触发 | SAO 1.0 VAE 0/10 塌陷、side 中位 +0.34 dB；SA3 SAME codec 1/10 塌陷、side 中位 -0.06 dB |

要点：**脱钩与收窄方向相反**（前者相干比 <1、side 能量不降；后者相干比 ≈1、side 能量下降）。无参考的 Demo 评测算不出前两行的比值，这不是漏报（methodology §7.7）。

**结构 vs 触发（同一批 10 首）**：

| 立体声结构 | 本轮样本 | 脱钩触发 |
|---|---|---|
| 联合立体声（1 encode/track） | SAO 1.0 VAE、SA3 SAME codec、Encodec 48 kHz | 0/10、1/10、0/10 |
| 逐声道（2 encodes/track） | H3 AudioVAE、DAC 44.1 kHz、Hunyuan DAC-VAE（逐声道，诊断） | 9/10、9/10、8/10 |
| 单声道交付 | HunyuanVideo-Foley DAC-VAE（交付口径） | dual_mono 10/10 |

在这 7 个产品口径（6 个模型，Hunyuan 占交付/诊断两行）× 同样 10 条上，**触发数与「是否联合立体声」完全对齐**：联合立体的三家 0–1/10，逐声道的三家 8–9/10。样本小、素材同源，这是机制证据，不是普适定律；但它把「逐声道编码 ⇒ 中高频声道脱钩」从 H3 的单例变成了跨 3 个模型的重现。

两个必须一起读的样本：

- **DAC 44.1 kHz** 是「逐声道」的第三个独立数据点（另两个是 H3、Hunyuan 逐声道），它的 mel-L1 中位 2.14 dB 是所有行里最小的，却仍然 9/10 脱钩——**mel 好不等于立体声保住**。它还同时带 5.66 dB 的 mid-side gap；4–8k IPD 只有 3/10 首算得出（其余相干 <0.5）：独立量化噪声既压低高频相干性、也压低 side SNR，两个症状同源但程度随容量变。
- **Hunyuan 交付（dual mono）** 的 4–8k 相干比 1.18 是伪值（L==R 时相干性恒为 1），不代表立体声好；它的真实判定只有 `dual_mono 10/10`。

## 3 档内分辨区间（哪一档、哪个指标能分开）

| 档 | 比较 | 可比性 | 指标 | n | A 中位（共同有效） | B 中位（共同有效） | Δ | 逐首同向 | 配对符号检验 p | 分布重叠 |
|---|---|---|---|---|---|---|---|---|---|---|
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | mel_db | 10 | 2.98 | 2.69 | +0.29 | 8/10 | 0.109 | 是 |
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | side_snr_db | 10 | 4.10 | 6.79 | -2.68 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | gap_db | 10 | 1.68 | 4.89 | -3.22 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | coh_ratio_4_8k | 9 | 1.00 | 0.98 | +0.01 | 5/9 | 1.000 | 是 |
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | ipd_mae_4_8k | 7 | 8.33 | 6.41 | +1.92 | 5/7 | 0.453 | 是 |
| 44.1k | SAO 1.0 VAE vs SA3 SAME codec | 生成式间（可排序） | side_energy_ratio_db | 10 | 0.34 | -0.06 | +0.40 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | mel_db | 10 | 2.98 | 2.14 | +0.84 | 10/10 | 0.002 | **否** |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | side_snr_db | 10 | 4.10 | 5.89 | -1.79 | 6/10 | 0.754 | 是 |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | gap_db | 10 | 1.68 | 5.66 | -3.98 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | coh_ratio_4_8k | 9 | 1.00 | 0.54 | +0.45 | 9/9 | 0.004 | **否** |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | ipd_mae_4_8k | 3 | 3.41 | 8.66 | -5.25 | 3/3 | 0.250 | **否** |
| 44.1k | SAO 1.0 VAE vs DAC 44.1 kHz | 基线参照 | side_energy_ratio_db | 10 | 0.34 | 0.43 | -0.09 | 5/10 | 1.000 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | mel_db | 10 | 2.69 | 2.14 | +0.55 | 10/10 | 0.002 | **否** |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | side_snr_db | 10 | 6.79 | 5.89 | +0.90 | 8/10 | 0.109 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | gap_db | 10 | 4.89 | 5.66 | -0.76 | 9/10 | 0.021 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | coh_ratio_4_8k | 9 | 0.98 | 0.54 | +0.44 | 9/9 | 0.004 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | ipd_mae_4_8k | 3 | 3.37 | 8.66 | -5.29 | 3/3 | 0.250 | **否** |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | side_energy_ratio_db | 10 | -0.06 | 0.43 | -0.49 | 10/10 | 0.002 | 是 |
| 48k | Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | mel_db | 10 | 3.04 | 3.80 | -0.76 | 10/10 | 0.002 | 是 |
| 48k | Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | side_snr_db | 10 | 7.00 | 0.00 | +7.00 | 10/10 | 0.002 | **否** |
| 48k | Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | gap_db | 10 | 5.73 | 17.13 | -11.40 | 10/10 | 0.002 | 是 |
| 48k | Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | coh_ratio_4_8k | 9 | 1.17 | 1.18 | -0.01 | 9/9 | 0.004 | 是 |
| 48k | Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | ipd_mae_4_8k | 7 | 4.82 | 5.11 | -0.30 | 2/7 | 0.453 | 是 |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 3.04 | 2.97 | +0.07 | 6/10 | 0.754 | 是 |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 7.00 | 11.79 | -4.80 | 10/10 | 0.002 | 是 |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 5.73 | 4.52 | +1.21 | 6/10 | 0.754 | 是 |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 1.17 | 0.80 | +0.36 | 9/9 | 0.004 | **否** |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 6 | 4.73 | 7.35 | -2.62 | 6/6 | 0.031 | 是 |
| 48k | Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_energy_ratio_db | 10 | -0.94 | 0.05 | -0.99 | 10/10 | 0.002 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 3.80 | 2.97 | +0.83 | 10/10 | 0.002 | 是 |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 0.00 | 11.79 | -11.79 | 10/10 | 0.002 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 17.13 | 4.52 | +12.62 | 10/10 | 0.002 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 1.18 | 0.80 | +0.37 | 9/9 | 0.004 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 6 | 5.05 | 7.35 | -2.29 | 6/6 | 0.031 | 是 |

这是**配对设计**（同一批 10 首），所以用逐首符号检验而不是两样本区间重叠：10/10 同向 p≈0.002、9/10 p≈0.021、8/10 p≈0.11。中位差在共同有效首上算，与主表全有效中位可能不同。**p 只说明方向稳定，不说明差异大小**——Δ 很小时仍可能听不出来。「分布重叠」只描述边际分布，不参与判定。32 kHz 档只有 H3，**无档内分辨**。

自动判定（同一档、同一对产品；p<0.05 记为配对可分辨）：

- 44.1k · SAO 1.0 VAE vs SA3 SAME codec（生成式间（可排序））：配对可分辨：side_snr_db、gap_db、side_energy_ratio_db；配对不可分辨：mel_db、coh_ratio_4_8k、ipd_mae_4_8k
- 44.1k · SAO 1.0 VAE vs DAC 44.1 kHz（基线参照）：配对可分辨：mel_db、gap_db、coh_ratio_4_8k；配对不可分辨：side_snr_db、ipd_mae_4_8k、side_energy_ratio_db
- 44.1k · SA3 SAME codec vs DAC 44.1 kHz（基线参照）：配对可分辨：mel_db、gap_db、coh_ratio_4_8k、side_energy_ratio_db；配对不可分辨：side_snr_db、ipd_mae_4_8k
- 48k · Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径）（基线参照）：配对可分辨：mel_db、side_snr_db、gap_db、coh_ratio_4_8k；配对不可分辨：ipd_mae_4_8k
- 48k · Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断）（含诊断路径）：配对可分辨：side_snr_db、coh_ratio_4_8k、ipd_mae_4_8k、side_energy_ratio_db；配对不可分辨：mel_db、gap_db
- 48k · HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db、side_snr_db、gap_db、coh_ratio_4_8k、ipd_mae_4_8k


## 4 候选清单收口（五家之后还剩什么）

| 候选 | 结论 | 证据 |
|---|---|---|
| Step-Audio 2 | **不可做往返**：只有 encoder（`speech_tokenizer_v1.onnx` 522,625,011 B + `linguistic_tokenizer.npy` 2,097,280 B），无 decoder | `docs/vae-candidates-2026-12-08.md` |
| Wan 2.x / HappyWan | **无音频 VAE**：仓库里的 `Wan2.1_VAE.pth`（507 MB）是视频 VAE，S2V 的音频是输入（wav2vec2）；2.5+ 未开源 | 同上 |
| MAGI-2 | **不是新候选**：其音频 VAE 就是 SAO 1.0（`stable-audio-open-1.0/model.safetensors` 4,853,889,016 B，config 逐项一致），不重复跑 | 同上 |
| Stable Audio 2.0 | **无公开权重**：官方只发 API，HF 组织无该 repo | 同上 |
| DAC 44.1 kHz | **已跑（本轮）**：306,507,276 B / MIT；但它是**单声道 codec**（`encoder.conv1.weight [64,1,7]`、`decoder.conv2.weight [1,96,7]`），立体声只能逐声道编码——性质是 codec 基线 + 「逐声道 + 高码率」容量对照，不进生成式排名 | `data/recon_dac44k/run.json` |
| Mimi | **不跑**：24 kHz / mono / 12.5 Hz×256d，立体声与高频都没有参考价值（CC-BY-4.0，385 MB） | `docs/vae-candidates-2026-12-08.md` |

DAC 的结构与 Chief 初判不同（初判「和 SAO/SA3 同为 44.1k 立体声」）：它是 mono codec，所以本轮按**逐声道交付**跑，并在表里标为 codec 基线。它因此成为「同样逐声道、但码率高两个数量级」的对照——用来区分 H3 的塌陷是「逐声道架构必然」还是「逐声道 + 低容量」。

## 附录 A 逐首明细

### H3 AudioVAE（32k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.43 | 0.59 | 6.78 | 0.711 | 0.733 | 32.1° | +1.73 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.32 | 6.03 | 4.08 | 0.934 | 0.674 | 40.0° | +0.14 | 90 | 75 | bandwidth_loss, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.31 | 8.42 | 2.57 | 0.892 | 0.449 | 40.0° | -0.04 | 85 | 70 | stereo_decorrelated, telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.15 | 5.77 | 3.87 | 0.723 | 1.066 | n/a | +0.39 | 88 | 73 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 2.33 | -3.07 | 9.76 | 0.854 | 0.789 | 20.7° | +3.76 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.32 | 6.51 | 3.32 | 0.293 | 0.207 | n/a | +0.52 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 2.07 | 0.52 | 7.75 | 0.902 | 0.546 | 11.2° | +1.29 | 80 | 65 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.13 | 10.91 | 3.42 | 0.471 | 0.400 | n/a | +0.31 | 80 | 65 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.10 | 4.05 | 3.76 | n/a | n/a | n/a | +0.52 | 85 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.17 | 3.38 | 10.34 | 0.917 | 0.918 | 10.7° | +1.50 | 79 | 64 | stereo_decorrelated, telephone_band |

### SAO 1.0 VAE（44.1k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.17 | 0.77 | 3.87 | 0.994 | 0.966 | 8.7° | +0.28 | 90 | 90 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.39 | 4.05 | 0.90 | 0.982 | 0.906 | 11.9° | +0.08 | 90 | 90 | bandwidth_loss |
| Alexander Ross - Velvet Curtain | 3.62 | 5.38 | 0.01 | 0.980 | 0.977 | 13.6° | +0.48 | 85 | 85 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 3.07 | 4.15 | 0.97 | 0.970 | 0.984 | n/a | +0.23 | 83 | 83 | ref_mostly_silent, telephone_band |
| Auctioneer - Our Future Faces | 2.89 | -0.87 | 5.62 | 1.004 | 0.995 | 4.2° | +0.41 | 90 | 90 | bandwidth_limited |
| Celestial Shore - Die For Us | 3.14 | 5.30 | -0.28 | 0.930 | 1.004 | 8.3° | +0.30 | 90 | 90 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 2.49 | 1.33 | 4.27 | 1.031 | 0.999 | 2.8° | +0.30 | 80 | 80 | narrowband |
| Helado Negro - Mitad Del Mundo | 2.72 | 10.54 | -1.67 | 1.215 | 1.123 | n/a | +0.38 | 80 | 80 | narrowband |
| Hop Along - Sister Cities | 2.84 | 2.59 | 2.38 | n/a | n/a | n/a | +0.44 | 85 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.69 | 6.78 | 4.64 | 1.000 | 1.002 | 3.4° | +0.38 | 79 | 79 | telephone_band |

### SA3 SAME codec（44.1k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.69 | 2.40 | 7.13 | 0.996 | 0.982 | 6.4° | -0.15 | 90 | 90 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 2.73 | 7.08 | 5.01 | 0.969 | 0.911 | 10.9° | +0.01 | 90 | 90 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 3.07 | 12.34 | 0.33 | 1.000 | 0.968 | 11.9° | -0.10 | 85 | 85 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.46 | 6.49 | 4.77 | 0.844 | 0.981 | n/a | -0.01 | 88 | 88 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 2.59 | 1.67 | 8.05 | 1.004 | 0.996 | 5.0° | -0.92 | 84 | 84 | bandwidth_limited |
| Celestial Shore - Die For Us | 2.78 | 9.08 | 2.80 | 0.853 | 0.988 | 15.8° | +0.02 | 90 | 90 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 2.56 | 4.60 | 8.38 | 1.014 | 0.994 | 2.6° | -0.31 | 80 | 80 | narrowband |
| Helado Negro - Mitad Del Mundo | 2.80 | 15.66 | 3.69 | 0.896 | 0.795 | n/a | -0.02 | 80 | 65 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.69 | 4.37 | 4.66 | n/a | n/a | n/a | +0.16 | 85 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.62 | 10.47 | 7.85 | 1.001 | 1.008 | 3.4° | -0.37 | 79 | 79 | telephone_band |

### DAC 44.1 kHz（44.1k，codec baseline）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.28 | -0.08 | 10.12 | 0.561 | 0.526 | n/a | +2.40 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.29 | 5.60 | 6.09 | 0.794 | 0.594 | n/a | +0.49 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.33 | 7.12 | 4.55 | 0.741 | 0.450 | n/a | +0.37 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Atlantis Bound - It Was My Fault For Waiting | 2.05 | 7.26 | 4.93 | 0.484 | 0.646 | n/a | +0.16 | 88 | 73 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 2.21 | -6.96 | 16.06 | 0.665 | 0.580 | 9.8° | +7.46 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.19 | 8.91 | 3.94 | 0.388 | 0.233 | n/a | +0.26 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 1.97 | -2.44 | 13.64 | 0.677 | 0.542 | 8.7° | +3.92 | 80 | 65 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.04 | 11.31 | 5.22 | 0.421 | 0.344 | n/a | +0.24 | 80 | 65 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 1.99 | 6.18 | 4.51 | n/a | n/a | n/a | +0.24 | 85 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.10 | -3.70 | 18.93 | 0.774 | 0.827 | 8.0° | +5.48 | 85 | 70 | stereo_decorrelated, telephone_band |

### Encodec 48 kHz（48k，codec baseline）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.09 | 4.76 | 6.39 | 1.064 | 1.285 | 4.8° | -1.55 | 97 | 90 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.01 | 8.26 | 3.17 | 1.207 | 1.502 | 9.9° | -0.60 | 97 | 90 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 2.92 | 10.34 | 1.29 | 1.048 | 1.166 | 25.3° | -0.30 | 85 | 85 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.88 | 7.92 | 4.60 | 2.553 | 2.769 | n/a | -0.59 | 95 | 88 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 2.82 | 1.52 | 9.17 | 1.018 | 1.002 | 3.1° | -3.27 | 91 | 84 | bandwidth_limited |
| Celestial Shore - Die For Us | 3.15 | 8.27 | 4.26 | 1.576 | 1.081 | 7.5° | -0.73 | 97 | 90 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 3.06 | 3.53 | 8.73 | 1.036 | 0.999 | 3.4° | -3.35 | 80 | 80 | narrowband |
| Helado Negro - Mitad Del Mundo | 3.58 | 9.22 | 7.36 | 1.770 | 1.969 | n/a | -0.62 | 97 | 80 | narrowband |
| Hop Along - Sister Cities | 3.10 | 6.07 | 5.07 | n/a | n/a | n/a | -1.15 | 97 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.96 | 3.92 | 13.78 | 1.002 | 1.013 | 4.6° | -1.54 | 91 | 84 | bandwidth_limited |

### HunyuanVideo-Foley DAC-VAE（交付口径）（48k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.88 | 0.00 | 13.43 | 1.072 | 1.298 | 5.1° | n/a | 89 | 82 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.72 | 0.00 | 15.18 | 1.213 | 1.508 | 8.8° | n/a | 89 | 82 | bandwidth_loss |
| Alexander Ross - Velvet Curtain | 3.60 | 0.00 | 16.64 | 1.051 | 1.176 | 24.4° | n/a | 82 | 82 | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 4.76 | 0.00 | 17.57 | 2.578 | 2.786 | n/a | n/a | 87 | 80 | bandwidth_loss, ref_mostly_silent |
| Auctioneer - Our Future Faces | 3.28 | 0.00 | 12.88 | 1.019 | 1.002 | 5.0° | n/a | 89 | 82 | bandwidth_limited |
| Celestial Shore - Die For Us | 4.68 | 0.00 | 19.16 | 1.596 | 1.083 | 6.9° | n/a | 89 | 82 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 3.49 | 0.00 | 17.39 | 1.038 | 1.001 | 2.2° | n/a | 89 | 72 | narrowband |
| Helado Negro - Mitad Del Mundo | 4.78 | 0.00 | 34.88 | 1.907 | 2.098 | n/a | n/a | 72 | 72 | narrowband |
| Hop Along - Sister Cities | 5.19 | 0.00 | 16.87 | n/a | n/a | n/a | n/a | 89 | 77 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 3.19 | 0.00 | 21.05 | 1.003 | 1.014 | 3.4° | n/a | 89 | 82 | bandwidth_limited |

### Hunyuan DAC-VAE（逐声道，诊断）（48k，generative VAE (diagnostic)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | score_audio | score_audio_pair | pair flags |
|---|---|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.08 | 5.97 | 7.70 | 0.879 | 0.818 | 8.0° | +0.14 | 97 | 75 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.71 | 11.33 | 4.11 | 0.951 | 0.771 | 15.5° | +0.00 | 97 | 75 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.24 | 16.05 | 0.88 | 0.973 | 0.762 | 26.1° | +0.06 | 90 | 75 | bandwidth_limited, stereo_decorrelated |
| Atlantis Bound - It Was My Fault For Waiting | 2.92 | 13.46 | 4.34 | 0.729 | 0.927 | n/a | +0.00 | 95 | 73 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 3.05 | 2.45 | 10.79 | 0.916 | 0.802 | 6.7° | +1.75 | 97 | 75 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.97 | 20.35 | -0.62 | 0.770 | 0.466 | n/a | +0.04 | 97 | 75 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 3.22 | 7.45 | 10.43 | 0.869 | 0.701 | 5.9° | +0.62 | 97 | 65 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.96 | 31.12 | 4.12 | 0.774 | 0.883 | n/a | +0.03 | 97 | 65 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.93 | 12.26 | 4.70 | n/a | n/a | n/a | -0.05 | 97 | 85 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 3.03 | 8.39 | 12.83 | 0.945 | 0.936 | 5.2° | +0.44 | 91 | 84 | bandwidth_limited |

## 附录 B 一键重跑与数据来源

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/summary_table.py   # 重算全部数字，写 JSON + 本文件
```

- JSON：`data/summary/summary_table.json`（含每首明细、刺激自检、分辨区间）
- 重建数据：`data/recon10_1020`（H3 32k）、`data/recon_sao` / `data/recon_sa3`（44.1k）、`data/recon_dac44k`（新增）、`data/recon_encodec48k` / `data/recon_hunyuan48k` / `data/recon_hunyuan48k_pc`（48k）
- 判据：methodology v0.4 §7.7–7.9；`avqc` 包内指标（mel / 立体声 / 带宽 / 评分）
- **加新模型**：把重建放到 `data/recon_<name>/<track>/{ref,rec}.wav`，在 `PRODUCTS` 加一行（档位 / 采样率 / 立体声结构 / 是否可排序），重跑上面的命令即可；刺激自检不过会直接失败，数字不会悄悄混进表。

