# 跨产品往返评测总表（v2 · 体检卡版）

> 生成：`python scripts/summary_table.py`。**所有数字由该脚本从重建 WAV 重算并写入 `data/summary/summary_table.json`，本文件不得手改。**
> 每格为 **中位 (min–max)**；`n<5` 标小样本、`n≤2` 标中位无意义。禁止为凑中位数补样本。

## 0 为什么这张表没有总分

v1 用的 `score_audio` / `score_audio_pair` 已从所有对比表里删掉，JSON 里保留原始记录。理由：**它区分不出好坏**（五家 64–97 分，排序与判别量不一致），而且 `stereo_decorrelated` 的 15 分权重**没有经过听感人评校准**——按总分排名等于让一个未校准的权重做结论。本表改为**逐产品挑毛病**：每条毛病都要能追到具体曲目和数值。

## 0.5 相位保真复议（v0.6 门限，全部产品口径重算）

v0.6 之前只有 WavTokenizer 被标了「相位不保真」；这一节把同一门限**回审到每一个已评测产品**。判据在 `avqc.metrics.measure_phase_fidelity`（本次补进包、带测试）：先按互相关对齐，再算三项相关——**逐样本相关**（相位保真）、**包络相关**（帧 RMS）、**幅度谱相关**（64 带 log-mel）。判定：逐样本相关 ≤ 0.20 且 max(包络, 幅度谱) ≥ 0.30 ⇒ **波形类指标（SNR / side SNR / 相干比 / IPD / side 能量）N/A**；两者都近零 ⇒ 解码损坏。

| 产品 | 档 | n | 逐样本相关（相位） | 包络相关 | 幅度谱相关 | 逐首判定 | 波形指标 |
|---|---|---|---|---|---|---|---|
| H3 AudioVAE | 32k | 10 | 0.94 (0.89–0.98) | 1.00 (0.99–1.00) | 0.98 (0.96–0.99) | preserved×10 | 波形指标可用 |
| WavTokenizer 40 Hz（mono 交付） | 24k | 10 | 0.04 (0.03–0.07) | 0.62 (0.11–0.82) | 0.83 (0.62–0.94) | phase_unreliable×10 | **N/A（相位不保真）** |
| WavTokenizer 40 Hz（逐声道，诊断） | 24k | 10 | 0.03 (0.02–0.07) | 0.59 (0.31–0.83) | 0.85 (0.76–0.93) | phase_unreliable×10 | **N/A（相位不保真）** |
| EnCodec 32 kHz（mono 交付） | 32k | 10 | 0.78 (0.71–0.93) | 0.94 (0.81–0.97) | 0.94 (0.93–0.97) | preserved×10 | 波形指标可用 |
| EnCodec 32 kHz（逐声道，诊断） | 32k | 10 | 0.83 (0.77–0.93) | 0.95 (0.92–0.98) | 0.95 (0.93–0.97) | preserved×10 | 波形指标可用 |
| SAO 1.0 VAE | 44.1k | 10 | 0.84 (0.82–0.96) | 0.98 (0.94–0.99) | 0.97 (0.95–0.98) | preserved×10 | 波形指标可用 |
| SA3 SAME codec | 44.1k | 10 | 0.96 (0.91–0.99) | 1.00 (0.98–1.00) | 0.97 (0.96–0.98) | preserved×10 | 波形指标可用 |
| DAC 44.1 kHz | 44.1k | 10 | 0.96 (0.92–0.98) | 0.99 (0.98–0.99) | 0.98 (0.97–0.99) | preserved×10 | 波形指标可用 |
| Encodec 48 kHz | 48k | 10 | 0.96 (0.94–0.99) | 0.99 (0.98–1.00) | 0.95 (0.94–0.97) | preserved×10 | 波形指标可用 |
| Opus 128 kbps | 48k | 10 | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.96 (0.94–0.99) | preserved×10 | 波形指标可用 |
| AAC-LC 128 kbps | 44.1k | 10 | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.93 (0.88–0.97) | preserved×10 | 波形指标可用 |
| MP3 128 kbps | 44.1k | 10 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.92 (0.87–0.96) | preserved×10 | 波形指标可用 |
| HunyuanVideo-Foley DAC-VAE（交付口径） | 48k | 10 | 0.92 (0.87–1.00) | 0.98 (0.86–1.00) | 0.94 (0.92–0.97) | preserved×10 | 波形指标可用 |
| Hunyuan DAC-VAE（逐声道，诊断） | 48k | 10 | 0.99 (0.97–1.00) | 1.00 (1.00–1.00) | 0.94 (0.92–0.98) | preserved×10 | 波形指标可用 |

**改判清单（就地划掉，不悄悄改数字）**

- 维持 N/A：WavTokenizer 40 Hz（mono 交付）（10/10 首）、WavTokenizer 40 Hz（逐声道，诊断）（10/10 首）。
- **没有新增改判**：其余产品口径的逐样本相关中位全部高于 0.20，此前报过的波形指标继续有效。

分离度：有效产品逐样本相关中位 0.78–1.00，不适用产品 0.03–0.04——门限不是靠调参卡出来的，两类之间没有中间地带。

> 上一版 WavTokenizer 的「包络 0.41 / 幅度谱 0.63」是临时脚本读数（整段下混、未先对齐）；包内实现（先对齐、逐声道、−60 dB 静音门）给的是上表的值。两套读法**都**远高于内容门限、**都**远低于波形门限，结论不变；从此以包内读数为准，脚本里不再有第二套实现。

## 1 总览（不评分）

| 产品 | 档 | 性质 | 立体声结构 | 缺陷类型 | 主要优点 | 主要毛病 |
|---|---|---|---|---|---|---|
| H3 AudioVAE | 32k | generative VAE | per-channel (2 encodes/track) | 脱钩（9/10 塌陷） | mel 2.24 dB（档内最低） | 脱钩 9/10（4–8k 0.67） |
| WavTokenizer 40 Hz（mono 交付） | 24k | tokenizer baseline (mono delivery) | mono tokenizer → dual mono delivery | 无双声道（dual_mono 10/10）；相位不保真（波形指标 N/A） | — | 无双声道 10/10；相位不保真（波形指标 N/A） |
| WavTokenizer 40 Hz（逐声道，诊断） | 24k | tokenizer baseline (diagnostic) | per-channel, not a delivery path | 相位不保真（脱钩不可判） | mel 4.79 dB（档内最低） | 相位不保真（脱钩不可判） |
| EnCodec 32 kHz（mono 交付） | 32k | codec baseline (mono delivery) | mono codec → dual mono delivery | 无双声道（dual_mono 10/10） | 无削波 / 断音 / 工频 | 无双声道 10/10 |
| EnCodec 32 kHz（逐声道，诊断） | 32k | codec baseline (diagnostic) | per-channel, not a delivery path | 脱钩（8/10 塌陷） | 无削波 / 断音 / 工频 | 脱钩 8/10（4–8k 0.71） |
| SAO 1.0 VAE | 44.1k | generative VAE | joint stereo (1 encode/track) | 未见明显缺陷（0/10 塌陷） | 相干比 1.00（未脱钩） | 带宽损失 1/10 |
| SA3 SAME codec | 44.1k | generative VAE | joint stereo (1 encode/track) | 部分脱钩（1/10 塌陷） | 相干比 0.98（未脱钩） | 部分脱钩 1/10（4–8k 0.98） |
| DAC 44.1 kHz | 44.1k | codec baseline | mono codec, per-channel delivery | 脱钩（9/10 塌陷） | mel 2.14 dB（档内最低） | 脱钩 9/10（4–8k 0.54） |
| Encodec 48 kHz | 48k | codec baseline | joint stereo (1 encode/track) | 收窄（0/10 塌陷） | 相干比 1.17（未脱钩） | 收窄（side -0.94 dB） |
| Opus 128 kbps | 48k | engineering codec (reference baseline) | joint stereo (1 encode/track) | 未见明显缺陷（0/10 塌陷） | mel 1.55 dB（档内最低） | 近双单声道 2/10 |
| AAC-LC 128 kbps | 44.1k | engineering codec | joint stereo (M/S coding) | 部分脱钩（3/10 塌陷） | 相干比 0.95（未脱钩） | 部分脱钩 3/10（4–8k 0.95） |
| MP3 128 kbps | 44.1k | engineering codec | joint stereo | 未见明显缺陷（0/10 塌陷） | side SNR 17.43 dB（档内最高） | 近双单声道 1/10 |
| HunyuanVideo-Foley DAC-VAE（交付口径） | 48k | generative VAE | mono VAE → dual mono delivery | 无双声道（dual_mono 10/10） | 无削波 / 断音 / 工频 | 无双声道 10/10 |
| Hunyuan DAC-VAE（逐声道，诊断） | 48k | generative VAE (diagnostic) | per-channel, not a delivery path | 脱钩（8/10 塌陷） | 无削波 / 断音 / 工频 | 脱钩 8/10（4–8k 0.80） |

> **`Opus 128 kbps` 是参照基准，不是参赛者。** side SNR 15.76 dB / 4–8k 相干比 1.00 / IPD 2.3° 是人类工程 codec 在 128 kbps 立体声下做到的上界参考：它同时校准了「这套指标在已知良好对象上应该读出什么」，第一次给「立体声最多能保到什么程度」一个数字。**它不是生成模型该达到的目标**——生成模型的输入是自己 VAE 的 latent，不是原始波形，两者路径不同，只作量级参照。

## 2 刺激自检（同一段 MUSDB 10–20 s 窗口）

共 140 对参考，**140/140 通过**（阈值 0.0001 = 16-bit 1 LSB；最大偏差 3.05e-05）。基准是 `data/recon_sa3` 的 44.1 kHz 参考（与 `data/musdb10/<track>/mixture.wav` 的 10–20 s 段逐位相同）。

| 产品档 | 参考采样率 | 样本数 | 与基准最大偏差 | 结论 |
|---|---|---|---|---|
| H3 AudioVAE | 32000 Hz | 320000 | 3.05e-05 | ✅ |
| WavTokenizer 40 Hz（mono 交付） | 24000 Hz | 240000 | 3.05e-05 | ✅ |
| WavTokenizer 40 Hz（逐声道，诊断） | 24000 Hz | 240000 | 3.05e-05 | ✅ |
| EnCodec 32 kHz（mono 交付） | 32000 Hz | 320000 | 3.05e-05 | ✅ |
| EnCodec 32 kHz（逐声道，诊断） | 32000 Hz | 320000 | 3.05e-05 | ✅ |
| SAO 1.0 VAE | 44100 Hz | 440320 | 0.00e+00 | ✅ |
| SA3 SAME codec | 44100 Hz | 441000 | 0.00e+00 | ✅ |
| DAC 44.1 kHz | 44100 Hz | 440832 | 0.00e+00 | ✅ |
| Encodec 48 kHz | 48000 Hz | 480000 | 3.05e-05 | ✅ |
| Opus 128 kbps | 48000 Hz | 480000 | 3.05e-05 | ✅ |
| AAC-LC 128 kbps | 44100 Hz | 441000 | 0.00e+00 | ✅ |
| MP3 128 kbps | 44100 Hz | 441000 | 0.00e+00 | ✅ |
| HunyuanVideo-Foley DAC-VAE（交付口径） | 48000 Hz | 480000 | 3.05e-05 | ✅ |
| Hunyuan DAC-VAE（逐声道，诊断） | 48000 Hz | 480000 | 3.05e-05 | ✅ |

## 3 按产品逐行（分档，不跨档横比）

判据来源：`analyze_pair(ref, rec)`（pair 路径）+ `avqc.metrics.stereo` 分频段量。**没有综合分**；排序与判读全部用下面的判别量和体检卡。

### 24k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|
| WavTokenizer 40 Hz（mono 交付） | tokenizer baseline (mono delivery) | mono tokenizer → dual mono delivery | 10 | 5.27 (4.45–5.95) | N/A（相位不保真） | N/A（相位不保真） | N/A（相位不保真） | N/A（相位不保真） | 无双声道 | N/A（相位不保真） |
| WavTokenizer 40 Hz（逐声道，诊断） | tokenizer baseline (diagnostic) | per-channel, not a delivery path | 10 | 4.79 (4.35–5.22) | N/A（相位不保真） | N/A（相位不保真） | N/A（相位不保真） | N/A（相位不保真） | 相位不保真（脱钩不可判） | N/A（相位不保真） |

### 32k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | generative VAE | per-channel (2 encodes/track) | 10 | 2.24 (2.07–2.43) | 4.91 (-3.07–10.91) | 0.67 (0.21–1.07) [n=9] | 26.41 (10.69–40.02) [n=6] | 3.97 (2.57–10.34) | 脱钩（9/10 塌陷 flag） | 9/10（bandwidth_loss×1、stereo_decorrelated×9） |
| EnCodec 32 kHz（mono 交付） | codec baseline (mono delivery) | mono codec → dual mono delivery | 10 | 4.39 (3.33–7.81) | 0.00 (0.00–0.00) | 1.16 (1.00–2.71) [n=9] | 4.98 (1.94–23.36) [n=7] | 5.21 (3.12–8.77) | 无双声道（0/10 塌陷 flag） | 2/10（bandwidth_loss×1、bandwidth_loss_severe×1） |
| EnCodec 32 kHz（逐声道，诊断） | codec baseline (diagnostic) | per-channel, not a delivery path | 10 | 3.59 (2.86–5.83) | 0.91 (-8.96–5.04) | 0.71 (0.32–1.27) [n=9] | 16.25 (11.89–23.42) [n=5] | 4.67 (2.70–17.38) | 脱钩（8/10 塌陷 flag） | 9/10（bandwidth_loss×1、bandwidth_loss_severe×1、stereo_decorrelated×8） |

### 44.1k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|
| SAO 1.0 VAE | generative VAE | joint stereo (1 encode/track) | 10 | 2.98 (2.49–3.62) | 4.10 (-0.87–10.54) | 1.00 (0.91–1.12) [n=9] | 8.33 (2.82–13.60) [n=7] | 1.68 (-1.67–5.62) | 未见明显缺陷（0/10 塌陷 flag） | 1/10（bandwidth_loss×1） |
| SA3 SAME codec | generative VAE | joint stereo (1 encode/track) | 10 | 2.69 (2.46–3.07) | 6.79 (1.67–15.66) | 0.98 (0.79–1.01) [n=9] | 6.41 (2.64–15.85) [n=7] | 4.89 (0.33–8.38) | 部分脱钩（1/10 塌陷 flag） | 1/10（stereo_decorrelated×1） |
| DAC 44.1 kHz | codec baseline | mono codec, per-channel delivery | 10 | 2.14 (1.97–2.33) | 5.89 (-6.96–11.31) | 0.54 (0.23–0.83) [n=9] | 8.66 (7.96–9.85) [n=3，小样本（n<5）] | 5.66 (3.94–18.93) | 脱钩（9/10 塌陷 flag） | 9/10（stereo_decorrelated×9） |
| AAC-LC 128 kbps | engineering codec | joint stereo (M/S coding) | 10 | 2.48 (1.75–2.98) | 14.79 (6.96–25.68) | 0.95 (0.64–1.00) [n=9] | 2.85 (2.26–3.61) [n=7] | 6.81 (3.61–19.53) | 部分脱钩（3/10 塌陷 flag） | 3/10（stereo_decorrelated×3） |
| MP3 128 kbps | engineering codec | joint stereo | 10 | 3.24 (2.31–3.90) | 17.43 (11.29–23.73) | 0.99 (0.91–1.00) [n=9] | 2.21 (1.26–2.63) [n=7] | 5.43 (0.45–11.00) | 未见明显缺陷（0/10 塌陷 flag） | 0/10 |

### 48k 档

| 产品 | 性质 | 立体声结构 | n | mel-L1 dB | side SNR dB | 4–8k 相干比 | 4–8k IPD MAE | mid-side gap dB | 立体声缺陷 | 参考相对 flag 首数 |
|---|---|---|---|---|---|---|---|---|---|---|
| Encodec 48 kHz | codec baseline | joint stereo (1 encode/track) | 10 | 3.04 (2.82–3.58) | 7.00 (1.52–10.34) | 1.17 (1.00–2.77) [n=9] | 4.82 (3.08–25.33) [n=7] | 5.73 (1.29–13.78) | 收窄（0/10 塌陷 flag） | 0/10 |
| Opus 128 kbps | engineering codec (reference baseline) | joint stereo (1 encode/track) | 10 | 1.55 (0.95–1.69) | 15.76 (3.33–23.99) | 1.00 (1.00–1.03) [n=9] | 2.29 (1.50–4.90) [n=7] | 7.63 (3.64–21.92) | 未见明显缺陷（0/10 塌陷 flag） | 0/10 |
| HunyuanVideo-Foley DAC-VAE（交付口径） | generative VAE | mono VAE → dual mono delivery | 10 | 3.80 (3.19–5.19) | 0.00 (0.00–0.00) | 1.18 (1.00–2.79) [n=9] | 5.11 (2.19–24.39) [n=7] | 17.13 (12.88–34.88) | 无双声道（0/10 塌陷 flag） | 2/10（bandwidth_loss×2） |
| Hunyuan DAC-VAE（逐声道，诊断） | generative VAE (diagnostic) | per-channel, not a delivery path | 10 | 2.97 (2.24–3.22) | 11.79 (2.45–31.12) | 0.80 (0.47–0.94) [n=9] | 7.35 (5.15–26.08) [n=6] | 4.52 (-0.62–12.83) | 脱钩（8/10 塌陷 flag） | 8/10（stereo_decorrelated×8） |

> **48 kHz 档的绝对值不与 32k / 44.1k 横比**；`Hunyuan 交付` 没有立体声（dual_mono 10/10），不参与「谁立体声好」的排名；`Hunyuan 逐声道` 是诊断路径，不是交付路径。codec 基线（DAC / Encodec / Opus / AAC / MP3）只作工程参照。

两个要防误读的格子：

- `Hunyuan 交付` 的 4–8k 相干比 ≈1.2 是**伪值**：L==R 时重建相干性恒为 1，比值只反映参考自身的相干性。这一行只看 `dual_mono` 与 side SNR=0。
- `WavTokenizer` / `EnCodec` 是**离散 token**；本表的 mel / 立体声 / 带宽指标照常算，但「连续 latent 的协方差 / 参与率 / κ(Σ)」不适用（离散序列没有连续 latent 协方差）。
- 相干比只统计**参考在该频段本身有立体声像**的片段（`evaluated`，n=9）；把参考无像的那 1 首也算进来，H3 是 0.64、Encodec 是 1.23，与旧报告的全量口径一致。主表用 evaluated-only，因为无像片段的比值是噪声。

## 4 体检卡（每条毛病都能追到曲目和数值）

### 24k 档

#### WavTokenizer 40 Hz（mono 交付）（24k / tokenizer baseline (mono delivery) / mono tokenizer → dual mono delivery）

> 相位保真：逐样本 0.04、包络 0.62、幅度谱 0.83 → **N/A（相位不保真）**。

**它做对了什么**

- rolloff999 相对比中位 1.10，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 无双声道（模型单声道，交付时复制双声道） | 10/10 | 全带 | ANiMAL - Rockshow：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Alexander Ross - Goodbye Bolero：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Alexander Ross - Velvet Curtain：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Atlantis Bound - It Was My Fault For Waiting：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Auctioneer - Our Future Faces：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Celestial Shore - Die For Us：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Faces On Film - Waiting For Ga：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Helado Negro - Mitad Del Mundo：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Hop Along - Sister Cities：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位）；Invisible Familiars - Disturbing Wildlife：L/R 逐样本相同（dual_mono 绝对判据，不依赖相位） |
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Helado Negro - Mitad Del Mundo：有效带宽 2279 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

相位不保真（逐样本相关≈0），包络/频谱仍有内容；因此 SNR / side SNR / 相干比 / IPD 不适用，只看 mel-L1、带宽与是否双声道。

**一句话判词**

WavTokenizer 40 Hz（mono 交付）：mel-L1 5.27 dB，但波形 SNR N/A（该产品全部曲目波形指标作废）、逐样本相关≈0——它保住了包络/频谱、没保住相位；相位类指标不能当保真判据。

#### WavTokenizer 40 Hz（逐声道，诊断）（24k / tokenizer baseline (diagnostic) / per-channel, not a delivery path）

> 相位保真：逐样本 0.03、包络 0.59、幅度谱 0.85 → **N/A（相位不保真）**。

**它做对了什么**

- mel-L1 中位 4.79 dB，是 24k 档 2 个产品里最低
- rolloff999 相对比中位 1.10，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Helado Negro - Mitad Del Mundo：有效带宽 2385 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

相位不保真（逐样本相关≈0），包络/频谱仍有内容；因此 SNR / side SNR / 相干比 / IPD 不适用，只看 mel-L1、带宽与是否双声道。

**一句话判词**

WavTokenizer 40 Hz（逐声道，诊断）：mel-L1 4.79 dB，但波形 SNR N/A（该产品全部曲目波形指标作废）、逐样本相关≈0——它保住了包络/频谱、没保住相位；相位类指标不能当保真判据。

### 32k 档

#### H3 AudioVAE（32k / generative VAE / per-channel (2 encodes/track)）

> 相位保真：逐样本 0.94、包络 1.00、幅度谱 0.98 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 2.24 dB，是 32k 档 3 个产品里最低
- side SNR 中位 4.91 dB，档内最高
- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 9/10 | ≥2 kHz（逐首最低带见明细） | ANiMAL - Rockshow：最低带 2000-4000 比值 0.711，4–8k 0.733；Alexander Ross - Goodbye Bolero：最低带 4000-8000 比值 0.674，4–8k 0.674；Alexander Ross - Velvet Curtain：最低带 8000-14000 比值 0.369，4–8k 0.449；Atlantis Bound - It Was My Fault For Waiting：最低带 2000-4000 比值 0.723，4–8k 1.066；Auctioneer - Our Future Faces：最低带 4000-8000 比值 0.789，4–8k 0.789；Celestial Shore - Die For Us：最低带 4000-8000 比值 0.207，4–8k 0.207；Faces On Film - Waiting For Ga：最低带 8000-14000 比值 0.487，4–8k 0.546；Helado Negro - Mitad Del Mundo：最低带 4000-8000 比值 0.400，4–8k 0.400；Invisible Familiars - Disturbing Wildlife：最低带 2000-4000 比值 0.917，4–8k 0.918（IPD σ 比触发） |
| 相对带宽损失 | 1/10 | rolloff999 | Alexander Ross - Goodbye Bolero：rolloff 比 0.89 |
| 近双单声道（绝对判据） | 1/10 | 全带 | Invisible Familiars - Disturbing Wildlife：side SNR 3.38 dB，mid-side gap 10.34 dB |
| 电话带（有效带宽 <8 kHz） | 3/10 | 全带带宽 | Alexander Ross - Velvet Curtain：有效带宽 7703 Hz；Hop Along - Sister Cities：有效带宽 6336 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7430 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2484 Hz；Helado Negro - Mitad Del Mundo：有效带宽 2070 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

单声道/下混场景可用；不能作为立体声 latent 参照（≥2 kHz 的声道关系被破坏）。 4–8k IPD 只有 6/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 6 首。

**一句话判词**

H3 AudioVAE：4–8k 相干比 0.67、IPD 26.4°（6/10 有效）、9/10 首触发——它把 ≥2 kHz 的左右关系弄丢了，而 mel-L1 2.24 dB 仍接近参考：坏的是相位，不是频谱。

#### EnCodec 32 kHz（mono 交付）（32k / codec baseline (mono delivery) / mono codec → dual mono delivery）

> 相位保真：逐样本 0.78、包络 0.94、幅度谱 0.94 → 波形指标可用。

**它做对了什么**

- 4–8k IPD MAE 中位 5.0°（7/10 首有效），档内最低
- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 无双声道（模型单声道，交付时复制双声道） | 10/10 | 全带 | ANiMAL - Rockshow：side SNR 0.00 dB；Alexander Ross - Goodbye Bolero：side SNR 0.00 dB；Alexander Ross - Velvet Curtain：side SNR 0.00 dB；Atlantis Bound - It Was My Fault For Waiting：side SNR 0.00 dB；Auctioneer - Our Future Faces：side SNR 0.00 dB；Celestial Shore - Die For Us：side SNR 0.00 dB；Faces On Film - Waiting For Ga：side SNR 0.00 dB；Helado Negro - Mitad Del Mundo：side SNR 0.00 dB；Hop Along - Sister Cities：side SNR 0.00 dB；Invisible Familiars - Disturbing Wildlife：side SNR 0.00 dB |
| 相对带宽损失 | 2/10 | rolloff999 | Alexander Ross - Goodbye Bolero：rolloff 比 0.81；Atlantis Bound - It Was My Fault For Waiting：rolloff 比 0.67 |
| 电话带（有效带宽 <8 kHz） | 3/10 | 全带带宽 | Atlantis Bound - It Was My Fault For Waiting：有效带宽 6031 Hz；Hop Along - Sister Cities：有效带宽 6109 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7273 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2492 Hz；Helado Negro - Mitad Del Mundo：有效带宽 1758 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

只适用于单声道 VAE 的往返评估；不能作为立体声能力证据（交付是单声道复制双声道）。 非生成式 codec，只作工程参照，不进生成式排名。

**一句话判词**

EnCodec 32 kHz（mono 交付）：交付就是单声道复制（dual_mono 10/10），side SNR 0.00 dB——没有立体声可言，不存在「立体声好坏」的结论。

#### EnCodec 32 kHz（逐声道，诊断）（32k / codec baseline (diagnostic) / per-channel, not a delivery path）

> 相位保真：逐样本 0.83、包络 0.95、幅度谱 0.95 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 3.59 dB，档内第二低
- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 8/10 | ≥2 kHz（逐首最低带见明细） | ANiMAL - Rockshow：最低带 2000-4000 比值 0.494，4–8k 0.662；Alexander Ross - Goodbye Bolero：最低带 2000-4000 比值 0.637，4–8k 0.965；Alexander Ross - Velvet Curtain：最低带 2000-4000 比值 0.575，4–8k 0.714；Auctioneer - Our Future Faces：最低带 2000-4000 比值 0.694，4–8k 0.715；Celestial Shore - Die For Us：最低带 2000-4000 比值 0.368，4–8k 0.393；Faces On Film - Waiting For Ga：最低带 4000-8000 比值 0.318，4–8k 0.318；Helado Negro - Mitad Del Mundo：最低带 2000-4000 比值 0.447，4–8k 0.644；Invisible Familiars - Disturbing Wildlife：最低带 2000-4000 比值 0.814，4–8k 0.945 |
| 相对带宽损失 | 2/10 | rolloff999 | Alexander Ross - Goodbye Bolero：rolloff 比 0.90；Atlantis Bound - It Was My Fault For Waiting：rolloff 比 0.75 |
| 电话带（有效带宽 <8 kHz） | 3/10 | 全带带宽 | Atlantis Bound - It Was My Fault For Waiting：有效带宽 6703 Hz；Hop Along - Sister Cities：有效带宽 6641 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7211 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2492 Hz；Helado Negro - Mitad Del Mundo：有效带宽 1750 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

单声道/下混场景可用；不能作为立体声 latent 参照（≥2 kHz 的声道关系被破坏）。 非生成式 codec，只作工程参照，不进生成式排名。 4–8k IPD 只有 5/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 5 首。

**一句话判词**

EnCodec 32 kHz（逐声道，诊断）：4–8k 相干比 0.71、IPD 16.3°（5/10 有效）、8/10 首触发——它把 ≥2 kHz 的左右关系弄丢了，而 mel-L1 3.59 dB 仍接近参考：坏的是相位，不是频谱。

### 44.1k 档

#### SAO 1.0 VAE（44.1k / generative VAE / joint stereo (1 encode/track)）

> 相位保真：逐样本 0.84、包络 0.98、幅度谱 0.97 → 波形指标可用。

**它做对了什么**

- 4–8k 相干比中位 1.00（≥0.95：未脱钩）
- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 相对带宽损失 | 1/10 | rolloff999 | Alexander Ross - Goodbye Bolero：rolloff 比 0.90 |
| 近双单声道（绝对判据） | 1/10 | 全带 | Invisible Familiars - Disturbing Wildlife：side SNR 6.78 dB，mid-side gap 4.64 dB |
| 电话带（有效带宽 <8 kHz） | 4/10 | 全带带宽 | Alexander Ross - Velvet Curtain：有效带宽 7849 Hz；Atlantis Bound - It Was My Fault For Waiting：有效带宽 7870 Hz；Hop Along - Sister Cities：有效带宽 6072 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7860 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2498 Hz；Helado Negro - Mitad Del Mundo：有效带宽 2186 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

可作为同档立体声参照；但 n=10、无人评，不外推到其他素材或码率。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

SAO 1.0 VAE：相干比 1.00、side 能量 +0.34 dB、IPD 8.3°（7/10 有效）——参考的左右关系基本保住，主要问题在 mel-L1 2.98 dB 的频谱细节。

#### SA3 SAME codec（44.1k / generative VAE / joint stereo (1 encode/track)）

> 相位保真：逐样本 0.96、包络 1.00、幅度谱 0.97 → 波形指标可用。

**它做对了什么**

- 4–8k 相干比中位 0.98（≥0.95：未脱钩）
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 0.97，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 1/10 | ≥2 kHz（逐首最低带见明细） | Helado Negro - Mitad Del Mundo：最低带 4000-8000 比值 0.795，4–8k 0.795 |
| 近双单声道（绝对判据） | 2/10 | 全带 | Auctioneer - Our Future Faces：side SNR 1.67 dB，mid-side gap 8.05 dB；Invisible Familiars - Disturbing Wildlife：side SNR 10.47 dB，mid-side gap 7.85 dB |
| 电话带（有效带宽 <8 kHz） | 3/10 | 全带带宽 | Alexander Ross - Velvet Curtain：有效带宽 7601 Hz；Hop Along - Sister Cities：有效带宽 6815 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7784 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2487 Hz；Helado Negro - Mitad Del Mundo：有效带宽 2304 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

整体声道关系可作参照，但部分片段在 ≥2 kHz 脱钩（见毛病清单）；不能外推到其他素材或码率。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

SA3 SAME codec：相干比中位 0.98、side 能量 -0.06 dB；大部分片段保住了左右关系，但 1/10 首在 ≥2 kHz 脱钩（逐首见毛病清单）。

#### DAC 44.1 kHz（44.1k / codec baseline / mono codec, per-channel delivery）

> 相位保真：逐样本 0.96、包络 0.99、幅度谱 0.98 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 2.14 dB，是 44.1k 档 5 个产品里最低
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 0.95，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 9/10 | ≥2 kHz（逐首最低带见明细） | ANiMAL - Rockshow：最低带 4000-8000 比值 0.526，4–8k 0.526；Alexander Ross - Goodbye Bolero：最低带 4000-8000 比值 0.594，4–8k 0.594；Alexander Ross - Velvet Curtain：最低带 8000-14000 比值 0.371，4–8k 0.450；Atlantis Bound - It Was My Fault For Waiting：最低带 2000-4000 比值 0.484，4–8k 0.646；Auctioneer - Our Future Faces：最低带 8000-14000 比值 0.520，4–8k 0.580；Celestial Shore - Die For Us：最低带 8000-14000 比值 0.208，4–8k 0.233；Faces On Film - Waiting For Ga：最低带 8000-14000 比值 0.473，4–8k 0.542；Helado Negro - Mitad Del Mundo：最低带 4000-8000 比值 0.344，4–8k 0.344；Invisible Familiars - Disturbing Wildlife：最低带 8000-14000 比值 0.773，4–8k 0.827 |
| 电话带（有效带宽 <8 kHz） | 2/10 | 全带带宽 | Hop Along - Sister Cities：有效带宽 6460 Hz；Invisible Familiars - Disturbing Wildlife：有效带宽 7343 Hz |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 2498 Hz；Helado Negro - Mitad Del Mundo：有效带宽 2412 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

单声道/下混场景可用；不能作为立体声 latent 参照（≥2 kHz 的声道关系被破坏）。 非生成式 codec，只作工程参照，不进生成式排名。 4–8k IPD 只有 3/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 3 首。

**一句话判词**

DAC 44.1 kHz：4–8k 相干比 0.54、IPD 8.7°（3/10 有效）、9/10 首触发——它把 ≥2 kHz 的左右关系弄丢了，而 mel-L1 2.14 dB 仍接近参考：坏的是相位，不是频谱。

#### AAC-LC 128 kbps（44.1k / engineering codec / joint stereo (M/S coding)）

> 相位保真：逐样本 1.00、包络 1.00、幅度谱 0.93 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 2.48 dB，档内第二低
- 4–8k 相干比中位 0.95（≥0.95：未脱钩）
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 0.99，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 3/10 | ≥2 kHz（逐首最低带见明细） | Auctioneer - Our Future Faces：最低带 8000-14000 比值 0.777，4–8k 0.975；Celestial Shore - Die For Us：最低带 8000-14000 比值 0.686，4–8k 0.890；Helado Negro - Mitad Del Mundo：最低带 4000-8000 比值 0.642，4–8k 0.642 |
| 近双单声道（绝对判据） | 1/10 | 全带 | Invisible Familiars - Disturbing Wildlife：side SNR 13.03 dB，mid-side gap 19.53 dB |
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 3887 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

整体声道关系可作参照，但部分片段在 ≥2 kHz 脱钩（见毛病清单）；不能外推到其他素材或码率。 非生成式 codec，只作工程参照，不进生成式排名。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

AAC-LC 128 kbps：相干比中位 0.95、side 能量 -0.05 dB；大部分片段保住了左右关系，但 3/10 首在 ≥2 kHz 脱钩（逐首见毛病清单）。

#### MP3 128 kbps（44.1k / engineering codec / joint stereo）

> 相位保真：逐样本 1.00、包络 1.00、幅度谱 0.92 → 波形指标可用。

**它做对了什么**

- side SNR 中位 17.43 dB，档内最高
- 4–8k 相干比中位 0.99（≥0.95：未脱钩）
- 4–8k IPD MAE 中位 2.2°（7/10 首有效），档内最低
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 1.00，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 近双单声道（绝对判据） | 1/10 | 全带 | Invisible Familiars - Disturbing Wildlife：side SNR 15.88 dB，mid-side gap 9.66 dB |
| 窄带（有效带宽 <4 kHz） | 2/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 3887 Hz；Helado Negro - Mitad Del Mundo：有效带宽 2315 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

可作为同档立体声参照；但 n=10、无人评，不外推到其他素材或码率。 非生成式 codec，只作工程参照，不进生成式排名。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

MP3 128 kbps：相干比 0.99、side 能量 -0.42 dB、IPD 2.2°（7/10 有效）——参考的左右关系基本保住，主要问题在 mel-L1 3.24 dB 的频谱细节。

### 48k 档

#### Encodec 48 kHz（48k / codec baseline / joint stereo (1 encode/track)）

> 相位保真：逐样本 0.96、包络 0.99、幅度谱 0.95 → 波形指标可用。

**它做对了什么**

- 4–8k 相干比中位 1.17（≥0.95：未脱钩）
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 0.95，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 立体声收窄（side 能量下降） | 5/10 | 全带 side 分量 | ANiMAL - Rockshow：side -1.55 dB，side 相关 0.82；Auctioneer - Our Future Faces：side -3.27 dB，side 相关 0.57；Faces On Film - Waiting For Ga：side -3.35 dB，side 相关 0.76；Hop Along - Sister Cities：side -1.15 dB，side 相关 0.87；Invisible Familiars - Disturbing Wildlife：side -1.54 dB，side 相关 0.81 |
| 近双单声道（绝对判据） | 2/10 | 全带 | Auctioneer - Our Future Faces：side SNR 1.52 dB，mid-side gap 9.17 dB；Invisible Familiars - Disturbing Wildlife：side SNR 3.92 dB，mid-side gap 13.78 dB |
| 电话带（有效带宽 <8 kHz） | 1/10 | 全带带宽 | Alexander Ross - Velvet Curtain：有效带宽 7758 Hz |
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 3891 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

相位与相干性可作参照；side 能量与立体声宽度不能当保真上界。 非生成式 codec，只作工程参照，不进生成式排名。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

Encodec 48 kHz：相干比 1.17 说明左右没脱钩，但 side 能量 -0.94 dB——立体声像被压窄，不是左右分离。

#### Opus 128 kbps（48k / engineering codec (reference baseline) / joint stereo (1 encode/track)）

> 相位保真：逐样本 1.00、包络 1.00、幅度谱 0.96 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 1.55 dB，是 48k 档 4 个产品里最低
- side SNR 中位 15.76 dB，档内最高
- 4–8k 相干比中位 1.00（≥0.95：未脱钩）
- 4–8k IPD MAE 中位 2.3°（7/10 首有效），档内最低
- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 近双单声道（绝对判据） | 2/10 | 全带 | Auctioneer - Our Future Faces：side SNR 3.33 dB，mid-side gap 21.01 dB；Invisible Familiars - Disturbing Wildlife：side SNR 4.42 dB，mid-side gap 21.92 dB |
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Faces On Film - Waiting For Ga：有效带宽 3879 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

可作为同档立体声参照；但 n=10、无人评，不外推到其他素材或码率。 非生成式 codec，只作工程参照，不进生成式排名。 它是**人类工程 codec 的上界参照**（128 kbps 立体声在成熟编码器下能做到什么），用来校准这套指标在已知良好对象上的读数；**不是生成模型该达到的目标**，因为生成模型的输入是自己 VAE 的 latent，不是原始波形。 4–8k IPD 只有 7/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 7 首。

**一句话判词**

Opus 128 kbps：相干比 1.00、side 能量 +0.00 dB、IPD 2.3°（7/10 有效）——参考的左右关系基本保住，主要问题在 mel-L1 1.55 dB 的频谱细节。

#### HunyuanVideo-Foley DAC-VAE（交付口径）（48k / generative VAE / mono VAE → dual mono delivery）

> 相位保真：逐样本 0.92、包络 0.98、幅度谱 0.94 → 波形指标可用。

**它做对了什么**

- 10 首无削波 / 断音 / 工频 / DC 偏移

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 无双声道（模型单声道，交付时复制双声道） | 10/10 | 全带 | ANiMAL - Rockshow：side SNR 0.00 dB；Alexander Ross - Goodbye Bolero：side SNR 0.00 dB；Alexander Ross - Velvet Curtain：side SNR 0.00 dB；Atlantis Bound - It Was My Fault For Waiting：side SNR 0.00 dB；Auctioneer - Our Future Faces：side SNR 0.00 dB；Celestial Shore - Die For Us：side SNR 0.00 dB；Faces On Film - Waiting For Ga：side SNR 0.00 dB；Helado Negro - Mitad Del Mundo：side SNR 0.00 dB；Hop Along - Sister Cities：side SNR 0.00 dB；Invisible Familiars - Disturbing Wildlife：side SNR 0.00 dB |
| 相对带宽损失 | 2/10 | rolloff999 | Alexander Ross - Goodbye Bolero：rolloff 比 0.86；Atlantis Bound - It Was My Fault For Waiting：rolloff 比 0.85 |
| 窄带（有效带宽 <4 kHz） | 1/10 | 全带带宽 | Helado Negro - Mitad Del Mundo：有效带宽 2227 Hz |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

只适用于单声道 VAE 的往返评估；不能作为立体声能力证据（交付是单声道复制双声道）。

**一句话判词**

HunyuanVideo-Foley DAC-VAE（交付口径）：交付就是单声道复制（dual_mono 10/10），side SNR 0.00 dB——没有立体声可言，不存在「立体声好坏」的结论。

#### Hunyuan DAC-VAE（逐声道，诊断）（48k / generative VAE (diagnostic) / per-channel, not a delivery path）

> 相位保真：逐样本 0.99、包络 1.00、幅度谱 0.94 → 波形指标可用。

**它做对了什么**

- mel-L1 中位 2.97 dB，档内第二低
- 10 首无削波 / 断音 / 工频 / DC 偏移
- rolloff999 相对比中位 0.96，没有相对带宽损失

**毛病清单**

| 缺陷 | 触发 | 频段/位置 | 具体条目（曲目：数值） |
|---|---|---|---|
| 中高频脱钩（相干性下降） | 8/10 | ≥2 kHz（逐首最低带见明细） | ANiMAL - Rockshow：最低带 4000-8000 比值 0.818，4–8k 0.818；Alexander Ross - Goodbye Bolero：最低带 4000-8000 比值 0.771，4–8k 0.771；Alexander Ross - Velvet Curtain：最低带 4000-8000 比值 0.762，4–8k 0.762；Atlantis Bound - It Was My Fault For Waiting：最低带 2000-4000 比值 0.729，4–8k 0.927；Auctioneer - Our Future Faces：最低带 4000-8000 比值 0.802，4–8k 0.802；Celestial Shore - Die For Us：最低带 4000-8000 比值 0.466，4–8k 0.466；Faces On Film - Waiting For Ga：最低带 4000-8000 比值 0.701，4–8k 0.701；Helado Negro - Mitad Del Mundo：最低带 2000-4000 比值 0.774，4–8k 0.883 |
| 近双单声道（绝对判据） | 1/10 | 全带 | Invisible Familiars - Disturbing Wildlife：side SNR 8.39 dB，mid-side gap 12.83 dB |

> 脱钩 / 收窄 / 带宽损失是**参考相对**判据；电话带 / 窄带 / 近双单声道是**绝对**判据（文件自身属性，可能继承源素材的带宽或声像）。

**适用与不适用**

单声道/下混场景可用；不能作为立体声 latent 参照（≥2 kHz 的声道关系被破坏）。 4–8k IPD 只有 6/10 首有效（其余参考相干 <0.5），高频相位结论只覆盖这 6 首。

**一句话判词**

Hunyuan DAC-VAE（逐声道，诊断）：4–8k 相干比 0.80、IPD 7.3°（6/10 有效）、8/10 首触发——它把 ≥2 kHz 的左右关系弄丢了，而 mel-L1 2.97 dB 仍接近参考：坏的是相位，不是频谱。

## 5 三种缺陷模式（同一批 10 首）

三者是**不同**的缺陷，不能用「立体声差」一个词糊过去：

| 模式 | 机制 | 参考相对判据 | 本轮样本 |
|---|---|---|---|
| 模式 | 机制 | 参考相对判据 | 本轮样本 |
|---|---|---|---|
| 脱钩 | 左右声道各走各的，中高频相干性掉、相位失稳 | `stereo_decorrelated`：≥2 kHz 任一频段 `相干(rec)/相干(ref) < 0.82`（参考相干 ≥0.3，8–14 kHz 用 0.5）；IPD σ 比 >5.0 辅助 | H3 AudioVAE 9/10 塌陷、side 中位 +0.52 dB；EnCodec 32 kHz（逐声道，诊断） 8/10 塌陷、side 中位 +1.49 dB；DAC 44.1 kHz 9/10 塌陷、side 中位 +0.43 dB；Hunyuan DAC-VAE（逐声道，诊断） 8/10 塌陷、side 中位 +0.05 dB |
| 收窄 | 左右还在，但差分量（side）被压小，立体声像变窄 | `side_energy_ratio_db`（side 能量 rec/ref；该量与素材立体声含量的相关 +0.04，gap 的是 -0.74）+ side 相关保持 | Encodec 48 kHz 0/10 塌陷、side 中位 -0.94 dB |
| 无双声道 | 模型单声道进单声道出，交付时复制成双声道 | `dual_mono` 绝对判据 + side SNR = 0 + side 能量比不可算 | WavTokenizer 40 Hz（mono 交付） 0/10 塌陷、dual_mono 10/10；EnCodec 32 kHz（mono 交付） 0/10 塌陷、dual_mono 10/10；HunyuanVideo-Foley DAC-VAE（交付口径） 0/10 塌陷、dual_mono 10/10 |
| 未见明显缺陷 | 重建保住参考的声道间关系 | 上述判据均未触发 | SAO 1.0 VAE 0/10 塌陷、side 中位 +0.34 dB；Opus 128 kbps 0/10 塌陷、side 中位 +0.00 dB；MP3 128 kbps 0/10 塌陷、side 中位 -0.42 dB |

要点：**脱钩与收窄方向相反**（前者相干比 <1、side 能量不降；后者相干比 ≈1、side 能量下降）。无参考的 Demo 评测算不出前两行的比值，这不是漏报（methodology §7.7）。

**结构 vs 触发**：

| 立体声结构 | 本轮样本 | 脱钩触发 |
|---|---|---|
| 联合立体声（1 encode/track） | SAO 1.0 VAE、SA3 SAME codec、Encodec 48 kHz、Opus 128 kbps、AAC-LC 128 kbps、MP3 128 kbps | 0/10、1/10、0/10、0/10、3/10、0/10 |
| 逐声道（2 encodes/track） | H3 AudioVAE、WavTokenizer 40 Hz（逐声道，诊断）、EnCodec 32 kHz（逐声道，诊断）、DAC 44.1 kHz、Hunyuan DAC-VAE（逐声道，诊断） | 9/10、9/10、8/10、9/10、8/10 |
| 单声道交付 | HunyuanVideo-Foley DAC-VAE（交付口径） | dual_mono 10/10 |

在这 12 个产品口径（6 个模型，Hunyuan 占交付/诊断两行）× 同样 10 条上，**触发数与「是否联合立体声」完全对齐**：联合立体的三家 0–1/10，逐声道的三家 8–9/10。样本小、素材同源，这是机制证据，不是普适定律。

## 6 档内分辨区间（哪一档、哪个指标能分开）

| 档 | 比较 | 可比性 | 指标 | n | A 中位（共同有效） | B 中位（共同有效） | Δ | 逐首同向 | 配对符号检验 p | 分布重叠 |
|---|---|---|---|---|---|---|---|---|---|---|
| 24k | WavTokenizer 40 Hz（mono 交付） vs WavTokenizer 40 Hz（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 5.27 | 4.79 | +0.48 | 10/10 | 0.002 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（mono 交付） | 基线参照 | mel_db | 10 | 2.24 | 4.39 | -2.15 | 10/10 | 0.002 | **否** |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（mono 交付） | 基线参照 | side_snr_db | 10 | 4.91 | 0.00 | +4.91 | 9/10 | 0.021 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（mono 交付） | 基线参照 | gap_db | 10 | 3.97 | 5.21 | -1.23 | 6/10 | 0.754 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（mono 交付） | 基线参照 | coh_ratio_4_8k | 9 | 0.67 | 1.16 | -0.49 | 9/9 | 0.004 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（mono 交付） | 基线参照 | ipd_mae_4_8k | 6 | 26.41 | 4.78 | +21.62 | 6/6 | 0.031 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 2.24 | 3.59 | -1.35 | 10/10 | 0.002 | **否** |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 4.91 | 0.91 | +3.99 | 10/10 | 0.002 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 3.97 | 4.67 | -0.69 | 9/10 | 0.021 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 0.67 | 0.71 | -0.04 | 6/9 | 0.508 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 5 | 20.71 | 16.25 | +4.46 | 3/5 | 1.000 | 是 |
| 32k | H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | side_energy_ratio_db | 10 | 0.52 | 1.49 | -0.97 | 8/10 | 0.109 | 是 |
| 32k | EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 4.39 | 3.59 | +0.80 | 10/10 | 0.002 | 是 |
| 32k | EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 0.00 | 0.91 | -0.91 | 6/10 | 0.754 | 是 |
| 32k | EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 5.21 | 4.67 | +0.54 | 5/10 | 1.000 | 是 |
| 32k | EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 1.16 | 0.71 | +0.45 | 9/9 | 0.004 | 是 |
| 32k | EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 5 | 4.58 | 16.25 | -11.67 | 5/5 | 0.062 | **否** |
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
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | mel_db | 10 | 2.98 | 2.48 | +0.50 | 9/10 | 0.021 | 是 |
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | side_snr_db | 10 | 4.10 | 14.79 | -10.69 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | gap_db | 10 | 1.68 | 6.81 | -5.14 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 1.00 | 0.95 | +0.04 | 7/9 | 0.180 | 是 |
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 8.33 | 2.85 | +5.47 | 6/7 | 0.125 | 是 |
| 44.1k | SAO 1.0 VAE vs AAC-LC 128 kbps | 基线参照 | side_energy_ratio_db | 10 | 0.34 | -0.05 | +0.39 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | mel_db | 10 | 2.98 | 3.24 | -0.26 | 8/10 | 0.109 | 是 |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | side_snr_db | 10 | 4.10 | 17.43 | -13.33 | 10/10 | 0.002 | **否** |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | gap_db | 10 | 1.68 | 5.43 | -3.75 | 10/10 | 0.002 | 是 |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 1.00 | 0.99 | +0.00 | 4/9 | 1.000 | 是 |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 8.33 | 2.21 | +6.11 | 7/7 | 0.016 | **否** |
| 44.1k | SAO 1.0 VAE vs MP3 128 kbps | 基线参照 | side_energy_ratio_db | 10 | 0.34 | -0.42 | +0.76 | 10/10 | 0.002 | **否** |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | mel_db | 10 | 2.69 | 2.14 | +0.55 | 10/10 | 0.002 | **否** |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | side_snr_db | 10 | 6.79 | 5.89 | +0.90 | 8/10 | 0.109 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | gap_db | 10 | 4.89 | 5.66 | -0.76 | 9/10 | 0.021 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | coh_ratio_4_8k | 9 | 0.98 | 0.54 | +0.44 | 9/9 | 0.004 | 是 |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | ipd_mae_4_8k | 3 | 3.37 | 8.66 | -5.29 | 3/3 | 0.250 | **否** |
| 44.1k | SA3 SAME codec vs DAC 44.1 kHz | 基线参照 | side_energy_ratio_db | 10 | -0.06 | 0.43 | -0.49 | 10/10 | 0.002 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | mel_db | 10 | 2.69 | 2.48 | +0.21 | 7/10 | 0.344 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | side_snr_db | 10 | 6.79 | 14.79 | -8.01 | 10/10 | 0.002 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | gap_db | 10 | 4.89 | 6.81 | -1.92 | 10/10 | 0.002 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 0.98 | 0.95 | +0.03 | 7/9 | 0.180 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 6.41 | 2.85 | +3.55 | 6/7 | 0.125 | 是 |
| 44.1k | SA3 SAME codec vs AAC-LC 128 kbps | 基线参照 | side_energy_ratio_db | 10 | -0.06 | -0.05 | -0.01 | 5/10 | 1.000 | 是 |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | mel_db | 10 | 2.69 | 3.24 | -0.55 | 9/10 | 0.021 | 是 |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | side_snr_db | 10 | 6.79 | 17.43 | -10.65 | 10/10 | 0.002 | 是 |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | gap_db | 10 | 4.89 | 5.43 | -0.54 | 7/10 | 0.344 | 是 |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 0.98 | 0.99 | -0.01 | 6/9 | 0.508 | 是 |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 6.41 | 2.21 | +4.19 | 7/7 | 0.016 | **否** |
| 44.1k | SA3 SAME codec vs MP3 128 kbps | 基线参照 | side_energy_ratio_db | 10 | -0.06 | -0.42 | +0.36 | 9/10 | 0.021 | 是 |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | mel_db | 10 | 2.14 | 2.48 | -0.33 | 9/10 | 0.021 | 是 |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | side_snr_db | 10 | 5.89 | 14.79 | -8.90 | 10/10 | 0.002 | 是 |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | gap_db | 10 | 5.66 | 6.81 | -1.16 | 7/10 | 0.344 | 是 |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 0.54 | 0.95 | -0.41 | 9/9 | 0.004 | 是 |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | ipd_mae_4_8k | 3 | 8.66 | 2.91 | +5.75 | 3/3 | 0.250 | **否** |
| 44.1k | DAC 44.1 kHz vs AAC-LC 128 kbps | 基线参照 | side_energy_ratio_db | 10 | 0.43 | -0.05 | +0.48 | 10/10 | 0.002 | 是 |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | mel_db | 10 | 2.14 | 3.24 | -1.10 | 9/10 | 0.021 | 是 |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | side_snr_db | 10 | 5.89 | 17.43 | -11.54 | 10/10 | 0.002 | 是 |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | gap_db | 10 | 5.66 | 5.43 | +0.23 | 8/10 | 0.109 | 是 |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 0.54 | 0.99 | -0.45 | 9/9 | 0.004 | **否** |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | ipd_mae_4_8k | 3 | 8.66 | 1.43 | +7.22 | 3/3 | 0.250 | **否** |
| 44.1k | DAC 44.1 kHz vs MP3 128 kbps | 基线参照 | side_energy_ratio_db | 10 | 0.43 | -0.42 | +0.84 | 10/10 | 0.002 | **否** |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | mel_db | 10 | 2.48 | 3.24 | -0.77 | 10/10 | 0.002 | 是 |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | side_snr_db | 10 | 14.79 | 17.43 | -2.64 | 9/10 | 0.021 | 是 |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | gap_db | 10 | 6.81 | 5.43 | +1.39 | 10/10 | 0.002 | 是 |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 0.95 | 0.99 | -0.04 | 8/9 | 0.039 | 是 |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 2.85 | 2.21 | +0.64 | 7/7 | 0.016 | 是 |
| 44.1k | AAC-LC 128 kbps vs MP3 128 kbps | 基线参照 | side_energy_ratio_db | 10 | -0.05 | -0.42 | +0.37 | 10/10 | 0.002 | **否** |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | mel_db | 10 | 3.04 | 1.55 | +1.49 | 10/10 | 0.002 | **否** |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | side_snr_db | 10 | 7.00 | 15.76 | -8.77 | 10/10 | 0.002 | 是 |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | gap_db | 10 | 5.73 | 7.63 | -1.90 | 8/10 | 0.109 | 是 |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | coh_ratio_4_8k | 9 | 1.17 | 1.00 | +0.16 | 8/9 | 0.039 | 是 |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | ipd_mae_4_8k | 7 | 4.82 | 2.29 | +2.52 | 6/7 | 0.125 | 是 |
| 48k | Encodec 48 kHz vs Opus 128 kbps | 基线参照 | side_energy_ratio_db | 10 | -0.94 | 0.00 | -0.95 | 10/10 | 0.002 | 是 |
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
| 48k | Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | mel_db | 10 | 1.55 | 3.80 | -2.25 | 10/10 | 0.002 | **否** |
| 48k | Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | side_snr_db | 10 | 15.76 | 0.00 | +15.76 | 10/10 | 0.002 | **否** |
| 48k | Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | gap_db | 10 | 7.63 | 17.13 | -9.50 | 7/10 | 0.344 | 是 |
| 48k | Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | coh_ratio_4_8k | 9 | 1.00 | 1.18 | -0.17 | 9/9 | 0.004 | 是 |
| 48k | Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径） | 基线参照 | ipd_mae_4_8k | 7 | 2.29 | 5.11 | -2.82 | 7/7 | 0.016 | 是 |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 1.55 | 2.97 | -1.42 | 10/10 | 0.002 | **否** |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 15.76 | 11.79 | +3.97 | 7/10 | 0.344 | 是 |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 7.63 | 4.52 | +3.11 | 9/10 | 0.021 | 是 |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 1.00 | 0.80 | +0.20 | 9/9 | 0.004 | **否** |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 6 | 2.19 | 7.35 | -5.16 | 6/6 | 0.031 | **否** |
| 48k | Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_energy_ratio_db | 10 | 0.00 | 0.05 | -0.05 | 8/10 | 0.109 | 是 |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | mel_db | 10 | 3.80 | 2.97 | +0.83 | 10/10 | 0.002 | 是 |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | side_snr_db | 10 | 0.00 | 11.79 | -11.79 | 10/10 | 0.002 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | gap_db | 10 | 17.13 | 4.52 | +12.62 | 10/10 | 0.002 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | coh_ratio_4_8k | 9 | 1.18 | 0.80 | +0.37 | 9/9 | 0.004 | **否** |
| 48k | HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断） | 含诊断路径 | ipd_mae_4_8k | 6 | 5.05 | 7.35 | -2.29 | 6/6 | 0.031 | 是 |

这是**配对设计**（同一批 10 首），所以用逐首符号检验而不是两样本区间重叠：10/10 同向 p≈0.002、9/10 p≈0.021、8/10 p≈0.11。中位差在共同有效首上算，与主表全有效中位可能不同。**p 只说明方向稳定，不说明差异大小**——Δ 很小时仍可能听不出来。32 kHz 档只有 H3，**无档内分辨**。

自动判定（同一档、同一对产品；p<0.05 记为配对可分辨）：

- 24k · WavTokenizer 40 Hz（mono 交付） vs WavTokenizer 40 Hz（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db
- 32k · H3 AudioVAE vs EnCodec 32 kHz（mono 交付）（基线参照）：配对可分辨：mel_db、side_snr_db、coh_ratio_4_8k、ipd_mae_4_8k；配对不可分辨：gap_db
- 32k · H3 AudioVAE vs EnCodec 32 kHz（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db、side_snr_db、gap_db；配对不可分辨：coh_ratio_4_8k、ipd_mae_4_8k、side_energy_ratio_db
- 32k · EnCodec 32 kHz（mono 交付） vs EnCodec 32 kHz（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db、coh_ratio_4_8k；配对不可分辨：side_snr_db、gap_db、ipd_mae_4_8k
- 44.1k · SAO 1.0 VAE vs SA3 SAME codec（生成式间（可排序））：配对可分辨：side_snr_db、gap_db、side_energy_ratio_db；配对不可分辨：mel_db、coh_ratio_4_8k、ipd_mae_4_8k
- 44.1k · SAO 1.0 VAE vs DAC 44.1 kHz（基线参照）：配对可分辨：mel_db、gap_db、coh_ratio_4_8k；配对不可分辨：side_snr_db、ipd_mae_4_8k、side_energy_ratio_db
- 44.1k · SAO 1.0 VAE vs AAC-LC 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、gap_db、side_energy_ratio_db；配对不可分辨：coh_ratio_4_8k、ipd_mae_4_8k
- 44.1k · SAO 1.0 VAE vs MP3 128 kbps（基线参照）：配对可分辨：side_snr_db、gap_db、ipd_mae_4_8k、side_energy_ratio_db；配对不可分辨：mel_db、coh_ratio_4_8k
- 44.1k · SA3 SAME codec vs DAC 44.1 kHz（基线参照）：配对可分辨：mel_db、gap_db、coh_ratio_4_8k、side_energy_ratio_db；配对不可分辨：side_snr_db、ipd_mae_4_8k
- 44.1k · SA3 SAME codec vs AAC-LC 128 kbps（基线参照）：配对可分辨：side_snr_db、gap_db；配对不可分辨：mel_db、coh_ratio_4_8k、ipd_mae_4_8k、side_energy_ratio_db
- 44.1k · SA3 SAME codec vs MP3 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、ipd_mae_4_8k、side_energy_ratio_db；配对不可分辨：gap_db、coh_ratio_4_8k
- 44.1k · DAC 44.1 kHz vs AAC-LC 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、coh_ratio_4_8k、side_energy_ratio_db；配对不可分辨：gap_db、ipd_mae_4_8k
- 44.1k · DAC 44.1 kHz vs MP3 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、coh_ratio_4_8k、side_energy_ratio_db；配对不可分辨：gap_db、ipd_mae_4_8k
- 44.1k · AAC-LC 128 kbps vs MP3 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、gap_db、coh_ratio_4_8k、ipd_mae_4_8k、side_energy_ratio_db
- 48k · Encodec 48 kHz vs Opus 128 kbps（基线参照）：配对可分辨：mel_db、side_snr_db、coh_ratio_4_8k、side_energy_ratio_db；配对不可分辨：gap_db、ipd_mae_4_8k
- 48k · Encodec 48 kHz vs HunyuanVideo-Foley DAC-VAE（交付口径）（基线参照）：配对可分辨：mel_db、side_snr_db、gap_db、coh_ratio_4_8k；配对不可分辨：ipd_mae_4_8k
- 48k · Encodec 48 kHz vs Hunyuan DAC-VAE（逐声道，诊断）（含诊断路径）：配对可分辨：side_snr_db、coh_ratio_4_8k、ipd_mae_4_8k、side_energy_ratio_db；配对不可分辨：mel_db、gap_db
- 48k · Opus 128 kbps vs HunyuanVideo-Foley DAC-VAE（交付口径）（基线参照）：配对可分辨：mel_db、side_snr_db、coh_ratio_4_8k、ipd_mae_4_8k；配对不可分辨：gap_db
- 48k · Opus 128 kbps vs Hunyuan DAC-VAE（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db、gap_db、coh_ratio_4_8k、ipd_mae_4_8k；配对不可分辨：side_snr_db、side_energy_ratio_db
- 48k · HunyuanVideo-Foley DAC-VAE（交付口径） vs Hunyuan DAC-VAE（逐声道，诊断）（含诊断路径）：配对可分辨：mel_db、side_snr_db、gap_db、coh_ratio_4_8k、ipd_mae_4_8k

**DAC 44.1 kHz（新增基线，结构从权重取证）**：`encoder.conv1.weight [64, 1, 7]`、`decoder.conv2.weight [1, 96, 7]` → **单声道 codec**，76.62 M 参数，latent 1024d × 86.1 Hz（9×1024 RVQ，7.75 kbps/声道），重建 SNR 中位 10.55 dB。交付按逐声道。

## 7 下一批编码器（候选优先级见 `docs/encoder-candidates-2026-12-09.md`）

本轮覆盖 7 个产品口径。下一批按「能回答什么问题」排序，先跑本地可跑的成熟 codec 与 WavTokenizer / EnCodec 32k，需要 Colab 的单独列表等批。候选表列出了每个候选的体积、显存、缺什么模块、以及跑了能回答什么问题。

## 附录 A 逐首明细（分数只在 JSON 里，本表不列）

### H3 AudioVAE（32k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.43 | 0.59 | 6.78 | 0.711 | 0.733 | 32.1° | +1.73 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.32 | 6.03 | 4.08 | 0.934 | 0.674 | 40.0° | +0.14 | bandwidth_loss, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.31 | 8.42 | 2.57 | 0.892 | 0.449 | 40.0° | -0.04 | stereo_decorrelated, telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.15 | 5.77 | 3.87 | 0.723 | 1.066 | n/a | +0.39 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 2.33 | -3.07 | 9.76 | 0.854 | 0.789 | 20.7° | +3.76 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.32 | 6.51 | 3.32 | 0.293 | 0.207 | n/a | +0.52 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 2.07 | 0.52 | 7.75 | 0.902 | 0.546 | 11.2° | +1.29 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.13 | 10.91 | 3.42 | 0.471 | 0.400 | n/a | +0.31 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.10 | 4.05 | 3.76 | n/a | n/a | n/a | +0.52 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.17 | 3.38 | 10.34 | 0.917 | 0.918 | 10.7° | +1.50 | stereo_decorrelated, telephone_band |

### WavTokenizer 40 Hz（mono 交付）（24k，tokenizer baseline (mono delivery)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 4.45 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal |
| Alexander Ross - Goodbye Bolero | 5.34 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal |
| Alexander Ross - Velvet Curtain | 5.20 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 5.95 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, ref_mostly_silent |
| Auctioneer - Our Future Faces | 4.73 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal |
| Celestial Shore - Die For Us | 5.60 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal |
| Faces On Film - Waiting For Ga | 4.77 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal |
| Helado Negro - Mitad Del Mundo | 5.41 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, narrowband, phase_unreliable, rec_below_signal |
| Hop Along - Sister Cities | 5.49 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, telephone_band |
| Invisible Familiars - Disturbing Wildlife | 4.82 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, telephone_band |

### WavTokenizer 40 Hz（逐声道，诊断）（24k，tokenizer baseline (diagnostic)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 4.35 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 5.06 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 4.81 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated, telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 5.05 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 4.69 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Celestial Shore - Die For Us | 5.22 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 4.73 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | bandwidth_limited, low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 4.99 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, narrowband, phase_unreliable, rec_below_signal, stereo_decorrelated |
| Hop Along - Sister Cities | 4.42 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, telephone_band |
| Invisible Familiars - Disturbing Wildlife | 4.78 | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | N/A（相位） | low_correlation, phase_unreliable, rec_below_signal, stereo_decorrelated, telephone_band |

### EnCodec 32 kHz（mono 交付）（32k，codec baseline (mono delivery)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.83 | 0.00 | 4.64 | 1.072 | 1.292 | 4.6° | n/a | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 4.25 | 0.00 | 4.68 | 1.215 | 1.503 | 8.1° | n/a | bandwidth_loss |
| Alexander Ross - Velvet Curtain | 5.80 | 0.00 | 3.12 | 1.046 | 1.161 | 23.4° | n/a | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 5.11 | 0.00 | 5.80 | 2.570 | 2.709 | n/a | n/a | bandwidth_loss_severe, ref_mostly_silent |
| Auctioneer - Our Future Faces | 3.33 | 0.00 | 3.82 | 1.020 | 1.002 | 5.0° | n/a | bandwidth_limited |
| Celestial Shore - Die For Us | 4.54 | 0.00 | 6.09 | 1.565 | 1.085 | 5.8° | n/a | bandwidth_limited |
| Faces On Film - Waiting For Ga | 4.81 | 0.00 | 4.55 | 1.049 | 1.001 | 1.9° | n/a | narrowband |
| Helado Negro - Mitad Del Mundo | 7.81 | 0.00 | 7.89 | 1.888 | 2.098 | n/a | n/a | narrowband |
| Hop Along - Sister Cities | 4.09 | 0.00 | 5.73 | n/a | n/a | n/a | n/a | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 4.11 | 0.00 | 8.77 | 1.003 | 1.015 | 3.4° | n/a | telephone_band |

### EnCodec 32 kHz（逐声道，诊断）（32k，codec baseline (diagnostic)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.55 | -3.58 | 9.14 | 0.494 | 0.662 | 23.4° | +4.29 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 3.60 | 0.58 | 4.98 | 0.637 | 0.965 | 17.0° | +1.64 | bandwidth_loss, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 4.76 | 1.25 | 2.70 | 0.575 | 0.714 | n/a | +1.35 | bandwidth_limited, stereo_decorrelated |
| Atlantis Bound - It Was My Fault For Waiting | 3.59 | 2.52 | 4.36 | 0.983 | 1.273 | n/a | +0.61 | bandwidth_loss_severe, ref_mostly_silent |
| Auctioneer - Our Future Faces | 3.30 | -8.96 | 13.32 | 0.694 | 0.715 | 16.3° | +8.98 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 3.24 | 3.08 | 3.78 | 0.368 | 0.393 | n/a | +0.07 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 3.86 | -6.19 | 11.32 | 0.584 | 0.318 | 12.3° | +6.68 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 5.83 | 5.04 | 3.47 | 0.447 | 0.644 | n/a | +0.36 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.86 | 2.62 | 3.74 | n/a | n/a | n/a | -0.41 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 4.04 | -8.13 | 17.38 | 0.814 | 0.945 | 11.9° | +8.77 | stereo_decorrelated, telephone_band |

### SAO 1.0 VAE（44.1k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.17 | 0.77 | 3.87 | 0.994 | 0.966 | 8.7° | +0.28 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.39 | 4.05 | 0.90 | 0.982 | 0.906 | 11.9° | +0.08 | bandwidth_loss |
| Alexander Ross - Velvet Curtain | 3.62 | 5.38 | 0.01 | 0.980 | 0.977 | 13.6° | +0.48 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 3.07 | 4.15 | 0.97 | 0.970 | 0.984 | n/a | +0.23 | ref_mostly_silent, telephone_band |
| Auctioneer - Our Future Faces | 2.89 | -0.87 | 5.62 | 1.004 | 0.995 | 4.2° | +0.41 | bandwidth_limited |
| Celestial Shore - Die For Us | 3.14 | 5.30 | -0.28 | 0.930 | 1.004 | 8.3° | +0.30 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 2.49 | 1.33 | 4.27 | 1.031 | 0.999 | 2.8° | +0.30 | narrowband |
| Helado Negro - Mitad Del Mundo | 2.72 | 10.54 | -1.67 | 1.215 | 1.123 | n/a | +0.38 | narrowband |
| Hop Along - Sister Cities | 2.84 | 2.59 | 2.38 | n/a | n/a | n/a | +0.44 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.69 | 6.78 | 4.64 | 1.000 | 1.002 | 3.4° | +0.38 | telephone_band |

### SA3 SAME codec（44.1k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.69 | 2.40 | 7.13 | 0.996 | 0.982 | 6.4° | -0.15 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 2.73 | 7.08 | 5.01 | 0.969 | 0.911 | 10.9° | +0.01 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 3.07 | 12.34 | 0.33 | 1.000 | 0.968 | 11.9° | -0.10 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.46 | 6.49 | 4.77 | 0.844 | 0.981 | n/a | -0.01 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 2.59 | 1.67 | 8.05 | 1.004 | 0.996 | 5.0° | -0.92 | bandwidth_limited |
| Celestial Shore - Die For Us | 2.78 | 9.08 | 2.80 | 0.853 | 0.988 | 15.8° | +0.02 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 2.56 | 4.60 | 8.38 | 1.014 | 0.994 | 2.6° | -0.31 | narrowband |
| Helado Negro - Mitad Del Mundo | 2.80 | 15.66 | 3.69 | 0.896 | 0.795 | n/a | -0.02 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.69 | 4.37 | 4.66 | n/a | n/a | n/a | +0.16 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.62 | 10.47 | 7.85 | 1.001 | 1.008 | 3.4° | -0.37 | telephone_band |

### DAC 44.1 kHz（44.1k，codec baseline）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.28 | -0.08 | 10.12 | 0.561 | 0.526 | n/a | +2.40 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.29 | 5.60 | 6.09 | 0.794 | 0.594 | n/a | +0.49 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.33 | 7.12 | 4.55 | 0.741 | 0.450 | n/a | +0.37 | bandwidth_limited, stereo_decorrelated |
| Atlantis Bound - It Was My Fault For Waiting | 2.05 | 7.26 | 4.93 | 0.484 | 0.646 | n/a | +0.16 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 2.21 | -6.96 | 16.06 | 0.665 | 0.580 | 9.8° | +7.46 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.19 | 8.91 | 3.94 | 0.388 | 0.233 | n/a | +0.26 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 1.97 | -2.44 | 13.64 | 0.677 | 0.542 | 8.7° | +3.92 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.04 | 11.31 | 5.22 | 0.421 | 0.344 | n/a | +0.24 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 1.99 | 6.18 | 4.51 | n/a | n/a | n/a | +0.24 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.10 | -3.70 | 18.93 | 0.774 | 0.827 | 8.0° | +5.48 | stereo_decorrelated, telephone_band |

### Encodec 48 kHz（48k，codec baseline）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.09 | 4.76 | 6.39 | 1.064 | 1.285 | 4.8° | -1.55 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.01 | 8.26 | 3.17 | 1.207 | 1.502 | 9.9° | -0.60 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 2.92 | 10.34 | 1.29 | 1.048 | 1.166 | 25.3° | -0.30 | telephone_band |
| Atlantis Bound - It Was My Fault For Waiting | 2.88 | 7.92 | 4.60 | 2.553 | 2.769 | n/a | -0.59 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 2.82 | 1.52 | 9.17 | 1.018 | 1.002 | 3.1° | -3.27 | bandwidth_limited |
| Celestial Shore - Die For Us | 3.15 | 8.27 | 4.26 | 1.576 | 1.081 | 7.5° | -0.73 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 3.06 | 3.53 | 8.73 | 1.036 | 0.999 | 3.4° | -3.35 | narrowband |
| Helado Negro - Mitad Del Mundo | 3.58 | 9.22 | 7.36 | 1.770 | 1.969 | n/a | -0.62 | narrowband |
| Hop Along - Sister Cities | 3.10 | 6.07 | 5.07 | n/a | n/a | n/a | -1.15 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.96 | 3.92 | 13.78 | 1.002 | 1.013 | 4.6° | -1.54 | bandwidth_limited |

### Opus 128 kbps（48k，engineering codec (reference baseline)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 1.69 | 8.60 | 13.27 | 1.014 | 1.035 | 2.3° | -0.22 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 1.33 | 15.04 | 8.06 | 1.005 | 1.008 | 2.1° | +0.03 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 0.95 | 18.47 | 7.20 | 1.001 | 1.000 | 1.7° | +0.02 | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 1.55 | 16.49 | 5.12 | 0.995 | 1.000 | n/a | -0.00 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 1.54 | 3.33 | 21.01 | 1.006 | 1.001 | 4.9° | -0.71 | bandwidth_limited |
| Celestial Shore - Die For Us | 1.58 | 19.47 | 5.00 | 0.994 | 0.997 | 2.3° | +0.01 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 1.50 | 7.71 | 19.36 | 1.006 | 1.000 | 1.5° | -0.22 | narrowband |
| Helado Negro - Mitad Del Mundo | 1.61 | 23.99 | 3.64 | 0.995 | 1.020 | n/a | -0.01 | narrowband |
| Hop Along - Sister Cities | 1.64 | 17.76 | 4.76 | n/a | n/a | n/a | +0.01 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 1.48 | 4.42 | 21.92 | 1.000 | 1.010 | 3.2° | +0.38 | bandwidth_limited |

### AAC-LC 128 kbps（44.1k，engineering codec）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 2.89 | 9.58 | 12.14 | 0.992 | 0.952 | 2.3° | +0.07 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 2.45 | 14.57 | 7.85 | 0.986 | 0.937 | 2.7° | -0.04 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 1.75 | 21.30 | 4.54 | 0.996 | 0.965 | 2.6° | -0.06 | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 2.98 | 14.98 | 5.78 | 0.940 | 0.925 | n/a | -0.12 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 2.41 | 6.96 | 17.13 | 1.000 | 0.975 | 2.9° | +0.31 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.54 | 22.04 | 3.61 | 0.995 | 0.890 | 3.6° | -0.05 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 2.50 | 14.60 | 13.53 | 1.003 | 0.999 | 3.2° | -0.09 | narrowband |
| Helado Negro - Mitad Del Mundo | 2.44 | 25.68 | 5.78 | 0.997 | 0.642 | n/a | -0.03 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.74 | 17.18 | 4.68 | n/a | n/a | n/a | -0.09 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 2.40 | 13.03 | 19.53 | 0.999 | 0.988 | 2.9° | -0.01 | bandwidth_limited |

### MP3 128 kbps（44.1k，engineering codec）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.70 | 11.29 | 10.92 | 0.995 | 0.981 | 2.2° | -0.39 | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.04 | 17.04 | 5.78 | 0.993 | 0.971 | 2.6° | -0.41 | bandwidth_limited |
| Alexander Ross - Velvet Curtain | 2.31 | 22.81 | 0.45 | 0.998 | 0.992 | 2.3° | -0.45 | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 3.84 | 17.95 | 5.08 | 0.950 | 0.911 | n/a | -0.41 | bandwidth_limited, ref_mostly_silent |
| Auctioneer - Our Future Faces | 3.27 | 12.61 | 11.00 | 0.998 | 0.997 | 2.1° | -0.37 | bandwidth_limited |
| Celestial Shore - Die For Us | 3.54 | 22.99 | 0.89 | 0.985 | 0.998 | 2.5° | -0.44 | bandwidth_limited |
| Faces On Film - Waiting For Ga | 3.22 | 15.20 | 9.74 | 0.998 | 1.000 | 1.4° | -0.40 | narrowband |
| Helado Negro - Mitad Del Mundo | 3.18 | 23.73 | 1.64 | 0.964 | 0.963 | n/a | -0.45 | narrowband |
| Hop Along - Sister Cities | 3.90 | 17.83 | 3.50 | n/a | n/a | n/a | -0.42 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 3.01 | 15.88 | 9.66 | 0.999 | 1.000 | 1.3° | -0.45 | bandwidth_limited |

### HunyuanVideo-Foley DAC-VAE（交付口径）（48k，generative VAE）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.88 | 0.00 | 13.43 | 1.072 | 1.298 | 5.1° | n/a | bandwidth_limited |
| Alexander Ross - Goodbye Bolero | 3.72 | 0.00 | 15.18 | 1.213 | 1.508 | 8.8° | n/a | bandwidth_loss |
| Alexander Ross - Velvet Curtain | 3.60 | 0.00 | 16.64 | 1.051 | 1.176 | 24.4° | n/a | bandwidth_limited |
| Atlantis Bound - It Was My Fault For Waiting | 4.76 | 0.00 | 17.57 | 2.578 | 2.786 | n/a | n/a | bandwidth_loss, ref_mostly_silent |
| Auctioneer - Our Future Faces | 3.28 | 0.00 | 12.88 | 1.019 | 1.002 | 5.0° | n/a | bandwidth_limited |
| Celestial Shore - Die For Us | 4.68 | 0.00 | 19.16 | 1.596 | 1.083 | 6.9° | n/a | bandwidth_limited |
| Faces On Film - Waiting For Ga | 3.49 | 0.00 | 17.39 | 1.038 | 1.001 | 2.2° | n/a | narrowband |
| Helado Negro - Mitad Del Mundo | 4.78 | 0.00 | 34.88 | 1.907 | 2.098 | n/a | n/a | narrowband |
| Hop Along - Sister Cities | 5.19 | 0.00 | 16.87 | n/a | n/a | n/a | n/a | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 3.19 | 0.00 | 21.05 | 1.003 | 1.014 | 3.4° | n/a | bandwidth_limited |

### Hunyuan DAC-VAE（逐声道，诊断）（48k，generative VAE (diagnostic)）

| 曲目 | mel dB | side SNR | gap | 相干比 2–4k | 相干比 4–8k | IPD 4–8k | side 能量比 dB | pair flags |
|---|---|---|---|---|---|---|---|---|
| ANiMAL - Rockshow | 3.08 | 5.97 | 7.70 | 0.879 | 0.818 | 8.0° | +0.14 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Goodbye Bolero | 2.71 | 11.33 | 4.11 | 0.951 | 0.771 | 15.5° | +0.00 | bandwidth_limited, stereo_decorrelated |
| Alexander Ross - Velvet Curtain | 2.24 | 16.05 | 0.88 | 0.973 | 0.762 | 26.1° | +0.06 | bandwidth_limited, stereo_decorrelated |
| Atlantis Bound - It Was My Fault For Waiting | 2.92 | 13.46 | 4.34 | 0.729 | 0.927 | n/a | +0.00 | bandwidth_limited, ref_mostly_silent, stereo_decorrelated |
| Auctioneer - Our Future Faces | 3.05 | 2.45 | 10.79 | 0.916 | 0.802 | 6.7° | +1.75 | bandwidth_limited, stereo_decorrelated |
| Celestial Shore - Die For Us | 2.97 | 20.35 | -0.62 | 0.770 | 0.466 | n/a | +0.04 | bandwidth_limited, stereo_decorrelated |
| Faces On Film - Waiting For Ga | 3.22 | 7.45 | 10.43 | 0.869 | 0.701 | 5.9° | +0.62 | narrowband, stereo_decorrelated |
| Helado Negro - Mitad Del Mundo | 2.96 | 31.12 | 4.12 | 0.774 | 0.883 | n/a | +0.03 | narrowband, stereo_decorrelated |
| Hop Along - Sister Cities | 2.93 | 12.26 | 4.70 | n/a | n/a | n/a | -0.05 | telephone_band |
| Invisible Familiars - Disturbing Wildlife | 3.03 | 8.39 | 12.83 | 0.945 | 0.936 | 5.2° | +0.44 | bandwidth_limited |

## 附录 B 一键重跑与数据来源

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/summary_table.py   # 重算全部数字，写 JSON + 本文件
```

- JSON：`data/summary/summary_table.json`（含每首明细、刺激自检、分辨区间；**分数也在这里，但不用于对比**）
- 重建数据：`data/recon10_1020`（H3 32k）、`data/recon_sao` / `data/recon_sa3`（44.1k）、`data/recon_dac44k`（新增）、`data/recon_encodec48k` / `data/recon_hunyuan48k` / `data/recon_hunyuan48k_pc`（48k）
- 判据：methodology v0.4 §7.7–7.9；`avqc` 包内指标（mel / 立体声 / 带宽）
- **加新模型**：把重建放到 `data/recon_<name>/<track>/{ref,rec}.wav`，在 `PRODUCTS` 加一行（档位 / 采样率 / 立体声结构 / 是否可排序），重跑上面的命令即可；刺激自检不过会直接失败。

