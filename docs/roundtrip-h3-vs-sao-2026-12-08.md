# 往返评测：H3 AudioVAE vs Stable Audio Open VAE（同一张表）

> 2026-12-08 · 研究员 · 对应 `eval-landscape-v0.1.md` §2
> 同一套往返、同一套指标：`structure / snr / correlation / mel_distance`（avqc `compare`）。
> 数据：MUSDB 10 首，各取 10 s 立体声；CPU 运行，未用 GPU、未调 API。

---

## 1 结果（上半部分：非波形 encoder —— 暂无；下半部分：波形 encoder）

| # | 曲目 | H3 SNR (dB) | H3 r | H3 mel (dB) | SAO SNR (dB) | SAO r | SAO mel (dB) |
|---|---|---|---|---|---|---|---|
| 1 | ANiMAL - Rockshow | 6.21 | 0.882 | 2.43 | 4.42 | 0.818 | 3.17 |
| 2 | Alexander Ross - Goodbye Bolero | 7.39 | 0.909 | 2.25 | 4.85 | 0.838 | 3.39 |
| 3 | Alexander Ross - Velvet Curtain | 10.62 | 0.955 | 2.21 | 5.29 | 0.860 | 3.62 |
| 4 | Atlantis Bound - It Was My Fault | 8.66 | 0.932 | 2.49 | 4.91 | 0.837 | 1.39 |
| 5 | Auctioneer - Our Future Faces | 9.61 | 0.947 | 1.99 | 4.69 | 0.830 | 2.89 |
| 6 | Celestial Shore - Die For Us | 6.79 | 0.898 | 2.33 | 5.08 | 0.847 | 3.14 |
| 7 | Faces On Film - Waiting For Ga | 6.76 | 0.894 | 2.41 | 5.50 | 0.859 | 2.49 |
| 8 | Helado Negro - Mitad Del Mundo | 6.25 | 0.887 | 2.27 | 9.13 | 0.938 | 2.72 |
| 9 | Hop Along - Sister Cities | 5.99 | 0.886 | 2.25 | 4.27 | 0.819 | 2.84 |
| 10 | Invisible Familiars - Disturbing Wildlife | 12.42 | 0.971 | 2.16 | 11.41 | 0.965 | 2.69 |
| — | **均值** | **8.07** | **0.916** | **2.28** | **5.95** | **0.861** | **2.83** |

**结构检查**：20 条全部 OK（采样率/声道/时长一致）。

## 2 读法（指标直接横比，不设「不可比」）

- **SNR / 相关**：H3 明显更好（8.07 dB / 0.916 vs 5.95 dB / 0.861），10 首里 8 首 H3 占优；例外是 Helado Negro（SAO 9.13 vs H3 6.25）和 Invisible Familiars（11.41 vs 12.42，接近）。
- **mel L1**：两者接近（2.28 vs 2.83 dB），但**逐首看差异很大**（Atlantis Bound：H3 2.49 vs SAO 1.39；Velvet Curtain：2.21 vs 3.62）——说明频谱保真和波形保真是两件事，必须分开报。
- **规格差异（不是缺陷）**：H3 是 32 kHz / hop 320（40 Hz latent）；SAO 是 44.1 kHz / hop 2048（≈21.5 Hz latent）。输入都先对齐到各自采样率，报告里带原生规格。
- **SAO 解码长度**：10 s 输入解出 440,320 采样（44.1 kHz 下 9.985 s），差 680 采样 ≈15 ms（padding 截断），指标按较短长度对齐，`structure` 未触发阈值。

## 3 非波形 encoder（Step-Audio 2 tokenizer）现状：**停在解码器**

- 已下载 `stepfun-ai/Step-Audio-Tokenizer` 的 `speech_tokenizer_v1.onnx`（522,625,011 B）。
- ONNX 接口实测：输入 `feats [1,128,T]`（fbank 特征）+ `feats_length`，输出 `indices`（离散 token）——**这是纯 encoder，没有解码器**。
- 因此 `tokens → 波形` 的往返做不了：缺 CosyVoice/Step-Audio 的 flow + vocoder 解码端（未随该仓库发布）。
- 这不是"指标不适用"，而是**实现不完整**；要么拉 CosyVoice 解码器（另一次下载/许可确认），要么改用带解码端的 tokenizer。

## 4 资源与复现

- 环境：CPU；H3 10 s 立体声重建 25–29 s，SAO 21–35 s。
- 脚本：`scripts/recon10.py`（H3）、`scripts/recon_sao10.py`（SAO）、`avqc compare`（指标）。
- 命令：
  ```bash
  .venv/bin/avqc compare --ref data/recon10/*/ref.wav --rec data/recon10/*/rec.wav
  .venv/bin/avqc compare --ref data/recon_sao/*/ref.wav --rec data/recon_sao/*/rec.wav
  ```

## 5 下一步

- 补 Step-Audio tokenizer 的解码端（需要确认许可与来源）后再进表。
- 继续写 SA3 Medium / SA3 Small 的往返（权重更大，需先腾磁盘）。
- 其余 W5–W7（HunyuanVideo 1.5、Foley、LTX-2/Ovi/MOVA）先核「是否有独立音频 VAE」。
