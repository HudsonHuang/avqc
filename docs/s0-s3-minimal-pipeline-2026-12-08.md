# S0–S3 最小链路跑通：MUSDB 10 首 → H3 AudioVAE → AVQC

> 2026-12-08 · 研究员 · 对应 `eval-landscape-v0.1.md` §5.4
> 结论先说：**链路通了**。10 首 MUSDB 片段经 MiniMax H3 AudioVAE 重建后，SI-SDR 均值 8.20 dB（6.03–12.51），LSD 均值 5.45 dB；AVQC 的 T0 指标在重建音频上跑通，并抓到了 `true_peak_over` / `narrowband` 两类新问题。**全程 CPU，无需 GPU。**

---

## 1 数据与模型（实际用的东西）

| 项 | 实际来源 | 说明 |
|---|---|---|
| MUSDB18-HQ | **ModelScope 镜像** `danjacobellis/musdb18HQ`（parquet，63 分片） | 未走 Zenodo（受控访问 + 本机不通）。只下了 **5 个分片**（约 2.7 GB），从中得到 13 首完整曲目，取前 **10 首** |
| 格式核验 | 通过 | 抽出的 50 个文件全是 **RIFF/WAV、44.1 kHz、2 声道、PCM_16**；每首 5 个源：mixture + vocals/drums/bass/other |
| 授权注意 | MUSDB 原条款为非商业/学术用途；ModelScope 镜像是**非官方镜像**，只作内部评测，不重分发 | 需要在文档里保留这条 |
| H3 AudioVAE | ModelScope `MiniMax/MiniMax-H3` 的 `audio_vae/diffusion_pytorch_model.safetensors`（605,429,340 B） | 配 `okaris` 的模型代码（DAC 编码器 + BigVGAN 解码器）；加载后 **151.3 M 参数** |
| 规格 | 32 kHz、立体声、latent 32 通道、hop 800（40 Hz 帧率） | 与 H3 官方描述一致 |

> 另一个镜像 `Comfy-Org/MiniMax-H3` 的 `minimax_h3_audio_vae_fp32.safetensors`（577.2 MB，sha256 `8e505d95…`）也下了，但它是 ComfyUI 的 **plain weight** 格式，和本模型代码要求的 `parametrizations.weight` 键不兼容，**不能直接用**——留着做格式对照。

## 2 流程（S0–S3）

1. **S0**：ModelScope 下 5 个 parquet 分片 → 解析 `audio.bytes` → 落成 50 个 WAV（10 首 × 5 源）。
2. **S1**：每首取 **10 s**（起点为曲目 20% 处，避开前奏静音）；44.1 kHz → **32 kHz 显式重采样**（`resample_poly`，320/441），左右声道分别处理，不做 downmix。
3. **S2**：`encoder → (attn projection) → mean_proj → decode`；每次 10 s 立体声，CPU 约 **25–29 s**（首条含预热 337 s）。
4. **S3**：`avqc scan` 对 ref/rec 两两跑 T0 全量指标；另算 SI-SDR 与对数谱距离（LSD，512 点）。

复现脚本：`scripts/recon10.py`（重建）与 `scripts/recon_pilot.py`（单条试跑）。

## 3 第一张表（10 首 × mixture，10 s）

| # | 曲目 | SI-SDR (dB) | LSD (dB) | LUFS ref→rec | 999% rolloff ref→rec (Hz) | ICC ref→rec | rec 新 flags |
|---|---|---|---|---|---|---|---|
| 1 | ANiMAL - Rockshow | 6.42 | 3.14 | -16.6→-16.8 | 10898→10469 | 0.906→0.853 | - |
| 2 | Alexander Ross - Goodbye Bolero | 7.57 | 5.55 | -16.8→-16.8 | 12742→11547 | 0.782→0.750 | - |
| 3 | Alexander Ross - Velvet Curtain | 10.76 | 6.79 | -24.7→-24.9 | 13953→13344 | 0.749→0.738 | - |
| 4 | Atlantis Bound - It Was My Fault | 8.79 | 5.51 | -18.6→-18.6 | 11391→10383 | 0.816→0.788 | - |
| 5 | Auctioneer - Our Future Faces | 9.63 | 5.54 | -16.3→-16.1 | 11133→10711 | 0.975→0.964 | - |
| 6 | Celestial Shore - Die For Us | 6.95 | 5.36 | -13.2→-13.2 | 10227→9938 | 0.656→0.659 | narrowband |
| 7 | Faces On Film - Waiting For Ga | 7.00 | 6.41 | -16.8→-16.8 | 10547→9570 | 0.516→0.471 | narrowband |
| 8 | Helado Negro - Mitad Del Mundo | 6.36 | 4.38 | -15.4→-15.2 | 10922→10602 | 0.938→0.904 | true_peak_over |
| 9 | Hop Along - Sister Cities | 6.03 | 6.19 | -13.3→-12.9 | 8070→7375 | 0.569→0.557 | telephone_band, true_peak_over |
| 10 | Invisible Familiars - Disturbing Wildlife | 12.51 | 5.60 | -20.2→-20.3 | 10570→10141 | 0.976→0.966 | - |

汇总：SI-SDR **均值 8.20 dB**（6.03–12.51）；LSD **均值 5.45 dB**（3.14–6.79）。

## 4 三个值得注意的发现

1. **响度几乎无损**（每首 ΔLUFS ≤ 0.4 dB），但**真峰值会抬高**：两首 rec 触发 `true_peak_over`（Hop Along、Helado Negro）——VAE 解码在瞬态上会过冲，这正是 benchmark 该抓的「编码器重建失真」。
2. **两首 rec 触发 `narrowband`**（Celestial Shore、Faces On Film）：AVQC 的「首个硬谱崖」判到了 1.5–2.5 kHz，但 999% rolloff 显示 rec 仍有 ~9.5–9.9 kHz 带宽——说明这是**谱崖判据**在特定曲目上的敏感点，不是真的带宽塌陷。**这条要写进说明，避免误读。**
3. **CPU 完全够用**：10 s 立体声 25–29 s；50 条（10 首 × 5 源）约 25 分钟。全量 250 条（5 段/首）约 2 小时，不需要 GPU。

## 5 还没做的（S4–S5）

- **S4**：正式补 SI-SDR / LSD 的指标页（定义、失效条件、与 T0 的关系）——现在只是脚本级计算，**还没进 methodology**。
- **S5 扩展**：10 首 × 5 个源 × 1 段（50 条）→ 再扩到 5 段/首（250 条）；目前只做了 mixture。
- 立体声真实度：H3 VAE 对左右声道独立编码，**空间信息损失**需要单独指标（现表里 ICC 的变化是间接证据）。
- 与其它 VAE 对比：Stable Audio 3.0、Step-Audio 2 的 tokenizer 待接入，流程完全复用本脚本。

## 6 复现命令

```bash
cd /Users/juju/Documents/Jobs/av-bench
# 数据：已落盘在 data/musdb10/<曲目>/{mixture,vocals,drums,bass,other}.wav
.venv/bin/python scripts/recon10.py          # 10 首 mixture 重建，约 5 分钟
.venv/bin/avqc scan -i data/recon10 -o data/recon10/avqc
```
