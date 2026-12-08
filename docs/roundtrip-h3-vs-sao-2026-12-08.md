# 往返评测：H3 AudioVAE vs Stable Audio Open VAE（产品级）

> 2026-12-08 · 研究员 · 对应 `eval-landscape-v0.1.md` §2
> 同一套往返、同一套指标：`structure / snr / correlation / mel_distance`（avqc `compare`）。
> 数据：MUSDB 10 首，各取 10 s 立体声；CPU 运行，未用 GPU、未调 API。
> **主表按编码器一行，n / 最高 / 最低 / 中位**；片段级明细见附录。

> ⚠️ **口径更正（2026-12-08 晚）**：本表的 H3 用的是每首 **20% 起点**的 10 s（`scripts/recon10.py`），SAO 用的是**绝对 10–20 s** 的 10 s（`scripts/recon_sao10.py`）——**两家不是同一段音频**，跨编码器比较不成立。H3 已按 10–20 s 重跑（`scripts/recon_h3_window.py`），对齐后的重建指标与完整 AVQC 指标见 [`docs/full-metrics-2026-12-08.md`](full-metrics-2026-12-08.md)。本表数字保留作历史记录，**不再用于横评**。

---

## 1 主表（同口径：统一重采样到 32 kHz）

| 编码器 | n | SNR 中位 (dB) | SNR 最高 | SNR 最低 | r 中位 | r 最高 | r 最低 | mel-L1 中位 (dB) | mel-L1 最高 | mel-L1 最低 |
|---|---|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | 10 | **7.09** | 12.42 | 5.99 | **0.904** | 0.971 | 0.882 | **2.26** | 2.49 | 1.99 |
| SAO 1.0 VAE | 10 | **5.00** | 11.41 | 4.27 | **0.843** | 0.965 | 0.819 | **2.76** | 3.30 | 1.44 |

**表注（必须读）**：
- **重采样口径**：H3 原生 32 kHz；SAO 原生 44.1 kHz，本表把 SAO 的 ref/rec 用 320/441 显式重采样到 32 kHz 后计算——**mel 只在同一分析采样率下才可比**。SAO 原生 44.1 kHz 的数字见附录 B。
- 结构检查 20 条全 OK（采样率/声道/时长一致）。
- 中位数是主指标；均值会被极值拉偏，本表不报均值。
- n=10，均来自 MUSDB 训练集 10 首、单段 10 s，**不是全面评测**。

## 2 结论：频谱保真 ≠ 波形保真（单独强调）

两个指标会给出**方向相反**的排名，这是判断 VAE 好坏时最容易被单一指标骗的地方：

- **Helado Negro – Mitad Del Mundo**：SAO 的波形重建明显更好（SNR **9.13** vs H3 6.25 dB），但 H3 的 mel 更好（2.27 vs 2.72 dB）。
- **Atlantis Bound – It Was My Fault For Waiting**：SAO 的 mel 明显更好（**1.39** vs H3 2.49 dB），但波形 SNR 是 H3 更好（8.66 vs 4.91 dB）。

也就是说：**一个 VAE 可以“频谱对、波形错”，也可以“波形对、频谱错”**。只报 SNR 会漏掉频谱劣化（听感上是闷/糊/带宽丢失），只报 mel 会漏掉相位与时域失真。横评必须两个都报，且都带分布（max/min/median），不能拿单条样本下结论。

## 3 非波形 encoder（Step-Audio 2 tokenizer）：**incomplete**，不是 N/A

- 已下载 `speech_tokenizer_v1.onnx`（522,625,011 B），实测接口：输入 `feats [1,128,T]` + `feats_length`，输出 `indices`（离散 token）——**纯 encoder，无解码端**。
- 因此 tokens→波形的往返做不了：**实现不完整，缺 flow + vocoder 解码器**（该仓库未发布）。
- 本地 ONNX 已按资源纪律删除；重下（约 523 MB，ModelScope 几秒）：`curl -L -o models/step_tok/speech_tokenizer_v1.onnx https://modelscope.cn/models/stepfun-ai/Step-Audio-Tokenizer/resolve/master/speech_tokenizer_v1.onnx`
- 评估状态标 **incomplete**（等补齐解码端），不标 N/A——它本身是可评的，只是链路缺一段。

## 4 规格差异（保留）

| 编码器 | 原生采样率 | latent 帧率 | 说明 |
|---|---|---|---|
| H3 AudioVAE | 32 kHz | hop 800（40 Hz） | 输入 44.1k 显式降到 32k |
| SAO 1.0 VAE | 44.1 kHz | hop 2048（≈21.5 Hz） | 本表再降到 32k 做同口径比较 |

## 5 复现

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/avqc compare --ref data/recon10/*/ref.wav --rec data/recon10/*/rec.wav         # H3
.venv/bin/avqc compare --ref data/recon_sao_32k/*/ref.wav --rec data/recon_sao_32k/*/rec.wav  # SAO@32k
```

脚本：`scripts/recon10.py`（H3）、`scripts/recon_sao10.py`（SAO 原生 44.1k）。

---

## 6 复现（SAO checkpoint 已按资源纪律删除，按此重下）

本报告的 SAO 数字是在 checkpoint 删掉之前跑的；结果文件、脚本、配置都还在，重下即可复现：

```bash
cd /Users/juju/Documents/Jobs/av-bench
# 1) 重下 SAO checkpoint（ModelScope，约 4.85 GB，国内通常 1 分钟内）
curl -L -o models/sao/model.safetensors \
  "https://modelscope.cn/models/stabilityai/stable-audio-open-1.0/resolve/master/model.safetensors"
# 期望大小：4,853,889,016 B（model_config.json 已保留在 models/sao/）
# 期望 md5：ca91bde8a07f0a12e5c379246a2a5b24（2026-12-08 重下实测，先比 md5 再跑）

# 2) 依赖（一次性）
pip install stable-audio-tools==0.0.19 alias-free-torch einops einops-exts \
    torchdiffeq k-diffusion torchaudio==2.8.0

# 3) 重跑 SAO 往返（原生 44.1 kHz，10 首）
python scripts/recon_sao10.py
```

统一到 32 kHz 再算指标（与主表同口径），用这一段：

```python
import json, os, numpy as np, soundfile as sf
from scipy.signal import resample_poly
for t in json.load(open("data/musdb10/tracks.json")):
    for k in ("ref", "rec"):
        x, sr = sf.read(f"data/recon_sao/{t}/{k}.wav", always_2d=True)
        y = np.stack([resample_poly(x[:, c], 320, 441) for c in range(x.shape[1])], axis=1)
        os.makedirs(f"data/recon_sao_32k/{t}", exist_ok=True)
        sf.write(f"data/recon_sao_32k/{t}/{k}.wav", y.astype(np.float32), 32000)
```

```bash
.venv/bin/avqc compare --ref data/recon_sao_32k/*/ref.wav \
  --rec data/recon_sao_32k/*/rec.wav --out data/recon_sao_32k/compare_sao_32k.json
```

**H3 的 checkpoint 没删**（`models/h3vae2`，605 MB），`scripts/recon10.py` 可直接重跑。

**复现校验点**：主表 H3 中位 SNR 7.09 / r 0.904 / mel 2.26；SAO@32k 中位 5.00 / 0.843 / 2.76。数字对不上时先查重采样比（320/441）和 MUSDB 切片位置（每首第 10–20 s）。

## 附录 A：片段级明细（同口径 32 kHz）

| # | 曲目 | H3 SNR | H3 r | H3 mel | SAO SNR | SAO r | SAO mel |
|---|---|---|---|---|---|---|---|
| 1 | ANiMAL - Rockshow | 6.21 | 0.882 | 2.43 | 4.42 | 0.819 | 2.97 |
| 2 | Alexander Ross - Goodbye Boler | 7.39 | 0.909 | 2.25 | 4.86 | 0.839 | 3.22 |
| 3 | Alexander Ross - Velvet Curtai | 10.62 | 0.955 | 2.21 | 5.29 | 0.860 | 3.30 |
| 4 | Atlantis Bound - It Was My Fau | 8.66 | 0.932 | 2.49 | 4.91 | 0.837 | 1.44 |
| 5 | Auctioneer - Our Future Faces | 9.61 | 0.947 | 1.99 | 4.69 | 0.830 | 2.83 |
| 6 | Celestial Shore - Die For Us | 6.79 | 0.898 | 2.33 | 5.08 | 0.847 | 3.07 |
| 7 | Faces On Film - Waiting For Ga | 6.76 | 0.894 | 2.41 | 5.50 | 0.859 | 2.48 |
| 8 | Helado Negro - Mitad Del Mundo | 6.25 | 0.887 | 2.27 | 9.13 | 0.938 | 2.66 |
| 9 | Hop Along - Sister Cities | 5.99 | 0.886 | 2.25 | 4.26 | 0.819 | 2.69 |
| 10 | Invisible Familiars - Disturbi | 12.42 | 0.971 | 2.16 | 11.41 | 0.965 | 2.62 |

## 附录 B：SAO 原生 44.1 kHz（不同口径，仅供追溯，不进主表）

| 指标 | 中位 | 最高 | 最低 |
|---|---|---|---|
| SNR (dB) | 5.95 | 11.41 | 4.27 |
| r | 0.861 | 0.965 | 0.819 |
| mel-L1 (dB) | 2.87 | 3.62 | 1.39 |
