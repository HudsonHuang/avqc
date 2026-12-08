# 剩余 VAE 候选：零下载可行性核查（2026-12-08）

> 评测工 · 目的：benchmark v0.2 定稿后，逐个查清「能不能跑往返」，**不下任何权重**。
> 方法：仓库文件列表（ModelScope API / HF-mirror API）+ config 文件 + **safetensors header（HTTP Range，只读 header）**。
> 工具：`scripts/probe_safetensors.py`（远端只取 8 字节头长 + JSON header；本地可读 header），测试见 `tests/test_probe_safetensors.py`。

---

## 0 一句话结论

| 候选 | 能否独立获取 | 双向（enc+dec） | 规格 | 立体声联合编码 | 结论 |
|---|---|---|---|---|---|
| Stable Audio 2.0 VAE | ❌ 无公开权重（仅 API） | — | — | — | **不可做**（不是「与 SAO 相同」，是根本没有可下的权重） |
| MAGI-2（114B）音频分支 | ✅ 但就是 SAO 1.0（4.85 GB） | ✅ | 44.1k / 2ch / 64d | ✅（SAO VAE） | **不是新候选**，不用重复跑 |
| Wan 2.x / HappyWan 音频 VAE | ❌ 无音频 VAE 权重 | — | — | — | **不可做**（S2V 的音频是输入语音；2.5+ 未开源） |
| Step-Audio 2 tokenizer | ⚠️ 只有 encoder（522 MB） | ❌ | 离散 token | — | **不可做往返** |
| 腾讯混元 HunyuanVideo-Foley VAE | ✅ 1.49 GB | ✅（repo 有 encode/decode） | 48k / 2ch / 128d | ✅（配置 2ch） | **可做，推荐下一个** |
| SAO Small（追加发现） | ❌ 仓库 gated（403） | 未核实 | 未核实 | 未核实 | 待授权后再评估 |
| Encodec 48k（基线） | ✅ 76 MB，MIT | ✅（实测 header） | 48k / 2ch / 150 Hz×128d | ✅ | 可做（最快热身） |
| DAC 44.1k（基线） | ✅ 306 MB，MIT | ✅（实测 header） | 44.1k / hop512→86.13 Hz / 1024d | **实测单声道**（`encoder.conv1.weight [64,1,7]`） | 已跑（逐声道交付，见 `docs/summary-table-2026-12-09.md`） |
| Mimi（基线） | ✅ 385 MB，CC-BY-4.0 | ✅（实测 header） | 24k / **mono** / 12.5 Hz×256d | ❌ 单声道 | 可做，但立体声指标不适用 |

---

## 1 生成式 VAE 逐个核查

### 1.1 Stable Audio 2.0 VAE — 不可得

- HF `stabilityai` 组织下按 `stable-audio` 检索只有：`stable-audio-open-1.0`、`stable-audio-open-small`、`stable-audio-3-*` 系列，**没有 `stable-audio-2.0` 仓库**（证据：<https://hf-mirror.com/api/models?author=stabilityai&search=stable-audio>）。
- Stability 官方发布记录写的是「releasing an **API** for Stable Audio 2.0」（2025-03-21，证据：<https://docs.stability.ai/release-notes>）——2.0 是托管模型，未开源权重。
- 因此「SA2 的 VAE 是否与 SAO 1.0 同一个」**无法从权重验证**，也没有可独立获取的权重；结论不是「相同所以不算新候选」，而是**压根拿不到**。

### 1.2 MAGI-2（Sand.ai 114B）音频分支 — 就是 SAO 1.0 VAE

证据（ModelScope 仓库 `sand-ai/MAGI-2-preview`）：

- README 明确写：`stable-audio-open-1.0/ # audio VAE`，以及表格里 `| stable-audio-open-1.0 | 5 GB | Audio VAE, decodes the generated audio latents |`（<https://modelscope.cn/models/sand-ai/MAGI-2-preview>）。
- 目录实测：`stable-audio-open-1.0/model.safetensors` = **4,853,889,016 B**（与官方 SAO 1.0 checkpoint 字节数相同）+ `model_config.json`（4,207 B）。
- config 对比（取 MAGI-2 内这份 vs 本地 SAO 1.0）：`latent_dim 64`、`downsampling_ratio 2048`、`io_channels 2`、`encoder.type oobleck`、`sample_rate 44100`、`audio_channels 2` —— **逐项一致**。
- header 实测（本仓库探针）：745 个张量 / 4.854 GB = DiT `model.model` 4.228 GB + **`pretransform.model` 0.624 GB（VAE）** + conditioner 0.002 GB。
- 所以：**MAGI-2 的音频 VAE = SAO 1.0 VAE**，不是新候选；如果以后要审计 MAGI-2 音频链路，只需 4.85 GB 的 SAO 文件，**不需要碰 114B/300+ GB 的 preview 分片**。

### 1.3 Wan 2.x / HappyWan 音频 VAE — 没有可获取的音频 VAE

- `Wan-AI/Wan2.2-S2V-14B`（ModelScope）是**语音驱动视频**（Speech-to-Video），音频是**输入**：目录里有 `wav2vec2-large-xlsr-53-english/`（语音编码器），唯一的 VAE 是 `Wan2.1_VAE.pth`（507,609,880 B，**视频** VAE）。**没有音频生成 VAE 文件**（证据：仓库文件列表与 README 的 S2V 说明）。
- Wan 2.5 及之后（含 HappyWan / Wan 4.0）未开源：HF `Wan-AI` 组织检索 `Wan2` 只有 2.1/2.2 系列，无 2.5/2.7/3.0（证据：<https://hf-mirror.com/api/models?author=Wan-AI&search=Wan2>）；第三方整理也写明 2.5 起不再放权重、HappyWan 无开放权重。
- 结论：**当前没有可获取的 Wan 系音频 VAE**，不是「权重未定」，而是「公开渠道不存在」。

### 1.4 Step-Audio 2 tokenizer — 仍然只有 encoder

- ModelScope `stepfun-ai/Step-Audio-Tokenizer` 全部文件：`speech_tokenizer_v1.onnx`（522,625,011 B）、`linguistic_tokenizer.npy`（2,097,280 B）、README、配置（证据：仓库文件列表）。
- README：这是 Step-Audio LLM 的 "speech tokenizer component"，语义 token 25 Hz、语言 token 16.7 Hz，**输出离散 token**；仓库里没有 decoder/flow/vocoder。
- 结论：**不可做往返**（与 `docs/roundtrip-h3-vs-sao-2026-12-08.md` §3 记录一致）；不要再为它下 522 MB。

### 1.5 腾讯混元 HunyuanVideo-Foley 音频 VAE — 可做，推荐下一个

- 权重：`vae_128d_48k.pth` = **1,486,465,965 B（1.49 GB）**，独立文件（证据：ModelScope `Tencent-Hunyuan/HunyuanVideo-Foley` 文件列表）。
- 双向证据：仓库代码有 `hunyuanvideo_foley/models/dac_vae/utils/encode.py` 与 `decode.py`、`model/dac.py`（DAC 结构，`encoder_rates [2,4,8,8]`、`sample_rate 44100` 默认值）——encoder/decoder 都在（证据：jsdelivr 上的官方仓库文件树）。
- 规格：`config.yaml` → `audio_vae_latent_dim: 128`、`audio_frame_rate: 50`；`hunyuanvideo_foley/constants.py` → `DEFAULT_AUDIO_SAMPLE_RATE = 48000`、`DEFAULT_AUDIO_CHANNELS = 2`、`AUDIO_VAE_LATENT_DIM = 128`、`AUDIO_FRAME_RATE = 75`。
- **帧率有三处不一致**（config 50 / constants 75 / 由 hop=512 与 48 kHz 推得 93.75 Hz）——**跑之前必须先实测**，不能拿 config 数字当结论。latent 128 维、48 kHz、2 声道是三方一致的。
- License：`tencent-hunyuan-community`（README front matter；**不适用于 EU/UK/KR**，见 license 链接）。
- 可行性：1.49 GB，CPU 可跑 10 s 片段（内存约 3–4 GB）；需要 repo 的 `dac_vae` 加载器（`.pth` 是 pickle，不能像 safetensors 那样直接读 header）。

### 1.6 SAO Small（本轮追加发现）— gated，暂不可核

- HF 存在 `stabilityai/stable-audio-open-small`（文件列表含 `model_config.json`、`model.safetensors`、`autoencoder_*.tflite`），license 字段是 `other`。
- 但 `resolve` 请求返回 **403**（gated，需接受许可/带 token）——**config 读不到，本轮无法核实其 VAE 与 SAO 1.0 是否相同**。不写「应该是同一个」。待授权后再评估。

---

## 2 非生成式 codec 基线（往返对照用，是否跑由用户定）

| 模型 | License | 权重 | encoder+decoder | 规格 | 备注 |
|---|---|---|---|---|---|
| Encodec 48k（`facebook/encodec_48khz`） | MIT | 76 MB（`model.safetensors`） | ✅ 实测：224 张量 = encoder 80 + decoder 80 + quantizer 64 | 48 kHz / **2ch** / 150 Hz（`upsampling_ratios[8,5,4,2]` 推得）× 128d | RVQ，码本 1024；连续 latent 在量化前 |
| DAC 44.1k（`descript/dac_44khz`） | MIT | 306 MB | ✅ 实测：223 张量 = encoder.block 84 + decoder.block 84 + quantizer | 44.1 kHz / hop 512 → **86.13 Hz** × 1024d | 9 RVQ 码本 ×1024；config **没有 audio_channels 字段**，已从权重实测：`encoder.conv1.weight [64,1,7]` / `decoder.conv2.weight [1,96,7]` → **单声道 codec** |
| Mimi（`kyutai/mimi`） | CC-BY-4.0 | 385 MB | ✅ 实测：350 张量 = encoder/decoder transformer + quantizer | 24 kHz / **mono** / 12.5 Hz × 256d | 单声道 → 立体声/相位指标不适用 |

性质说明：这三个是**感知 codec**，不是生成模型的 VAE；拿来当「重建质量上界/下界」参照有价值，但结论要标明性质，别混进生成模型横评的主表。

---

## 3 建议先跑哪一个

**推荐：腾讯混元 HunyuanVideo-Foley 的 DAC-VAE（1.49 GB）。**

理由：
1. 独立文件、1.49 GB，是剩余**生成式**候选里磁盘代价最小的（对比 SAO 4.85 GB、SA3 9.2 GB）；
2. encoder+decoder 都在官方 repo 里，双向确认；
3. 48 kHz 立体声，与现有三家（H3 32k 逐声道、SAO 44.1k 立体声、SA3 44.1k 立体声）**分析率口径不同**，能给 benchmark 加一个新采样率档；
4. license 明确（社区许可，商用需看条款），不涉及来源不明的权重。

代价/风险：`.pth` 需要 repo 的加载代码；**帧率三处不一致，必须实测后再进主表**。

如果想先花 5 分钟验证整条流水线（15 分钟级），用 **Encodec 48k（76 MB，MIT）** 热身最快；它同时具备「立体声联合编码」这一对照意义。

**不建议**再做：MAGI-2（=SAO，重复劳动）、Step-Audio（无 decoder）、Wan/HappyWan（无权重）。SAO Small 等拿到 gated 权限再说。

---

## 4 复现（不下载权重）

```bash
cd /Users/juju/Documents/Jobs/av-bench
# 远端：只读 8 字节头长 + JSON header，绝不请求张量数据
.venv/bin/python scripts/probe_safetensors.py --url <safetensors_url>
# 本地：读 header
.venv/bin/python scripts/probe_safetensors.py --local <path>/model.safetensors
# 测试
.venv/bin/python -m pytest tests/test_probe_safetensors.py -q
```

本轮实测过（全部是 header-only）：

- Encodec 48k：header 23,152 B，224 张量，encoder/decoder/quantizer 三组齐全；
- DAC 44.1k：header 24,160 B，223 张量，encoder.block / decoder.block / quantizer；
- Mimi：header 44,248 B，350 张量；
- MAGI-2 内的 SAO：header 96,168 B，745 张量 = DiT 4.228 GB + VAE 0.624 GB。

## 5 已知限制

- **没有为任何模型下载权重**；本轮所有数字来自仓库列表、config、safetensors header 或官方代码文件。
- `.pth / .ckpt`（Hunyuan、Wan）不是 safetensors，探针不适用；本轮靠 repo 代码与 config 取证，未做 tensor 级核对。
- HF 直连在本机不可达，HF 侧证据经 `hf-mirror.com` 镜像 API 取得；镜像可能有延迟，最终以下载时仓库为准。
- SAO Small 是 gated（403），其 VAE 规格未核实，表里不填。
- 混元 VAE 的帧率三处不一致，属于「必须实测」项，不是可以直接引用的常数。
