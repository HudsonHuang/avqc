# 小基线项目调研：VAE + Flow Matching 的 TTS（2026-12-09）

> **本文按旧口径（预训练权重优先）写的，已被新口径取代**：新判据是「VAE 与生成模型都能在单卡 24GB、小时级从零训」，见
> [`docs/zero-shot-baseline-feasibility-2026-12-09.md`](zero-shot-baseline-feasibility-2026-12-09.md)。本文保留作权重/结构的原始取证。

> 目的：给「高维 latent」研究线选一个能在**单卡 24 GB**上较快收敛、且**从 VAE 到 TTS 都有开源代码/权重**的小基线。
> 口径：只调研，不下权重、不下数据、不跑训练。所有数字标注来源；估算与文档值分开标。
> 调研者：评测工。工作区 `/Users/juju/Documents/Jobs/av-bench`。

---

## 0. 结论先行

1. **不存在**一个同时满足「同仓 VAE 训练脚本 + 同仓 FM TTS 训练脚本 + 小 + 有预训练权重」的项目。核过的 6 个 TTS 项目（VoxCPM2 / dots.tts / UniFlow-Audio / MambaFlow / MegaTTS3 / StableTTS）里，**没有一个开源 VAE 训练脚本**；MegaTTS3 连 VAE encoder 权重都不公开。
2. **最贴合「小基线」的是 MambaFlow-Latent-v1**：19.95 M 的 FM 解码器 + 借用的 VoxCPM1.5 AudioVAE（64d×25 Hz，冻结）。有训练脚本、有权重（79.9 MB）、数据只要 42 h、**作者已在 4 GB 的 RTX 3050 Laptop 上训收敛**（189,738 步）。缺的只有 VAE 训练脚本。
3. **代码最「研究级」的是 UniFlow-Audio**（MIT）：VAE 模块 + 预训练 VAE ckpt + FM 训练 + LibriTTS 配方都在同一仓库，但**只发布 Large 权重（1.365 B 参数 / 5.46 GB）**，small 版（208 M 可训练）没有权重；论文里 small 版在 **8×A100 上要 7 天**，单卡 24 GB 不可行。
4. **VAE 从零训不划算**：Stable Audio 的 156 M VAE 用了 183 h + 273 h × 32×A100 ≈ **1.46 万 A100·小时**；DAC 76 M codec 好一点（250 k iters ≈ 30 h 单卡），但那是短片段 codec，不是长上下文 VAE。**建议冻结预训练 VAE，只训 FM 头**——这也是 MambaFlow / UniFlow / dots.tts 的实际做法。
5. **推荐路径**：`VoxCPM1.5 AudioVAE（冻结）+ MambaFlow 20 M FM + LibriTTS-R clean-100`，先 0 训练跑通（权重齐全），再训 FM（估计 3–8 h / 单卡），然后把 VAE 换成我们 AVQC 线已有的几家（SAO 64d@21.5 Hz、H3 32d@40 Hz、DAC 1024d@86 Hz、EnCodec 128d@150 Hz）做「latent 几何 ↔ FM 收敛」对照。**这正是研究线要的变量。**

---

## 1. 筛选口径（用户四个硬条件）

| # | 条件 | 判定方式 |
|---|---|---|
| 1 | 同一项目含音频 VAE/codec + latent 上的 FM 生成模型 | 读仓库文件树：有没有 VAE 模块/预训练 ckpt、有没有 flow-matching 训练入口 |
| 2 | 有预训练权重，能先跑通 | HF/仓库里能直接下到 VAE 与生成器权重 |
| 3 | 小，单卡 24 GB 能训到收敛 | 参数量 + 论文/仓库给的卡数与步数 |
| 4 | TTS，不是音乐生成 | 训练数据与任务必须是语音 |

补充口径：**「有 VAE 训练脚本」单列一栏**。用户原话要「一个基准的 VAE 训练脚本」，这一条和「项目里含 VAE」不是一回事——全部候选都在这一栏失败。

---

## 2. 候选总表（结构 / 权重 / 规格）

| 项目 | 链接 | 同仓 VAE+FM？ | VAE 训练脚本 | 预训练权重 | 参数量 / 生成器 | VAE 的 (d, T) | License |
|---|---|---|---|---|---|---|---|
| **MambaFlow-Latent-v1** | [GitHub](https://github.com/Monesh01/Mambaflow_latent-v1) | ⚠️ VAE 是冻结外部件（`voxcpm>=2.0` 自动下载），FM 同仓 | ❌ | ✅ FM 79,899,601 B；VAE 346,023,712 B（VoxCPM1.5） | **19.95 M**（6 层 BiMamba-2，d=320，expand=2） | VoxCPM1.5 AudioVAE：**64d × 25 Hz**（encode 16 kHz；输出 44.1 kHz） | Apache-2.0（仓库/权重） |
| **UniFlow-Audio** | [GitHub](https://github.com/wsntxxn/UniFlow-Audio) · [HF](https://huggingface.co/wsntxxn/UniFlow-Audio-v1.1-Large) | ✅ VAE 模块 + 预训练 ckpt + FM 同仓 | ❌ | ✅ 但**只有 Large**：1.365 B 参数（仓库 header 实测）/ 5.46 GB；VAE ckpt 183,046,168 B | Small：depth 12 / 512d / 8 heads，**593 M 总 / 208 M 可训练**；Large：24 / 1024d / 16 heads，1.2 B / 847 M | Stable VAE（Oobleck）：**128d × 50 Hz**（24 kHz mono，downsampling 480） | 代码 MIT；HF 模型页未标 license tag |
| **VoxCPM2** | [GitHub](https://github.com/OpenBMB/VoxCPM) · [HF](https://huggingface.co/openbmb/VoxCPM2) | ✅ AudioVAE V2 + LocDiT（FM） | ❌ | ✅ 2 B 级 | LocDiT + MiniCPM4 系 LM，**2 B** | AudioVAE V2：64d 默认，**16 kHz encode → 48 kHz decode** | Apache-2.0 |
| **dots.tts** | [GitHub](https://github.com/studio-dots-ai/dots.tts) · [HF](https://huggingface.co/dots-studio/dots.tts-base) | ✅ AudioVAE（冻结）+ AR FM 头 + LLM | ❌ | ✅ 4,396,289,197 B | **2 B**（Qwen2.5-1.5B + DiT FM 头） | 48 kHz mono AudioVAE；128d（config 默认）；patch 7,680 samples = 160 ms | Apache-2.0 |
| **MegaTTS3** | [GitHub](https://github.com/bytedance/MegaTTS3) | ✅ WavVAE + CFM DiT | ❌ 且**无任何训练代码** | ⚠️ **WavVAE encoder 权重不公开**，只给预提取 latent | LLM+DiT（未给全量参数） | WavVAE：24 kHz → **25 Hz** latent | Apache-2.0 |
| **StableTTS** | [GitHub](https://github.com/KdaiP/StableTTS) · [HF](https://huggingface.co/KdaiP/StableTTS1.1) | ❌ 只有 FM（mel 上） | ❌（它没有 VAE） | ✅ 126,657,600 B | **31 M**（DiT + FiLM，hidden 256） | 无 VAE；128-mel × 86.13 Hz（44.1 kHz, hop 512） | MIT（代码与权重） |
| **Matcha-TTS** | [GitHub](https://github.com/shivammehta25/Matcha-TTS) | ❌ 只有 FM（mel 上） | ❌ | ✅ LJSpeech 权重（CLI 自动下载） | **≈18.3 M**（论文：VB-En 330 M 是它的 18 倍） | 无 VAE；80-mel × 86.13 Hz（22.05 kHz, hop 256） | MIT |
| **F5-TTS** | [GitHub](https://github.com/SWivid/F5-TTS) | ❌ 只有 FM（mel 上） | ❌ | ✅ | **336 M**（DiT 22 层 × 1024d） | 无 VAE；100-mel × 93.75 Hz（24 kHz, hop 256） | 代码 MIT；**权重 CC-BY-NC**（Emilia 数据限制） |
| **stable-audio-tools**（VAE 侧参考） | [GitHub](https://github.com/Stability-AI/stable-audio-tools) | ❌ 只训 VAE/自编码器 | ✅ `model_type: autoencoder` | ✅（Stability 系 VAE） | 44.1k 立体声 VAE 156 M（Stable Audio Open） | Oobleck 系，与 UniFlow 用的类同名 | MIT |
| **DAC**（VAE/codec 侧参考） | [GitHub](https://github.com/descriptinc/descript-audio-codec) | ❌ 只训 codec | ✅ `scripts/train.py` / `train_no_adv.py` | ✅ 306,507,276 B（44.1k mono） | **76 M**（22 M enc + 54 M dec） | 1024d × 86.13 Hz（44.1 kHz mono，hop 512） | MIT |

> 「同仓 VAE+FM」的 ⚠️/✅ 严格按**代码与权重是否在同一个仓库/发布物里**判：MambaFlow 的 VAE 是 pip 依赖 + HF 自动下载，不在仓库里；UniFlow 的 VAE 代码与 ckpt 都在（HF 模型包里带 `vae/speech_audio_sound_step=1000000.ckpt`）。

---

## 3. 数据与单次收敛成本

### 3.1 数据

| 数据集 | 用在哪 | 时长 | 大小 | 获取 |
|---|---|---|---|---|
| **LJSpeech-1.1** | Matcha / StableTTS（自训）/ dots.tts smoke | ≈24 h，13,100 条，单女声 | **2.6 GB** | [keithito.com](https://keithito.com/LJ-Speech-Dataset/)（public domain） |
| **LibriTTS train-clean-100** | UniFlow（TTS 任务） | 53.7 h | **7.2 GB**（[OpenSLR 60](https://www.openslr.org/60/)） | 全量 585 h = 7.2 + 26 + 42 GB |
| **LibriTTS-R train-clean-100** | MambaFlow（latent 池 53.60 h；筛后 42.43 h） | 53.6 h | **7.6 GB**（[OpenSLR 141](https://www.openslr.org/141/)）；latent 池 3.8 M 帧 × 64d ≈ 1.0 GB fp32 | OpenSLR 141 |
| **Emilia** | F5-TTS | 10 万小时级 | 远超本地磁盘预算 | 公开，HF `amphion/Emilia` 系；见 F5 README |
| 私有大规模语料 | VoxCPM2 / dots.tts 预训练 | 2 M h / 100 万 h 级 | 不发布 | 只能微调 |

要点：**MambaFlow 的 1 GB latent 池是关键**——VAE 只跑一次，之后 FM 训练只读小文件，成本立刻从「天」降到「小时」。这是所有可行小基线的共同做法。

### 3.2 FM 训练成本

| 候选 | 文档给的配置 | 依据 | 单卡 24 GB 估算 | 估算依据 |
|---|---|---|---|---|
| **MambaFlow** | **189,738 步**，batch 16，1× RTX 3050 Laptop **4 GB**，16-mixed | [README](https://github.com/Monesh01/Mambaflow_latent-v1)「Training Hardware / step 189,738」 | **≈3–8 h**；4090 上 ≈0.5–1.5 h | 文档**没给墙钟**。按 6·P·B·T（P=19.95 M，B=16，T≈139 帧/条，25 Hz）≈0.27 TFLOP/步，再按 4 GB 级移动 GPU 有效算力 2–5 TFLOPS → 0.05–0.13 s/步。**估算，非实测。** |
| **UniFlow-Audio small** | 8×A100，batch 24/GPU；论文：**small ≈7 天，Large ≈12 天** | 论文 §4 / 附录 D.3（arXiv 2509.24391） | **≈数周–数月（不可行）** | 7 天×8 卡 = **1,344 A100·小时**。单卡即使按 A100 同吞吐也要 56 天；24 GB 消费卡更慢。即便只保留 TTS 任务、砍到 1/5 数据，仍 ≥2 周。 |
| **StableTTS** | 自训超参：batch 32，lr 1e-4，num_epochs 10,000（仓库 config） | 仓库 `config.py` | **≈17–35 h**（LJSpeech 首次收敛量级） | 锚点：同架构的第三方缅甸语模型 **81,000 步 / A100-80GB / ≈13 h**（[PyPI MyanmarTTS](https://pypi.org/project/MyanmarTTS/)）→ 0.58 s/步；4090 约 1.2–1.5 s/步。**跨硬件外推，估算。** |
| **Matcha-TTS** | **500 k updates**，2×GPU，batch 32，RTX 3090（论文 §4） | 论文（arXiv 2309.03199） | **≈1.5–3 天**（2×3090 量级） | 论文**只给步数/卡/batch，没给墙钟**。按 6·P·B·T（P≈18.3 M，T≈520–860 帧，平均 6–10 s 片段）≈2–3 TFLOP/步、2×3090 有效 6–8 TFLOPS → 0.25–0.5 s/步。**估算。** |
| **F5-TTS** | 8 GPUs × **38,400 帧/卡**（≈3,276 s 音频/步），11 epochs，Emilia | 仓库 `F5TTS_v1_Base.yaml` | **不可行**（单卡要数月） | 单步音频量就是 55 分钟，数据是 10 万小时级。 |
| **VoxCPM2 / dots.tts** | 只给微调脚本；预训练用私有 2 M h / 百万小时级数据 | 仓库 README/配置 | 只能 LoRA/全参微调，不能从零收敛 | 2 B 参数 + 数据不公开。 |

### 3.3 VAE 训练成本（这一项没有任何 TTS 项目提供）

| 方案 | 规模 | 文档给的训练成本 | 单卡可行性 |
|---|---|---|---|
| **Stable Audio Open VAE**（44.1 kHz 立体声，156 M） | 156 M | **183 h encoder + 273 h decoder，均 32×A100**（[论文 arXiv 2407.14358](https://arxiv.org/abs/2407.14358)）≈ **14,592 A100·小时** | ❌ 不可行 |
| **DAC 44.1 kHz**（mono，76 M，codec） | 76 M | 消融：batch 12 × **250 k iters ≈ 30 h 单卡**；最终模型 batch 72 × 400 k iters（[论文 arXiv 2306.06546](https://arxiv.org/abs/2306.06546)） | ✅ 可做（但那是 0.38 s 片段 codec，不是长上下文 VAE） |
| **UniFlow 的 24 kHz mono 128d VAE** | ≈45 M（183 MB fp32 ckpt 反推） | **无公开数字** | 未知；同族 156 M 的 1.46 万 A100·h 说明不会便宜 |

结论：**VAE 训练脚本只在 codec 项目（stable-audio-tools / DAC）里有；TTS 项目全部把 VAE 当冻结件。**

---

## 4. 逐候选一句话

- **MambaFlow-Latent-v1**：唯一「小 + 有权重 + 有训练脚本 + 有 latent VAE」的组合，4 GB 就能训；缺点是 VAE 冻结外部件、单人项目、依赖 `mamba-ssm`/`causal-conv1d` 的 CUDA kernel（Mac 上不能跑，要 Linux/Colab）。
- **UniFlow-Audio**：代码最干净（MIT，VAE+FM 同仓，LibriTTS 配方），适合读代码/跑 Large 推理做对照；small 无权重、8×A100 7 天，不能当单卡小基线。
- **VoxCPM2**：完整的「AudioVAE V2 + FM LocDiT」2 B 系统，Apache-2.0，可商用；但只能微调，不能从零收敛。
- **dots.tts**：AudioVAE + AR FM 头 + Qwen2.5-1.5B，2 B；训练脚本只带 LJSpeech **500 步 smoke** 配置，语料私有。
- **MegaTTS3**：WavVAE + CFM 结构对，但 **encoder 权重不公开、仓库无训练代码**，只能拿预提取 latent 推理——不可作为基线。
- **StableTTS**：31 M、权重 121 MB、MIT、训练脚本完整（还带 vocoder 训练），是「小 FM TTS」最省事的一个；**但没有 VAE**（128-mel 上做 FM）。
- **Matcha-TTS**：≈18 M、LJSpeech、MIT、500 k updates——最小的 FM TTS 基线；**没有 VAE**。
- **F5-TTS**：336 M、10 万小时 Emilia、8 卡 × 307 k 帧/步；**太大，不做小基线**，且权重 CC-BY-NC。
- **stable-audio-tools / DAC**：VAE/codec 训练脚本的**唯一开源来源**；前者与 UniFlow 的 VAE 同类（Oobleck），后者我们已经跑过 44.1k 往返、最熟。

---

## 5. 推荐

### 5.1 首选：MambaFlow-Latent-v1 + VoxCPM1.5 AudioVAE（冻结）

理由（对四条硬条件逐条）：

| 条件 | 满足情况 |
|---|---|
| VAE + FM | ✅ latent VAE（64d×25 Hz，44.1 kHz 解码）+ CFM 解码器；VAE 冻结、FM 同仓 |
| 预训练权重 | ✅ FM 79.9 MB + VAE 346 MB，都能直接下 |
| 小 / 24 GB 能收敛 | ✅ 19.95 M，作者在 **4 GB** 上训到 189,738 步；24 GB 可开更大 batch |
| TTS | ✅ LibriTTS-R 语音，WER 6.96%（对 GT VAE 底 5.93%） |
| VAE 训练脚本 | ❌（唯一缺口；用 stable-audio-tools / DAC 补，或冻结不训） |

成本：下载 ≈8.1 GB（VAE 346 MB + FM 80 MB + LibriTTS-R clean-100 7.6 GB）+ latent 池 ≈1 GB；训练 **3–8 h**（估算）；磁盘 33 GiB 够。

### 5.2 如果「VAE 训练脚本」是硬条件：没有单仓方案，两条替代

1. **UniFlow-Audio（读代码/跑推理）+ stable-audio-tools（训 VAE）**：同一套 Oobleck VAE 类，UniFlow 的 `models/autoencoder/waveform/stable_vae.py` 与 stable-audio-tools 的 `OobleckEncoder/Decoder` 同名同构；但 VAE 从零训按 Stable Audio 的量级是 1.4 万 A100·h，**不建议**。
2. **DAC train.py（我们已熟的 76 M codec）**：250 k iters ≈30 h 单卡可训；但 DAC 是 0.38 s 片段 codec，要当 TTS 的 VAE 用需要改成更长上下文并验证重建质量——工作量大于收益。

### 5.3 最小可行替代（自己拼，1–2 天）

```
frozen VAE（VoxCPM1.5 64d@25Hz / SAO 64d@21.5Hz / H3 32d@40Hz / DAC 1024d@86Hz / EnCodec 128d@150Hz）
        │  encode 一次，落盘 latent（LibriTTS-clean-100 → ~1 GB）
        ▼
小 FM 头（MambaFlow 的 20 M 解码器，或 UniFlow small 的 12 层 512d DiT）
        │  只训 FM：文本/时长/说话人 → latent
        ▼
VAE decode → 44.1/48 kHz 波形（评测用我们现成的 AVQC 套件：mel-L1 / side SNR / 相干比 / IPD）
```

这条路的好处是**变量可控**：同一批文本、同一批 latent 帧率，只换 VAE 的 `(d, T)` 与 latent 统计（PR、κ(Σ)），直接对「latent 几何 ↔ FM 收敛速度/质量」。数据量 54 h、训练 1 天内，符合「小基线」定位。

---

## 6. 证据索引（可复查）

- MambaFlow：仓库 README（参数量 19.95 M、ckpt 76.2 MiB、42.43 h、189,738 步、4 GB 3050、VoxCPM1.5 64d@25 Hz）；`TTS_checkpoints/mambaflow_latent_v1.ckpt` = 79,899,601 B（GitHub contents API）；`requirements.txt` 含 `mamba-ssm>=2.2.2`。
- UniFlow：README（MIT、HF 模型链接）；`configs/model/flow_matching_small.yaml`（12 层/512d/8 heads）；`configs/model/autoencoder/stable_vae.yaml`（128d、24 kHz、downsampling 480、`pretrained_ckpt`）；HF 模型包 `model.safetensors` header 实测 **1.365 B 参数**、5,459,447,856 B；`vae/speech_audio_sound_step=1000000.ckpt` = 183,046,168 B；论文 arXiv 2509.24391（8×A100、batch 24、small 7 天、Table 8）。
- VoxCPM：`src/voxcpm/modules/audiovae/audio_vae.py`（latent_dim 64、encoder_rates [2,5,8,8]、sample_rate 16000 → 25 Hz）；`audio_vae_v2.py`（out_sample_rate 48000）；HF `openbmb/VoxCPM1.5` `audiovae.pth` = 346,023,712 B，Apache-2.0；VoxCPM2 README（2 B、LocDiT、2 M h 数据）。
- dots.tts：README（2 B、AudioVAE 48 kHz、AR FM head、Qwen2.5-1.5B）；`configs/dots_tts.yaml`（LJSpeech smoke、500 步）；HF `dots-studio/dots.tts-base` `model.safetensors` = 4,396,289,197 B，Apache-2.0。
- MegaTTS3：readme（WavVAE 24 kHz→25 Hz、**encoder 参数不上传**、无训练代码、Apache-2.0）。
- StableTTS：README（31 M、600 h、权重链接）；`config.py`（Mel 128/44.1k/hop 512；batch 32）；HF ckpt 126,657,600 B，MIT。
- Matcha：论文 §4.1（500 k updates、2 GPU、batch 32、RTX 3090；VB-En 330 M = 18× Matcha → ≈18.3 M）；`configs/model/matcha.yaml`（n_feats 80）。
- F5：`src/f5_tts/configs/F5TTS_v1_Base.yaml`（1024d/22 层、100 mel/24k、batch 38,400 帧/卡）；README（代码 MIT、权重 CC-BY-NC）。
- Stable Audio VAE 成本：arXiv 2407.14358（156 M autoencoder；183 h + 273 h，32×A100，1.5 s chunk）。
- DAC：arXiv 2306.06546（76 M；消融 batch 12 × 250 k iters ≈30 h 单卡；最终 batch 72 × 400 k iters、0.38 s 片段）；仓库 `scripts/train.py`。
- 数据：LJSpeech 2.6 GB/24 h；LibriTTS clean-100 7.2 GB/53.7 h、全量 585 h（7.2+26+42 GB）；LibriTTS-R clean-100 7.6 GB。

---

## 7. 已知风险 / 未核实项

- MambaFlow 是单人学术项目，README 的 WER/相似度数字**没有第三方复现**；`mamba-ssm`/`causal-conv1d` 需要 CUDA + Triton，Mac 上不能训（要 Colab/租卡）。
- MambaFlow 的 latent 池是作者预提取的，仓库**没有**「音频 → VoxCPM latent」的脚本；要自己写（VoxCPM AudioVAE encode，约 30 行）。
- UniFlow 的 HF Large 是 1.365 B（header 实测），与论文 Table 8 的「1.2 B 总参数」略有出入；small 无权重，无法直接对照。
- VoxCPM2 / dots.tts 的 2 B 训练成本没有公开数字；「只能微调」是从参数量与数据规模推断的，不是官方声明。
- 所有训练时长都是**估算**（除 UniFlow 论文的 7 天、Stable Audio 的 183+273 h、DAC 的 30 h 外），依据写在 §3.2/§3.3；实测要等真正跑一次。
