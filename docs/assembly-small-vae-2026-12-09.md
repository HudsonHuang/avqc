# 拼接方案：自训小 VAE + 现成 ICL FM（W242，2026-12-09）

> 只读代码 / 配置 / 论文，**没下权重、没下数据、没跑训练**。所有成本给区间并标注依据。
> 前一份调研见 [`docs/zero-shot-baseline-feasibility-2026-12-09.md`](zero-shot-baseline-feasibility-2026-12-09.md)（含 6 条硬约束逐条打勾）。

---

## 0. 一句话结论

**架构上拼得起来，没有硬阻塞；但「能不能在额度内做完」差一个数才能定：小 VAE 的实测步时（以及 1280 维/秒这个速率下解码语音能不能过 WER 门槛）。**
另外必须更正一处：**MambaFlow 不是 ICL**（README 明说 closed-set 146 speakers；`inference.py` 只接受 `speaker_id`，没有参考音频入口），所以它不能当「ICL FM 那半」直接用；ICL 侧要换 **F5-TTS**（或给 MambaFlow 加 reference encoder，额外 ~300–600 行）。

---

## 1. 拼接方案（两半）

```
LibriTTS-clean-100 (53.7 h, 7.2 GB, 多说话人；重采样到 32 kHz)
   │
   ├─ [A] VAE：stable-audio-tools 的 Oobleck（MIT，连续 VAE，config 驱动）
   │       32 kHz mono；strides 乘积 = 800/1600/3200/6400；latent_dim = 32/64/128/256
   │       训练：train.py + model_type: autoencoder；encoder+decoder+判别器
   │       产物：latent (d × T) + 解码器
   │
   ├─ [B] latent 提取 + 统计（whitening 用的 mean/std、PR、κ(Σ)）
   │
   ├─ [C] FM：F5-TTS 的 DiT/CFM（MIT），保留 ICL（参考音频+文本 infilling）
   │       输入/输出维度 = d；帧率 = r；解码器 = [A] 的 decoder（不再用 Vocos）
   │       改动：数据管线、CFM 里的 mel_spec 调用、参考特征、解码调用（~200–400 行）
   │
   └─ [D] 每个 checkpoint 评测：WER（Whisper）+ 音色相似度（ECAPA/CAM++）+ latent 几何
```

**为什么 VAE 选 Oobleck 而不是 DAC**：Oobleck 天生连续（VAE bottleneck）、`strides` 和 `latent_dim` 都是构造函数参数、训练脚本 `train.py` 直接把 `model_type` 设成 `autoencoder` 就能训；DAC 原生是 RVQ，要连续化必须绕过 quantizer 改代码。

**为什么 FM 选 F5 而不是 MambaFlow**：F5 自带 ICL（参考音频 + 文本的 infilling，论文 arXiv 2410.06885）且 CFM/DiT 训练代码在 `src/f5_tts/train`；MambaFlow 的 `--d_codec` 和帧率都可配（见 §7），但**没有 ICL**——它只有 146 个预计算 speaker embedding，`inference.py` 的接口是 `speaker_id`，不是参考音频。

---

## 2. 小 VAE 能做到多小：配置与参数量

Oobleck 结构：初 conv → N 个 `EncoderBlock(stride)` → latent 投影；decoder 镜像。`channels` 基数 C 控制宽度，`c_mults` 控制每级通道倍率，`strides` 控制下采样，`latent_dim` 控制 d（彼此解耦）。

**推荐配置（C=32，ELU 激活，单声道）**：`strides` 用嵌套前缀，方便复用（见 §6）：

| 点 | stride_total | r | d | strides（嵌套） | 参数量（enc+dec） |
|---|---|---|---|---|---|
| V1 | 800 | 40 Hz | 32 | `[2,4,5,5,4]` | **10.58 M** |
| V2 | 1600 | 20 Hz | 64 | `+ [2]` | **14.33 M** |
| V3 | 3200 | 10 Hz | 128 | `+ [2,2]` | **18.17 M** |
| V4 | 6400 | 5 Hz | 256 | `+ [2,2,2]` | **22.17 M** |
| V5 | 3200 | 10 Hz | 256 | 同 V3 | **18.50 M** |

（参数量按 `OobleckEncoder/Decoder` 的卷积逐层累加：`ResidualUnit`×3/block + stride conv；未计判别器。C=24 可压到 **5.97–12.60 M**；C=48 是 **23.73–49.38 M**，属于「稳妥」档。）

**一个有利性质**：V1–V4 的 `d × r` 都等于 **1280 维/秒**（32×40 = 64×20 = 128×10 = 256×5），只有 V5 是 2560。也就是说 V1–V4 是**等速率**矩阵，同一套 VAE 宽度/深度能覆盖四个点，成本差异主要来自序列长度而不是容量。

**风险（必须 pilot 验证）**：1280 维/秒的**连续** latent 低于常见语音 codec 的有效维度（EnCodec 48k 是 128d×150 Hz，DAC 44.1k 是 1024d×86 Hz）。V1（40 Hz×32d）和 V4（5 Hz×256d）能不能解码到「WER 可测」是未知数——如果不行，要加宽 C 或提高 d，成本上升。

---

## 3. LibriTTS-clean-100 够不够？

- **够。** train-clean-100 实际是 **53.7 h**（OpenSLR 60，7.2 GB），不是 24–42 h；是 247 speaker 的多说话人集。
- VAE 是自监督重建，54 h 足够学到可测的 latent 几何；24 h 也能跑，但说话人/录音条件更单一，latent 统计会有偏。
- 同一个 54 h 也够 FM 的 ICL 训练（多说话人、有参考音频可抽）。
- 建议：**VAE 用全量 54 h**；FM 先用 clean-100 的 90/10 划分跑 pilot，不够再上 LibriTTS 全量 585 h（75 GB，磁盘要另算）。

---

## 4. 训练成本（决定性数字）

### 4.1 单点 VAE

- 数据：54 h @ 32 kHz；crop 2 s、batch 16 → 每步 32 s 音频；54 h = 194,400 s → **6,075 步/epoch**。
- 步数：**50k ≈ 8 epochs，100k ≈ 16 epochs**（够不够要 pilot；DAC 的生产配置是 250k 步，但它有 20+ 数据集）。
- 每步时间：**估 0.3–0.8 s**（依据：DAC 76 M / 201k samples/step ≈ 0.43 s/step 的公开消融，按「参数量 × 每步样本数」缩放到 10–22 M / 1.024M samples/step；**不是实测**）。
- 单点：**50k 步 ≈ 4–11 h；100k 步 ≈ 8–22 h**。

| 点 | 参数量 | 100k 步（估） | 50k 步（估） |
|---|---|---|---|
| V1 (40 Hz, 32) | 10.58 M | 8–22 h | 4–11 h |
| V2 (20 Hz, 64) | 14.33 M | 10–24 h | 5–12 h |
| V3 (10 Hz, 128) | 18.17 M | 12–28 h | 6–14 h |
| V4 (5 Hz, 256) | 22.17 M | 14–32 h | 7–16 h |
| V5 (10 Hz, 256) | 18.50 M | 12–28 h | 6–14 h |

### 4.2 五个点怎么省（关键）

1. **V3 → V5（同 stride，只换 d）**：除 encoder 最后一层（→latent 投影）、decoder 第一层（latent→）和 bottleneck 的 mean/logvar 头之外，**全部权重可直接复制**。V5 只需 20–40% 步数微调 → 从 12–28 h 降到 **3–8 h**。
2. **嵌套 strides（V1 → V2 → V3 → V4）**：`strides` 设计成前缀 + 末尾追加 `[2]`，新增的 block 都在**低分辨率端**（便宜），而高分辨率端的 encoder 前几层、decoder 后几层**权重可直接复用**。建议**先训 V1（40 Hz，最长序列、最贵）**，再向下扩展——新增的低分辨率 block 训练成本低，共享的高分辨率 block 已经训好。每个新点按 40–60% 步数微调。
3. **不建议**「先训低分辨率再 init 高分辨率」：高分辨率那端要新增昂贵的早期 encoder / 晚期 decoder block，省不了多少；反向（高→低）更划算。

### 4.3 五个点总成本

| 方案 | VAE 总成本（100k 步基准） |
|---|---|
| 各训各的（naive） | 56–135 h |
| V5 复用 V3 | 47–115 h |
| 再叠加嵌套复用（V2–V4 从 V1 扩展） | **≈ 25–75 h**（1–3 天单卡） |

### 4.4 FM 那半（也按点重复）

- F5 Small 结构（768d/18L，≈160 M）或缩到 512d/12L（≈60 M）（两款参数量按结构推算）；输入 latent d、帧率 r。
- 100k steps 估算：60 M × 8k latent tokens/step → **3–5 h**；160 M × 16k tokens → **17–28 h**（FLOPs 外推，依据 F5 论文 100k updates≈8 h on 8×H100、以及 6·P·B·T）。
- 每个 VAE 点都要一个 FM → 5 个点 **15–140 h**，取决于选 60 M 还是 160 M、50k 还是 100k 步。V3→V5 也可复用大部分 FM 权重（只换输入/输出投影）。
- 结论：**FM 侧的总成本可能和 VAE 侧同量级，甚至更高**；如果额度紧，先用 60 M + 50k 步跑通矩阵，再挑点加长。
- 成本不是主要疑问：MambaFlow 已经证明 **19.95 M 的 FM 在 42 h 数据、4 GB 卡上 189,738 步收敛**（README；按 FLOPs 估 3–8 h）——真正的问题是它**没有 ICL**，不是训不动。

### 4.5 依据说明

- 参数量：按 `stable_audio_tools/models/autoencoders.py` 的 `OobleckEncoder/OobleckDecoder/EncoderBlock/DecoderBlock/ResidualUnit` 逐层计算（本机算式，未加载权重）。
- 步时：DAC 论文（arXiv 2306.06546）公开消融「batch 12 × 250k iters ≈ 30 h 单卡」→ 0.43 s/step；按参数量与每步样本数线性缩放，得到 0.3–0.8 s/step。**这是估算，不是实测**；真实步时受判别器、数据加载、GPU 型号影响很大。
- FM 步时：F5 论文「100k updates ≈ 8 h on 8×H100，batch 307,200 frames」→ 按 6·P·B·T 缩到单卡 60M/8k tokens 与 160M/16k tokens。

---

## 5. 拼接要写多少代码

| 部分 | 内容 | 估计 |
|---|---|---|
| VAE 训练 | stable-audio-tools 原样用，只写配置（strides/latent_dim/sample_rate/audio_channels） | **0 行**（config） |
| latent 提取 + 统计 | 用 VAE encoder 跑 54 h，存 (d×T) + mean/std + PR/κ(Σ) | ~100–150 行 |
| FM 数据管线 | 把 F5 的 mel 数据集换成 latent 数据集（含参考音频的 latent 切段） | ~100–200 行 |
| FM 模型接口 | `CFM(num_channels=d)` 可传；改 `forward` 里的 `mel_spec` 调用与参考特征（`cfm.py:57-58/107/245`） | ~50–100 行 |
| 解码/推理 | Vocos → VAE decoder 包装；采样入口 | ~50 行 |
| 评测 | WER（faster-whisper）+ 音色（ECAPA/CAM++）+ latent 几何 | ~100 行（可复用我们 AVQC 的） |
| **合计** | | **~400–600 行**（不含调试） |

---

## 6. FM 头的 latent 维度/帧率可配吗？

### MambaFlow（已核代码）

- **d 可配**：`TTSTraining.py --d_codec`（默认 64）；`TTS_model.py:58` `d_codec` → `self.decoder = MambaDecoder(d_in=d_codec+d_enc, d_out=d_codec)`；`mamba_decoder.py` 的 `forward_velocity` 文档写「64D or 256D」；mean/std 由 `TTSDatasetModule` 按 `target_dim` 找 `latent_mean_{d}.npy` / `latent_mean.npy`。
- **r 可配（数据侧）**：模型里没有 25 Hz 常量；`TTSDatasetModule` 读预提取 latent + 每音素帧数，帧率由数据决定。换 r 要重算 MFA 对齐的帧数与 latent。
- **ICL：不支持**。README「Closed-Set Multi-Speaker Only (No Zero-Shot Voice Cloning)」；`inference.py` 只收 `speaker_id`（146 个预计算 embedding），没有参考音频入口。
- 结论：**MambaFlow 能接自定义 latent（d/r 都行），但接不上 ICL**；要用它就得自己加 reference encoder（估 300–600 行），否则只能当「FM 训练成本参照」。

### F5-TTS（ICL 侧）

- ICL：✅ 参考音频 + 文本 infilling；训练代码在 `src/f5_tts/train`。
- d：`CFM(num_channels=...)` 可传（`cfm.py:57-58`）；但 `forward` 里 `inp = self.mel_spec(inp)`（`:245`）、参考 `cond = self.mel_spec(cond)`（`:107`）要换成 VAE encode。
- r：由 latent 的帧率决定（模型只看到序列长度），数据侧控制。
- 结论：**可接，但要改 ~200–400 行**（数据/接口/解码），不是 config。

---

## 7. 结论与下一步

**一句话：在额度内做得完的前提是 pilot 过关；现在差一个数——小 VAE 的实测步时与重建可懂度。**

具体判定：

- 如果 pilot 的 VAE 步时落在 **0.3–0.8 s/step**，五个点 ≈ **25–75 h**（复用后），加 FM 五点在 60 M/50k 步下 ≈ **8–25 h**，**总 ~35–100 h（1.5–4 天单卡）→ 做得完**。
- 如果步时 >1.5 s/step（判别器/数据加载拖慢），五个点就 **>150 h**，加 FM 会超过一周 → **做不完**，必须减点（先只做 V1/V3/V5）或上第二张卡。
- 如果 1280 维/秒的 latent 解码 WER 不过关（V1/V4 风险最高），矩阵本身要改配置 → 这不是成本问题，是设计问题。

**建议的 pilot（都在额度内、各 1–2 h）**：
1. 用 Oobleck C=32/V1 配置跑 **5k 步**（约 0.5–2 h），量 s/step + 看重建 mel-L1/SNR；
2. 用 Whisper 测 20 条解码音频的 WER，确认「1280 维/秒」是否可懂；
3. 用 F5 Small 在 54 h 上跑 **2k 步**，量 ICL 训练的 s/step 与 loss 趋势；
4. 三个数出来，成本区间就能从「25–75 h」收窄到 ±20%。

---

## 8. 证据索引

- Oobleck：`stable-audio-tools/stable_audio_tools/models/autoencoders.py`（`OobleckEncoder` :659、`OobleckDecoder` :694、`EncoderBlock` :606、`DecoderBlock` :626）；`blocks.py`（`ResidualUnit` :42）；README（`model_type: autoencoder`）。MIT。
- 参数量：本机按上述结构逐层累加（C=32/24/48 × 5 个 stride/d 点），未加载权重。
- DAC 成本锚：arXiv 2306.06546（76 M；batch 12 × 250k iters ≈30 h 单卡；0.38 s 片段）。
- F5-TTS：`src/f5_tts/model/cfm.py:57-58/107/245`；`src/f5_tts/configs/F5TTS_v1_Small.yaml`（768d/18L）；论文 arXiv 2410.06885（1.2M updates、8×A100 一周以上；100k updates≈8 h on 8×H100）。
- MambaFlow：`TTSTraining.py --d_codec`；`TTS_model.py:58`；`mamba_decoder.py`（`d_in=d_codec+d_enc`、`d_out=d_codec`）；`TTSDatasetModule.py`（latent/mean/std 按 target_dim）；`inference.py`（`speaker_id`，无参考音频）；README（closed-set，无 zero-shot）。
- 数据：LibriTTS train-clean-100 53.7 h / 7.2 GB（OpenSLR 60）；LibriTTS-R clean-100 53.6 h / 7.6 GB（OpenSLR 141）。
- 6 条硬约束逐条打勾：见 `docs/zero-shot-baseline-feasibility-2026-12-09.md` §7。
