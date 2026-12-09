# 小资源「从零训」基线调研（v2 · 2026-12-09）

> 新口径：**判据不是「有没有预训练权重」，而是「VAE 和生成模型能不能在单卡 24 GB、小时级预算内从零训到能用」**；生成模型必须是 **ICL / zero-shot TTS**（带参考音频），因为每个 checkpoint 都要测 WER 与音色。
> 只调研 + 估算：**没下权重、没下数据、没跑训练、没调 API**。所有成本标注「文档值」或「估算值」及依据。

---

## 0. 一句话结论

**没有。** 核过的 5 个 ICL TTS（F5-TTS / E2-TTS / CosyVoice 2 / Fish-Speech / XTTS）里，**没有一个同时满足「VAE 可训 + FM 可训 + ICL」**：F5/E2 根本没有 VAE（mel + 预训练 vocoder），CosyVoice 2 的 tokenizer 是冻结的 25 Hz 语义 tokenizer（训练数据 21 万小时，仓库只做推理），Fish-Speech 与 XTTS 有可训的 VQ 码本但生成器是 **AR 不是 FM**。架构最接近的是 MegaTTS3（WavVAE + CFM + ICL），但它**不公开 WavVAE encoder 权重、仓库没有任何训练代码**，无法作为基线。

**最小可行替代**：自拼「DAC 式小 VAE（约 10–30 M，r=50 Hz、d=64/128）+ 改到 latent 的 F5 式 DiT（约 60–160 M，保留 ICL）+ VAE decoder 当 vocoder」，数据 LibriTTS-clean-100（53.7 h / 7.2 GB）。单卡 24 GB 的估算：
- **最小配置**（10–15 M VAE + 60 M FM，100–200k steps）：**≈12–20 h**；
- **稳妥配置**（20–30 M VAE + 160 M FM）：**≈30–70 h（1–3 天）**。

「能用」未经训练验证；**严格「几小时」内同时训出 VAE + FM + ICL：没有可行方案。**

---

## 1. 候选表（按用户名单，逐条核过）

| 候选 | 自带 VAE/tokenizer？可训？ | 生成器是 FM？ | ICL / zero-shot？ | 参数量 | 训练数据（公开可拿的部分） | 从零训成本（文档值/估算） | 一句话结论 |
|---|---|---|---|---|---|---|---|
| **F5-TTS** | **没有 VAE**：100-dim log-mel @24 kHz、hop 256（93.75 Hz）+ 预训练 Vocos | ✅ DiT + CFM | ✅ 参考音频 + 文本 | 336 M（Base）；Small 配置 768d/18L/12heads（≈160 M，按结构推算） | Emilia 过滤后 ≈95k h（HF 公开，体量数百 GB～TB） | 文档：1.2 M updates、batch 307,200 frames、**8×A100 80G 训练一周以上**；100k updates ≈8 h on 8×H100。单卡 24 GB 用 Small + 54 h 数据：**估 5–25 h/100k steps**（FLOPs 外推） | FM+ICL 有，**VAE 轴做不了** |
| **E2-TTS** | **没有 VAE**：100-dim log-mel @93.75 Hz + 预训练 vocoder | ✅ Flat-UNetT + CFM | ✅ | 335 M；Small 768d/20L/ff4（≈170 M 推算） | Libriheavy 50k h（+ 私有数据） | 文档：800k updates、batch 307,200 frames；未给硬件。单卡不可行（数据 50k h 起） | 同 F5，**无 VAE** |
| **CosyVoice 2** | **tokenizer 冻结**：S3 语义 tokenizer，**25 Hz**、FSQ；仓库用 `speech_tokenizer_v1.onnx` 推理，训练脚本只训 `llm / flow / hifigan` | ✅ CFM（在 **50 Hz mel** 上） | ✅ | Qwen2.5-0.5B LLM + CFM（参数量未公开）+ HiFiGAN，总 ≈0.6–0.7 B | tokenizer 训练数据 110,884 h 中文 + 99,918 h 英文（论文 Table 2）；主模型数据量级 10 万小时 | 单卡不可行（0.5B LLM + 十万小时） | FM+ICL 有，**tokenizer 不可训、且无重建 decoder** |
| **Fish-Speech** | FFGAN / GFSQ 码本（codec 侧） | ❌ **Dual-AR**（不是 FM） | ✅ | 0.5B 级 LLM + FFGAN | 720,000 h 多语 | 单卡不可行 | **生成器不是 FM**，直接不满足 |
| **XTTS v2** | VQ-VAE **13 M**、21.53 Hz、8192 codes（可训？代码有层实现，**训练配方未公开**） | ❌ GPT-2 **AR**（443 M） | ✅ | 13 M VQ-VAE + 443 M GPT-2 + vocoder | 公开 + 内部混合（未给总量） | 论文：4×A100；单卡不可行 | VAE 小、但**生成器 AR 且训练配方缺失** |
| **MegaTTS3**（架构最接近） | ✅ WavVAE：24 kHz → **25 Hz** latent + 解码器 | ✅ CFM DiT | ✅ | LLM + DiT（未给全量参数） | 无训练数据/无训练代码 | 不可训练 | **架构完全吻合，但 encoder 权重不公开、无训练代码** |
| **VoxCPM2**（补充） | ✅ AudioVAE V2（64d，16 kHz→48 kHz） | ✅ LocDiT（FM） | ✅ | 2 B | 200 万小时（私有） | 只能微调 | VAE 训练代码不在仓库、2 B、数据私有 |
| **DAC**（VAE 侧参考） | ✅ 76 M codec，44.1 kHz mono，1024d @86.13 Hz | ❌ 无生成器 | ❌ | 76 M | 任意音频（7 数据集） | **文档：batch 12 × 250k iters ≈30 h 单卡**（0.38 s 片段消融） | **VAE 侧唯一有完整训练脚本且成本可算的** |

> 关键区别：**「有 VAE 模块」≠「VAE 可训」**。F5/E2 连 VAE 都没有；CosyVoice2 是冻结语义 tokenizer（没有重建 decoder，无法算重建指标）；Fish/XTTS 有码本但生成器不是 FM；MegaTTS3/VoxCPM2 架构对但训练不可复现。

---

## 2. 三个问题，直接回答

### Q1：VAE 能不能从零训出来？

**在 ICL TTS 项目里：不能。** 五个候选的 VAE/tokenizer 没有一个是「随项目开源、可训练、且有重建 decoder」的：

- F5 / E2：**没有 VAE**，输入是固定 STFT 的 100-dim mel，声码器是预训练 Vocos。mel 不是学出来的 latent，(d, r) 只是 STFT 参数。
- CosyVoice 2：tokenizer 是 **25 Hz FSQ 语义 tokenizer**（S3），仓库里只有 `speech_tokenizer_v1.onnx` 推理路径；训练数据 21 万小时（论文 Table 2），即使有代码也不现实。
- XTTS：VQ-VAE **13 M**、21.53 Hz、8192 codes，论文给了结构；`TTS/tts/layers/xtts/dvae.py` 有层实现，但**没找到训练配方**（`recipes/xtts_v2` 不存在）。它是在 mel 上做 VQ，不是波形 VAE。
- Fish-Speech：FFGAN/GFSQ 是码本/声码器侧，生成器 dual-AR；即使码本可训，也不满足 FM。

**能从小资源从零训的 VAE，只在 codec 项目里**：

| 方案 | 参数量 | 文档训练成本 | 可行性 |
|---|---|---|---|
| **DAC**（`descriptinc/descript-audio-codec`，MIT，`scripts/train.py`） | **76 M**（22 M enc + 54 M dec） | batch 12 × **250k iters ≈ 30 h 单卡**（0.38 s 片段，论文 arXiv 2306.06546） | ✅ 最现实的 VAE 训练基线 |
| XTTS VQ-VAE | 13 M | 无公开训练配方 | ⚠️ 只能读代码 |
| Stable Audio VAE | 156 M | **183 h + 273 h × 32×A100 ≈ 1.46 万 A100·h**（arXiv 2407.14358） | ❌ 太贵 |
| WavTokenizer（VQ-GAN） | ckpt 1.58 GB | 仓库有训练代码（判别器/实验），无公开时长 | ⚠️ 离散单码本，不是连续 VAE |

**结论**：VAE 从零训「可行」的量级是 **15–30 M、单卡 8–30 h**（DAC 式，24 kHz mono，r=50 Hz，d=64/128），但**没有任何 ICL TTS 项目自带这个 VAE 的训练脚本**。

### Q2：生成模型能不能从零训出来？而且必须是 ICL？

**有代码、能训的**：F5-TTS（DiT+CFM，Small 768/18）、E2-TTS（UNetT+CFM，Small 768/20）、CosyVoice 2（CFM + LLM，仓库有 `cosyvoice/bin/train.py` 与 LibriTTS `run.sh`，但 tokenizer 冻结、LLM 0.5B）。三者都支持 ICL。

**但成本不是「小时级」**：

- F5 Base：**1.2 M updates、8×A100 80G、超过一周**（论文 §4）；100k updates ≈8 h on 8×H100。Small 配置在 LibriTTS 585 h 上 686 epochs（`F5TTS_v1_Small.yaml`），折算单卡 24 GB 仍是**数天**。
- E2：800k updates、batch 307,200 frames（论文），数据 50k h 起，单卡不可行。
- CosyVoice 2：0.5B LLM + 十万小时数据，单卡不可行。

**可行的最小 FM**：把 F5 的 DiT 缩到 **512d × 12L（约 60 M）或 768d × 18L（约 160 M）**，数据换 **LibriTTS-clean-100（53.7 h）**，保留 ICL 条件（参考音频 + 文本）。按 FLOPs 外推（6·P·B·T，T=latent 帧数），100k steps：
- 60 M × 8k tokens/step → **≈0.12–0.19 s/step → 3–5 h/100k**；
- 160 M × 16k tokens/step → **≈0.6–1.0 s/step → 17–28 h/100k**。
收敛步数未知（100–300k），所以 **FM 侧约 4–30 h**，是「小时级到一天」之间。

### Q3：好不好改造成不同 (d, r)？

**只有 VAE 路线有这个问题；F5/E2/CosyVoice 的「r」是固定的。**

| 方案 | r（下采样率/帧率）旋钮 | d（latent 通道）旋钮 | 改动量 |
|---|---|---|---|
| **DAC** | `encoder_rates` 的乘积 = hop；如 `[2,4,8,8]`→512，24 kHz 下 46.9 Hz；`[2,4,6,10]`→480 → **50 Hz** | `latent_dim`（默认 `encoder_dim × 2^len(rates)`，可显式覆盖） | **改 config 两行**；decoder `decoder_rates` 反向对齐；quantizer / FM 输入维度跟着改（再一行） |
| **Oobleck / stable-audio-tools** | `strides` 乘积 | `latent_dim` | config 两行；同一套代码 |
| F5 / E2（mel） | `mel_spec.hop_length` | `n_mel_channels` | config 一行，**但**它是固定 STFT + 预训练 Vocos；改了要重训 vocoder，且没有「学出来的 latent」 |
| CosyVoice 2 | 固定 25 Hz token（FSQ）、50 Hz mel | 无 | **没有旋钮**（tokenizer 冻结） |
| XTTS VQ-VAE | 21.53 Hz 固定（mel hop） | codebook 8192 | 无训练配方 |
| MegaTTS3 / VoxCPM2 | 25 Hz / 64d 固定 | — | 不可训 |

**结论**：真正能当「V1–V5 (d, r) 扫描」基座的只有 **DAC/Oobleck 这类自编码器**；F5/E2 只能扫 mel 的 (hop, n_mels)，CosyVoice 完全不能扫。DAC 的 (d, r) 是 **config 级**：`r = ∏encoder_rates`、`d = latent_dim`，decoder rates 镜像；不需要重写结构，但改完必须重新训 VAE + 改 FM 的输入维度。

---

## 3. 最小可行替代方案（推荐）

```
LibriTTS-clean-100 (53.7 h, 7.2 GB, OpenSLR 60)
        │
        ├─► [1] 小 VAE 从零训：DAC 式，24 kHz mono，r=50 Hz，d=64/128，15–30 M
        │       训练脚本：descriptinc/descript-audio-codec/scripts/train.py（MIT）
        │       成本：8–15 h（按 DAC 76 M/250k iters≈30 h 外推，1–2 s 片段、batch 16）
        │       产物：encoder/decoder + latent 统计（PR、κ(Σ) 直接可算）
        │
        ├─► [2] latent 提取：54 h 音频 → ≈9.7 M 帧 × d（fp32 约 2.5–5 GB）
        │
        ├─► [3] 小 FM 从零训（ICL）：F5-TTS 的 DiT，512d×12L（≈60 M）或 768d×18L（≈160 M）
        │       输入/输出从 100-mel 换成 d 维 latent；参考音频 → 参考 latent + 文本（保留 F5 的 infilling ICL）
        │       成本：4–30 h（100k steps；按 6·P·B·T 外推）
        │
        └─► [4] 解码：VAE decoder 当 vocoder（不再单独训声码器）
```

**总预算**：单卡 24 GB，**最小配置 ≈12–20 h，稳妥配置 ≈30–70 h（1–3 天）**；压到极限（10 M VAE + 30–60 M FM + 20 h 子集）约 **8–12 h**，但属于玩具级、需 pilot 验证。**这不是「几小时」，但比任何现成项目（数天到数周）都小一个量级。**

**为什么不用现成项目拼**：
- F5-TTS 直接可用，但它是 mel，没有 VAE 轴——等于放弃用户要的 (d, r) 扫描。
- CosyVoice 2 的 FM 可训，但 tokenizer 冻结、25 Hz 固定——同样做不了 (d, r)。
- MegaTTS3 架构完全对，但 encoder 权重与训练代码都不给——不能作为可复现基线。

**数据**：LibriTTS-clean-100 是 ICL 的最小可用集（多说话人、53.7 h、7.2 GB）；LJSpeech（2.6 GB/24 h）单说话人，**不能做 ICL**（没有未见说话人可测音色）。若预算允许，LibriTTS 全量 585 h（75 GB）更稳但磁盘吃紧。

---

## 4. 如果「小时级」是硬指标

按严格「≤8 h 同时训出 VAE+FM+ICL」：**没有可行方案**。三条降级路径：

1. **放弃 VAE 轴**：直接 F5-TTS Small 在 LibriTTS-clean-100 上训 mel（无 VAE），成本估 5–25 h/100k steps——满足「小时级」的概率最高，但 (d, r) 扫描只能改 STFT，且不是学习 latent。**这是「项目能做但研究问题变味」的路径。**
2. **放弃 ICL**：单说话人 LJSpeech + 小 VAE + 小 FM 可以压到 ~10 h，但每个 checkpoint 无法测未见说话人的 WER/音色，与用户要求冲突。
3. **接受「玩具级」质量**：10 M VAE + 30 M FM + 20 h 子集，约 8–12 h；能不能「用」需要 pilot 验证，不能先承诺。

---

## 5. 证据索引

- F5-TTS：仓库 `SWivid/F5-TTS`（`src/f5_tts/configs/F5TTS_v1_Base.yaml`、`F5TTS_v1_Small.yaml` 768d/18L）；论文 arXiv 2410.06885（336 M、95k h Emilia、1.2M updates、8×A100 80G 一周以上、100k updates≈8 h on 8×H100、mel 100@24k hop256）；代码 MIT，权重 CC-BY-NC。
- E2-TTS：论文 arXiv 2406.18009（335 M、Libriheavy 50k h、800k updates、batch 307,200 frames、zero-shot）；`src/f5_tts/configs/E2TTS_Small.yaml`（768d/20L/ff4）。
- CosyVoice 2：仓库 `FunAudioLLM/CosyVoice`（`cosyvoice/bin/train.py`、`examples/libritts/cosyvoice/run.sh`，stage 2 用 `speech_tokenizer_v1.onnx`，训练只含 `llm/flow/hifigan`）；论文 arXiv 2412.10117（tokenizer 25 Hz FSQ、mel 50 Hz、Qwen2.5-0.5B、tokenizer 训练数据 110,884 h 中文 + 99,918 h 英文）。
- Fish-Speech：论文 arXiv 2411.01156（Dual-AR、FFGAN/GFSQ、720,000 h）；仓库 `fishaudio/fish-speech`。
- XTTS：论文 arXiv 2406.04904（VQ-VAE 13 M、21.53 Hz、8192 codes、GPT-2 443 M、4×A100）；仓库 `coqui-ai/TTS`（`TTS/tts/layers/xtts/dvae.py` 存在，未见 XTTS 训练配方）。
- MegaTTS3：仓库 `bytedance/MegaTTS3`（WavVAE 24 kHz→25 Hz、CFM DiT；README 明说 **encoder 参数不上传**、只有预提取 latent 可用；无训练代码）。
- VoxCPM2：仓库 `OpenBMB/VoxCPM`（AudioVAE V2 + LocDiT、2 B、Apache-2.0、只有 finetune 脚本）。
- DAC：论文 arXiv 2306.06546（76 M；batch 12 × 250k iters ≈30 h 单卡；0.38 s 片段）；仓库 `descriptinc/descript-audio-codec`（`scripts/train.py`、`train_no_adv.py`，MIT）。
- Stable Audio VAE：论文 arXiv 2407.14358（156 M；183 h + 273 h × 32×A100）。
- 数据：LJSpeech 2.6 GB / 24 h（keithito.com）；LibriTTS train-clean-100 7.2 GB / 53.7 h、全量 75 GB / 585 h（OpenSLR 60）；LibriTTS-R clean-100 7.6 GB（OpenSLR 141）。

---

## 6. 未核实 / 风险

- **「能用」没有定义**：上面所有训练时长都是「跑到某个 checkpoint」的估算，不是「WER/音色达标」的实测；必须先用 1–2 h 做 pilot（测 s/step、看 loss/样本）才能把区间收紧。
- F5 Small 的参数量是按结构推算（768d×18L、ff_mult 2、ConvNeXt 4 层），不是加载实测；E2 Small 同理。
- DAC 的 30 h 是 76 M/44.1 kHz/0.38 s 片段；换成 24 kHz/1–2 s 片段后步时不同，§3 的 8–15 h 是外推。
- XTTS VQ-VAE 是否有可复现训练脚本未完全排除（仓库未找到 recipe，但不能证明作者从未发布）。
- Fish-Speech 的码本/FFGAN 是否可训未深挖——它的生成器是 AR，已经不满足 FM，深挖无意义。

---

## 7. 6 条硬约束复核（W241）

> 研究员给的 6 条是**选型门槛**，任一不满足 = 不能选。本节在上文基础上逐条打勾，不重写前文。
> 先做一个换算：**`stride_total ∈ {800, 1600, 3200, 6400}` ↔ `r ∈ {40, 20, 10, 5} Hz` 只在 32 kHz 采样率下成立**（800×40=32000）。24 kHz 素材要打这些点需先重采样到 32 kHz，或把 stride 改成 {600, 1200, 2400, 4800}。下文按 32 kHz 口径判。

### 7.1 逐条打勾表

| 候选 | 1 VAE 可训（源码可改） | 2 stride_total ∈ {800,1600,3200,6400} | 3 d ∈ {32,64,128,256} | 4 连续 latent | 5 有 latent 解码器 | 6 ICL 生成器可训 + 能换 latent | 过几条 |
|---|---|---|---|---|---|---|---|
| **F5-TTS** | ❌ 没有 VAE（mel） | ❌ mel hop 256（93.75 Hz） | ❌ `n_mel_channels: 100` 固定 | ❌ 固定 STFT，不是学习 latent | ❌ Vocos 解 mel，不是 latent | ⚠️ ICL/CFM 可训；换 latent 要改数据/模型/解码 | **0/6** |
| **E2-TTS** | ❌ 没有 VAE（mel） | ❌ 同上 | ❌ 同上 | ❌ 同上 | ❌ 同上 | ⚠️ 同上（UNetT） | **0/6** |
| **CosyVoice 2** | ❌ tokenizer 冻结 ONNX | ❌ 25 Hz 固定 | ❌ FSQ 固定 | ❌ 离散 token | ❌ tokenizer 无重建 decoder | ⚠️ CFM+ICL 可训；输入是 token+mel，换连续 latent 要重写接口 | **0/6** |
| **Fish-Speech** | ❌ 不是 VAE（FFGAN/GFSQ 码本） | ❌ 码本帧率固定 | ❌ 离散 FSQ/GFSQ | ❌ 离散 | ⚠️ FFGAN 能合成波形，但不是连续 latent 解码 | ❌ dual-AR，不是 FM | **0/6** |
| **XTTS v2** | ❌ VQ-VAE 13M 有层代码，**训练配方未找到** | ❌ 21.53 Hz 固定（mel 域） | ❌ 8192 codes 离散 | ❌ 离散 VQ | ⚠️ HiFiGAN 声码器；不是波形 latent 解码 | ❌ GPT-2 AR，不是 FM | **0/6** |
| **MegaTTS3** | ❌ 无训练代码；**encoder 权重不公开** | ❌ 25 Hz 固定 | ❌ 无配置 | ✅ WavVAE 连续（但不可训/不可编码） | ✅ decoder 权重在，但 encoder 缺失 → 不能编码新音频 | ⚠️ CFM+ICL 架构有，训练缺失 | **0/6（可用）** |
| **VoxCPM2** | ❌ 只有 AudioVAE 模块+权重，无 VAE 训练脚本 | ❌ `encoder_rates=[2,5,8,8]` 在代码里但无训练配置 | ❌ `latent_dim=64` 固定 | ✅ 连续 | ✅ 有 | ⚠️ LocDiT+ICL；只有 finetune，换 latent 要重训 | **0/6** |
| **DAC**（VAE 侧） | ✅ `scripts/train.py` / `train_no_adv.py` | ✅ `encoder_rates` 乘积=hop，可组 800/1600/3200/6400（32k） | ✅ `latent_dim` 参数可设 | ⚠️ 原生 RVQ 离散；连续需绕过 quantizer（改代码 ~50 行） | ✅ `decoder` | n/a（无生成器） | **4✅ + 1⚠️** |
| **stable-audio-tools Oobleck**（VAE 侧） | ✅ `train.py` + `model_type: autoencoder` | ✅ `OobleckEncoder(strides=[...])`，乘积可设 | ✅ `latent_dim` 独立可设 | ✅ VAE bottleneck（连续） | ✅ `OobleckDecoder` | n/a | **5/5（VAE 侧）** |
| **F5-TTS**（只当生成侧） | n/a | n/a | n/a | n/a | n/a | ⚠️ ICL/CFM 可训 ✅；换 latent 需改 ~250–400 行 | **6=⚠️** |

### 7.2 每条判据的证据（字段名 / 文件）

**1）VAE 可训**
- F5/E2：配置只有 `mel_spec` + `vocoder`，没有 autoencoder 模块（`F5TTS_v1_Base.yaml`、`E2TTS_Base.yaml`）。
- CosyVoice2：`examples/libritts/cosyvoice/run.sh` stage 2 用 `--onnx_path $pretrained_model_dir/speech_tokenizer_v1.onnx` 提 token；stage 5 训练循环只含 `for model in llm flow hifigan`，**tokenizer 不参与训练**。
- Fish：FFGAN/GFSQ 是码本/声码器侧，生成器 dual-AR（论文 arXiv 2411.01156）。
- XTTS：`TTS/tts/layers/xtts/dvae.py` 有 VQ-VAE 层；`recipes/xtts_v2` / `train_xtts.py` 未找到（论文只给 4×A100 训练事实）。
- MegaTTS3：README 明说 WavVAE encoder 参数不上传，仓库无训练代码。
- VoxCPM2：仓库只有 `src/voxcpm/modules/audiovae/audio_vae.py` / `audio_vae_v2.py` 模块，训练入口是 `scripts/train_voxcpm_finetune.py`（微调，不是 VAE 训练）。
- DAC：`descript-audio-codec/scripts/train.py`、`train_no_adv.py`；`DAC.__init__(encoder_rates, decoder_rates, latent_dim, ...)`。
- Oobleck：`stable-audio-tools` README「model_type … `autoencoder`」；`stable_audio_tools/models/autoencoders.py::OobleckEncoder/OobleckDecoder`。

**2）stride_total 可设**
- Oobleck：`OobleckEncoder(strides=[2,4,8,8], c_mults=[1,2,4,8], latent_dim=32)`；`for i in range(depth-1): EncoderBlock(stride=strides[i])`。**`strides` 是构造函数参数**；改乘积 = 改 config 列表，decoder 用同一 `strides` 反向。注意 `c_mults` 长度必须是 `len(strides)+1`，要加下采样级就同时加一级通道。
- DAC：`hop_length = np.prod(encoder_rates)`（`dac/model/dac.py`）；`encoder_rates`/`decoder_rates` 是构造函数参数，config 级。
- EnCodec：HF config 有 `upsampling_ratios`，但**训练代码未开源**，不满足 1。
- VoxCPM AudioVAE：`AudioVAEConfig.encoder_rates=[2,5,8,8]` 在代码里，但没有训练配置/脚本，不满足 1。
- XTTS VQ-VAE / MegaTTS3：帧率由 mel/固定结构决定，无 stride 旋钮。

**3）d 可设**
- Oobleck：`latent_dim` 是 encoder/decoder 的独立参数（最终 `WNConv1d(..., out_channels=latent_dim)`），与 strides 解耦。
- DAC：`latent_dim` 参数（默认 `encoder_dim * 2**len(encoder_rates)`，可显式覆盖）。
- F5/E2：`n_mel_channels: 100`，不是 latent 通道；CosyVoice FSQ 固定；XTTS 8192 codes。

**4）连续 latent**
- Oobleck：`VAEBottleneck`（对角高斯，KL 项），连续。
- DAC：`ResidualVectorQuantize` 原生离散；`encoder(x)` 的连续 `z` 可以绕过 quantizer 直接喂 `decoder(z)`（`DAC.decode(z)` 接受任意 z），但训练脚本默认带 VQ，**要连续得改代码**。
- CosyVoice/Fish/XTTS：离散 token/codes，且没法按 d 连续缩放。

**5）有 latent 解码器**
- Oobleck/DAC：有 `OobleckDecoder` / `DAC.decoder`，输入 latent → 波形。
- VoxCPM2：有 AudioVAE decoder，但 VAE 不可训。
- MegaTTS3：decoder 权重在，但 encoder 缺失，无法对新音频编码。
- F5/E2：Vocos 是 mel→波形，不是 latent 解码。

**6）ICL 生成器可训 + 能换 latent**
- F5/E2：ICL（参考音频+文本的 infilling）与 CFM 训练代码在（`src/f5_tts/train`）；但输入被 `mel_spec` 固定为 100 维 mel（`src/f5_tts/model/cfm.py:57-58` `num_channels = default(num_channels, self.mel_spec.n_mel_channels)`；`:245` `inp = self.mel_spec(inp)`）。换 latent 需要改：数据管线（mel→VAE encode）、模型 I/O 维度（`num_channels=d` 可传，但 forward 里的 mel 变换要换）、参考音频特征（`:107` `cond = self.mel_spec(cond)`）、解码器（Vocos→VAE decoder）。**估 200–400 行，不是 config。**
- CosyVoice2：CFM+ICL 可训，但输入是 25 Hz 离散 token + 50 Hz mel；换连续 latent 等于重写 tokenizer/flow 接口。
- Fish/XTTS：生成器是 AR，不是 FM，直接不满足。

### 7.3 一句话结论

**没有任何一个候选能过全部 6 条**；能过 1–5 的只有 **stable-audio-tools 的 Oobleck VAE**（5/5，连续、strides/d 都是 config、训练脚本 MIT），能过第 6 条的只有 **F5-TTS（ICL+CFM 可训）**，但它没有 VAE——所以**必须自己拼**，不存在「点名一个项目」的答案。

### 7.4 最小替代方案（认真版）

**组件 1：VAE = stable-audio-tools 的 Oobleck（MIT）**
- 32 kHz mono；`strides` 按矩阵选（乘积 800/1600/3200/6400），`latent_dim` 按 d 选（32/64/128/256）；
- 连续 VAE（对角高斯），自带 decoder；训练脚本 `train.py` + `model_type: autoencoder`；
- 数据：LibriTTS-R / LibriTTS 重采样到 32 kHz（注意：原库是 24 kHz）；
- 成本：没有现成小配置的公开时长；按 DAC 76M/250k iters≈30 h 外推，**15–30M 模型、50–150k iters、1–2 s 片段 ≈ 8–30 h**（估算，需 pilot 测步时）。

**组件 2：FM = F5-TTS 的 DiT + CFM（MIT）**
- 取 Small 结构（768d/18L，或更小 512d/12L），把输入/输出从 100-mel 换成 VAE latent（d 维、r Hz）；
- ICL 保留 F5 的 infilling：参考音频 → 同一 VAE 编码的参考 latent + 文本；
- 解码：VAE decoder 替代 Vocos；
- 代码量：数据管线（latent 预提取/加载）~100–200 行；模型 I/O 维度 ~20–50 行；ICL 参考特征 ~50–100 行；解码/推理 ~50 行；配置 ~30 行。**合计 ~200–400 行，复用 F5 的 CFM/DiT/trainer，不重写主干。**
- 成本：60M 模型、8k latent tokens/step、100k steps ≈ 3–5 h；160M 模型 ≈ 17–28 h/100k；收敛步数未知（100–300k）→ **4–30 h/100k**。

**总成本**：最小配置（15M VAE + 60M FM）≈ **12–20 h**；稳妥（30M VAE + 160M FM）≈ **30–70 h**（1–3 天）。**严格「几小时」同时训出 VAE+FM+ICL：仍然没有。**

**为什么不用 MegaTTS3**：它是唯一「WavVAE + CFM + ICL」都齐的架构，但 **encoder 权重不公开（README 明确说只给预提取 latent）、仓库无训练代码**——过不了第 1 条，且没法换 (d,r)。

### 7.5 顺带确认：VAE 本来有没有 stride 参数

| VAE | stride 参数 | 改 stride 是 config 还是重搭 |
|---|---|---|
| Oobleck（stable-audio-tools） | ✅ `strides` 列表（encoder/decoder 构造参数） | **config**；注意 `c_mults` 长度 = `len(strides)+1`，decoder 用同一列表反向；加/减级要同时改通道列表 |
| DAC | ✅ `encoder_rates` / `decoder_rates` | **config**；`hop=prod(rates)`；decoder rates 镜像；改 d 时 `latent_dim` 一行 |
| EnCodec | HF config 有 `upsampling_ratios` | 训练代码未开源，不能作为可训基线 |
| VoxCPM AudioVAE | `encoder_rates=[2,5,8,8]` 写在 `AudioVAEConfig` | 代码里可改，**但没有 VAE 训练脚本** |
| XTTS VQ-VAE | 无（mel hop 固定 21.53 Hz） | 重搭（且训练配方缺失） |
| MegaTTS3 WavVAE | 无（25 Hz 固定） | 不可改（无代码） |

**结论**：只有 Oobleck 和 DAC 是「config 里本来就有 stride 和 d 两个旋钮」；Oobleck 还多一个「连续」优势。所以最小替代方案选 Oobleck，不选 DAC（DAC 连续化要改代码）。
