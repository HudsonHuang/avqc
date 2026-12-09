# 编码器候选优先级表（下一批扩展，2026-12-09）

> **状态（2026-12-09 晚）**：P0 + P1 已跑完，结果见 [`docs/p0-p1-codecs-2026-12-09.md`](p0-p1-codecs-2026-12-09.md)；P2 暂缓。

> 目的：在已有 7 个产品口径（H3 / SAO / SA3 / DAC / EnCodec 48k / Hunyuan ×2）之外，补「不同 T、不同 d、不同立体声结构、不同码率」的对照点。
> 排序原则：**能回答什么问题** > 数量。跑一堆同质的没有意义。
> 纪律：只列表与体积/显存核查，**未下任何权重**；本地批等指令后开跑，Colab 批单列。

---

## 0. 本批结论

1. **没有一个候选需要 Colab**：全部权重 ≤1.6 GB，24 GB 显存足够跑编解码与指标。Colab 只对「2 B 级生成式模型（VoxCPM2 / dots.tts）」有意义，不在本批。
2. **性价比最高的 P0 是 Opus / AAC / MP3**：零权重（ffmpeg 内置，本机已确认 `libopus` / `aac` / `libmp3lame` 可用）、零显存、分钟级跑完，直接给出「人类工程 codec 在 128 kbps 是什么水平」的绝对参照。
3. **WavTokenizer 是「极短 T」那一端的关键点**：40 tokens/s、单码本（4096）、24 kHz 单声道；和「短 T 高 d」的 H3（40 Hz × 32d）正好形成对照——两者 T 一样，但一个离散单码本、一个连续 32 维。
4. **EnCodec 32k 是「同族单声道 vs 立体声」的干净对照**：同架构、同 EnCodec 家族，32k mono 约 2.2 kbps vs 我们的 48k stereo 24 kbps。
5. **低码率语音 codec（BigCodec / XCodec / SpeechTokenizer）优先级最低**：16 kHz 单声道、频带上限 8 kHz，对我们关心的立体声与高频只有「下限参照」价值；但成本低（608 MB / 677 MB + 语义模型 / 460 MB + HuBERT），可以作为 P2 补点。

---

## 1. 候选表（按批次）

| 批次 | 候选 | 体积（权重） | 显存需求 | 本地可跑？ | 缺什么模块 | 跑了能回答什么问题 |
|---|---|---|---|---|---|---|
| **P0** | **Opus 128 kbps stereo（48 kHz）** | **0 B**（ffmpeg 内置 `libopus`） | ≈0 | ✅ 本机 `ffmpeg -encoders` 已确认 | 无；需处理 Opus pre-skip（≈6.5 ms，`align_pair` 可吸收） | 成熟工程 codec 在 128 kbps 的参照：立体声、相位、带宽能保住多少？我们的模型差在哪一维 |
| **P0** | **AAC-LC 128 kbps（44.1 kHz）** | **0 B**（ffmpeg 内置 `aac`） | ≈0 | ✅ | 无；AAC 编码器延迟 1024 samples，靠对齐吸收 | 与 Opus 同为「人类工程」但立体声策略不同（M/S 联合编码），相干性/相位是否更稳 |
| **P0** | **MP3 128 kbps（44.1 kHz）** | **0 B**（`libmp3lame`） | ≈0 | ✅ | 无；MP3 576+529 samples 延迟 | 老一代联合立体声（joint stereo）的参照：中高频相干性、side 能量 |
| **P1** | **WavTokenizer 40 Hz（24 kHz mono）** | 1,584,739,132 B（40 Hz 版，HF `novateur/WavTokenizer`，MIT） | 推理 <4 GB | ✅（磁盘 33 GiB 够） | 仓库代码 `jishengpeng/WavTokenizer`（无 pip 包）+ 自定义 decoder | **极短 T + 单码本离散**：40 Hz、4096 码本、24 kHz mono 的往返上界；与 H3（40 Hz × 32d 连续）同 T 不同 d 的对照 |
| **P1** | **EnCodec 32 kHz mono（≈2.2 kbps）** | 235,972,432 B（HF `facebook/encodec_32khz`） | <2 GB | ✅（`transformers.EncodecModel` 已装） | 无 | **同族 mono vs stereo**：同架构、32k mono 2.2 kbps vs 48k stereo 24 kbps，损失里多少来自单声道、多少来自低码率 |
| **P2** | **BigCodec（1.04 kbps，16 kHz mono）** | 637,937,326 B（HF `Alethia/BigCodec`，MIT） | <4 GB | ✅ | 仓库 `Aria-K-Alethia/BigCodec` 的 `inference.py` | 极低码率语音 codec 的底线：1 kbps 单 token/帧，频带与谐波残余多少 |
| **P2** | **XCodec（6 kbps，16 kHz mono）** | 710,180,632 B（`ZhenYe234/xcodec`）+ 语义模型 ≈360 MB | <6 GB | ✅（`transformers.XcodecModel` 已装） | 语义编码器（HuBERT / WavLM） | 语义蒸馏 + 声学码本：重建与高频的代价，这类 tokenizer 适不适合当生成 latent |
| **P2** | **SpeechTokenizer（16 kHz mono，RVQ）** | 481,906,997 B（`fnlp/SpeechTokenizer`）+ HuBERT-base ≈360 MB | <6 GB | ✅ | 仓库 `ZhangXInFD/SpeechTokenizer` + HuBERT 权重 | 语义蒸馏 tokenizer 的重建上界（第一层语义、其余声学）：和 XCodec 同问，但码本结构不同 |
| **跳过** | Mimi | 385 MB（CC-BY-4.0） | — | — | — | 24 kHz **mono** / 12.5 Hz×256d；无立体声、无高频，除非改口径，不跑（沿用旧判） |

> 体积为 HEAD Content-Length 实测；WavTokenizer 的 1.58 GB 是 HF ckpt 原文件（可能含训练态，实际参数量待加载后确认）。XCodec / SpeechTokenizer 需要额外的语义 encoder（HuBERT/WavLM），体积单列。

---

## 2. 运行口径（与现有 7 个产品完全一致）

1. **刺激**：MUSDB 10 首、**10–20 s**；每首与 `data/recon_sa3/<track>/ref.wav` 做逐样本比对，`maxabs ≤ 1e-4`（PCM16 1 LSB）才允许跑；不同源直接失败。
2. **采样率档**：
   - Opus → 48 kHz（源 44.1k，`resample_poly(160/147)`，与 EnCodec/Hunyuan 同档）；
   - AAC / MP3 → 44.1 kHz（不重采样）；
   - WavTokenizer → 24 kHz；EnCodec 32k → 32 kHz；BigCodec / XCodec / SpeechTokenizer → 16 kHz。
   每个档单独出表，**不跨档比较绝对值**。
3. **单声道 encoder 的交付口径**（沿用混元规则）：
   - **交付**：`(L+R)/2` → 单声道编码 → 解码 → 复制成双声道；立体声指标只用于判 `dual_mono`，不参与「立体声好不好」；
   - **逐声道诊断**：L、R 各编一遍再拼回；单独一行、标「诊断，不是交付路径」；
   - 绝不拿逐声道的好成绩冒充交付能力。
4. **对齐**：解码后用 `align_pair` 吸收 codec delay（Opus 6.5 ms / AAC 1024 samples / MP3 576+529 samples），并记录 lag；lag 超过 150 ms 视为实现错误，停跑。
5. **指标**：同一套 `avqc`（mel-L1 / side SNR / 4–8k 相干比 / IPD / 带宽 / dual_mono 等），不另写。

---

## 3. 每个候选回答的问题（为什么值得跑）

| 候选 | 补的是哪一端 | 和现有谁的对照 |
|---|---|---|
| Opus / AAC / MP3 | **工程上界**：不是模型，是人类调了 20 年的 codec | 对照 SAO / SA3（同 44.1k/48k 立体声）；如果 VAE 在这些指标上还不如 128 kbps 的 MP3，差距就是实打实的 |
| WavTokenizer | **T 极短 + d 极低 + 离散**：40 Hz、单码本 | 对照 H3（40 Hz、32d 连续、逐声道）；同 T 下「离散单码本 vs 连续 32 维」的差别 |
| EnCodec 32k | **同族 mono vs stereo**：同架构、单声道、2.2 kbps | 对照 EnCodec 48k 立体声 24 kbps；隔离「单声道」与「低码率」两个因素 |
| BigCodec | **码率下限**：1 kbps、16k mono | 对照 EnCodec 32k（2.2 kbps）：再低一半码率时还剩什么 |
| XCodec / SpeechTokenizer | **语义蒸馏 latent**：语义 encoder + 声学 RVQ | 对照 SAO/SA3 的纯声学 VAE：语义约束对重建/高频的代价 |

---

## 4. 批处理计划与工作量

| 批次 | 内容 | 预估工作量（单卡/本机） |
|---|---|---|
| **P0** | Opus / AAC / MP3，各 10 首 10 s | 编解码秒级 + 分析 ≈3 × 2 min；**先跑** |
| **P1** | EnCodec 32k（236 MB）+ WavTokenizer（1.58 GB） | 各 ≈30–60 min（加载 + 10 首） |
| **P2** | BigCodec / XCodec / SpeechTokenizer | 各 ≈1–2 h（含语义 encoder 与依赖调试） |
| **Colab** | 本批**无**；只有将来加 2 B 级生成式 VAE/TTS 才需要 | 等用户批额度 |

> 磁盘：P0 0 B、P1 1.82 GB、P2 1.83 GB + 语义模型 0.72 GB；全部加完 ≈4.4 GB，当前 33 GiB 够。**不需要 Colab。**

---

## 5. 风险与未核实

- **WavTokenizer 的 1.58 GB ckpt** 可能包含优化器/判别器状态，实际模型更小；加载脚本要按仓库 config 走，参数量以加载后实测为准。
- **EnCodec 32k 的 HF config** 只列 `target_bandwidths: [2.2]`（kbps）、`audio_channels: 1`、32 kHz；帧率按 upsampling ratios `[8,5,4,4]` 推为 **50 Hz**，4 个 RVQ 码本（2048 码字）。跑前用 latent shape 实测，不引 config 数字。
- **XCodec / SpeechTokenizer** 的语义 encoder 是额外依赖（HuBERT/WavLM ~360 MB）；两者都是 16 kHz mono，频带上限 8 kHz，只能作「低码率语音」参照，不能回答立体声问题。
- **Opus/AAC/MP3 的码率选择**：本批统一 128 kbps stereo；如果用户想看更低码率，可加 64 kbps 一档（成本同样分钟级）。
- 所有候选都**没有** VAE 训练脚本问题——它们是推理/编解码器，不涉及训练；本批只做往返。

---

## 6. 建议的执行顺序

1. **P0 立刻跑**（Opus/AAC/MP3）：零下载、分钟级，先把「工程上界」摆在榜上；
2. **P1 跑 EnCodec 32k + WavTokenizer**：236 MB + 1.58 GB，各半小时；
3. **P2 按需**：BigCodec / XCodec / SpeechTokenizer 价值在「码率下限/语义蒸馏」，不急；
4. 每跑完一个，按现有 `summary_table.py` 的 `PRODUCTS` 加一行（档位/采样率/结构/是否可排序），重跑出新的体检卡与总览；
5. 等用户批 Colab 只针对将来的大模型，本批不需要。
