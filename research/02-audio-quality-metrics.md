# 音频生成评测：指标、MLLM Judge 可靠性与人评协议（2025–2026 核查）

检索时间：2026-12（本次核查最多 8 次 web_search，只读 arXiv abstract / 会议页 / 期刊页，未读 PDF 正文；凡"摘要可得"之外的数字均已标注来源层级）。

---

## 0. 结论先行

1. **FAD 已不适合作为唯一主指标。** 2025–2026 出现了三类可引用的反证：(a) ISMIR 2025 的 TTM 元评测显示标准 FAD 在合成元评测与人类偏好上都不一致，与 MusicPrefs 人类偏好相关仅 **0.14**，而所提 MAD 为 **0.62**；对音乐属性的平均排序相关 FAD **0.49** vs MAD **0.84**（[Zenodo/ISMIR 2025](https://zenodo.org/records/17811347)）。(b) ICML 2025 workshop 的 KAD 直接以 FAD 的三个缺陷（高斯假设、样本量敏感、计算贵）为动机提出 MMD 替代（[ICML 2025](https://icml.cc/virtual/2025/52889)）。(c) Interspeech 2026 的受控实验证明 FAD 分数会被编码器训练任务系统性带偏：AudioMAE 偏 precision、Whisper 对信号退化"失明"、VGGish 惩罚类内合理变化，不存在通用编码器（[arXiv:2602.23958](https://arxiv.org/abs/2602.23958)）。工程上应把 FAD 降级为"同编码器、同采样数、仅内部横比"的辅助项。
2. **CLAP score 的语义效度证据很弱。** Human-CLAP 指出 CLAPScore 与人类主观分"低相关"（[IEEE 11249121](https://ieeexplore.ieee.org/document/11249121)）；"Don't CLAP" 用属性交换扰动证明 4 个对比式 music-text 模型**没有**一个能可靠区分原 caption 与只换一个属性的扰动 caption，表示接近 bag-of-words（[arXiv:2609.30540](https://arxiv.org/abs/2609.30540)）。CLAP 只能当"粗对齐"筛，不可当质量分。
3. **AudioBox Aesthetics 是当前最实用的无参考 per-item 质量预测器，但仍是"学出来的偏好模型"而非物理指标。** 四轴（PQ/CU/CE/PC）、开源、被 AudioMOS Challenge 2025 第 2 赛道直接采用为评测维度（[arXiv:2502.05139](https://arxiv.org/abs/2502.05139)、[arXiv:2509.01336](https://arxiv.org/abs/2509.01336)）；已知问题是自然/合成域偏移与标注主观性（[IEEE 11434688](https://ieeexplore.ieee.org/document/11434688)），不能替代混音/相位/响度类工程检查。
4. **MOS 预测器里没有"音乐+48k 立体声"的现成通用解。** DNSMOS/NISQA/UTMOS 都是语音/通话场景出身（P.835/P.808 谱系），对音乐与立体声场不成立；2025 年出现的 **RF-GML** 明确宣称支持 48 kHz 的 mono/stereo/binaural 编码音频无参考评估（[IEEE 10888107](https://ieeexplore.ieee.org/abstract/document/10888107)），**SCOREQ_NR**（2025-09）是新的语音质量 NR 指标（[综述页](https://www.emergentmind.com/topics/objective-audio-quality-metrics)）；音乐/音效方向目前只有 AudioBox Aesthetics 与 AudioMOS Challenge 系列在推进，**尚未见**同时满足"音乐/音效 + 48k 立体声 + 开源"的单一模型（未找到）。
5. **MLLM/audio-LM judge 目前不可信到可单独使用。** 2026-10 的四个 probe 实验（MusicEval 2,748 clips，5 个开源 judge）显示：去掉音频后没有 judge 超过"仅凭 prompt"的人类评分预测上限；4 个较小 judge 的 pairwise 判定跟随**位置槽位**而非质量；改写指令带来的相关性变化与换 judge 一样大（[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)）。AudioJudge 在语音上可做到 0.91 Spearman 的系统级相关，但作者自己报告存在显著 verbosity 与 position bias，需要专门缓解（[arXiv:2507.12705](https://arxiv.org/abs/2507.12705)）。
6. **工程 QC 指标（LUFS/true peak/clipping/phase/mono/带宽/DC）在音频生成论文中基本缺席。** 现有评测仍以 FAD/CLAP/MOS 为主，未见把 LUFS/true peak/相位相关作为标准报告项的生成评测工作（未找到系统性使用的证据）；这与"生成模型确实会产出削波、超响、相位抵消"的工程现实形成明确空白。
7. **人评协议可依 ITU 谱系落地：** ACR/MOS 与 CMOS 的方法和量表由 ITU-T P.800 定义，具体最小样本/听者数的工程化数字可依 ETSI TS 103 624（24 人、每条件 ≥96 票）与 MUSHRA（ITU-R BS.1534-3，受控条件下 ≤20 人常足够）；音乐生成领域可参考 MusicPrefs/MusicEval/SongEval 的 pairwise 偏好做法（[Zenodo/ISMIR 2025](https://zenodo.org/records/17811347)、[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)）。

---

## 1. 指标总表

| 指标 | 测什么 | 需参考? | 工具 / repo | 已知失效模式 |
|---|---|---|---|---|
| FAD（Fréchet Audio Distance） | 生成分布 vs 真实分布在编码器嵌入空间的 Fréchet 距离 | 需（真实集） | `google-research/frechet-audio-distance`；`kadtk` 兼容 | 高斯假设；样本量敏感；编码器任务偏置（Whisper 对退化失明、VGGish 罚类内变化）；与人偏好弱相关（0.14） |
| MAD（MAUVE Audio Divergence） | 自监督音频嵌入上的 MAUVE 分布距离（TTM 元评测提出） | 需（参考集） | 论文/ISMIR 2025 | 2025 新出，独立复现少；仍需参考集；属性排序相关 0.84、人类偏好相关 0.62 |
| MuQ-Eval | per-sample 音乐质量回归（MuQ-310M 冻结特征 + 轻量 head） | 否 | `dgtql/MuQ-Eval`（开源权重） | system SRCC 0.957 / utterance 0.838（MusicEval）；对音乐结构失真不敏感；训练域=生成音乐 |
| KAD（Kernel Audio Distance） | 基于 MMD 的分布距离，无需高斯假设 | 需（真实集） | `kadtk`（ICML 2025 开源） | 2025 新出，生态与基线数字尚少；仍需参考集 |
| KL / 分布散度类（如 paSST/KLD） | 生成/真实在标签或嵌入上的 KL | 需 | 常见于 TTA 论文 | 对 bin/编码器选择极敏感；与感知质量非单调 |
| CLAP score | 音频-文本嵌入余弦相似度（语义对齐） | 否（用文本 prompt） | `laion-clap`、`msclap` | 不捕捉属性绑定（bag-of-words）；与人类主观分低相关；可被语言先验刷分 |
| AudioBox Aesthetics（PQ/CU/CE/PC） | 无参考 per-item 美学/质量四轴打分 | 否 | `facebookresearch/audiobox-aesthetics` | 学出来的偏好模型；自然↔合成域偏移；四轴覆盖不到相位/响度/声场 |
| TuneJury / CMI-RM | 音频+文本 → 音乐偏好 pairwise reward / 打分 | 否（用 prompt） | `yonghyunk1m/TuneJury`、`HaiwenXia/CMI-RM`（开源权重） | 训练域=音乐偏好；跨生成器需 anchor calibration；对音效/立体声未验证 |
| Audio-LM judge（Qwen3-Omni / AF3 / Gemini） | 让模型直接读音频给 1–5 分或 A/B 判定 | 否 | 商用 API 或 HF 权重 | 位置偏见、措辞敏感、分数扎堆、无音频也能刷分（见 §3） |
| MOS 预测器（DNSMOS/NISQA/UTMOS） | 语音质量 MOS 回归 | 否 | DNSMOS（onnx）、NISQA（repo）、UTMOS（repo） | 语音/通话训练；16k 为主；对音乐、立体声、混音不成立 |
| RF-GML / SCOREQ_NR 等 2025 新 NR 指标 | 编码音频质量（含 48k stereo/binaural） | 否 | 见 §2（RF-GML 论文） | 主要面向编码失真，不覆盖生成伪影/音乐性 |
| LUFS / true peak / clipping / LRA | 响度与峰值合规（工程 QC） | 否（有目标值） | `pyloudnorm`、`ffmpeg loudnorm`、`libebur128` | 生成评测里几乎没人报；目标值依平台（-14 LUFS 流媒体 / -23 LUFS 广播） |
| phase correlation / mono compatibility | 立体声相位一致性与单声道折叠损失 | 否（需立体声参考或统计基线） | `ffmpeg`、`librosa`、DAW 侧测 | 完全空白：无公认阈值、无公开 benchmark |
| 带宽截止 / DC offset / 频谱洞 | 高频截止、直流偏置、codec 低通 | 否 | `librosa`、`ffmpeg`、`sox` | 缺标准报告格式；与"听感差"的映射未量化 |

---

## 2. 分类详解

### 2.1 分布类指标：FAD / KL / CLAP / AudioBox Aesthetics

**FAD 的三条独立反证（2025–2026）**

- **与人类偏好弱相关（有系数）**：ISMIR 2025《Aligning Text-to-Music Evaluation with Human Preferences》构建 MusicPrefs  pairwise 人类偏好集，报告标准 FAD 配置在合成元评测与人类偏好上均不一致；新指标 MAD（MAUVE Audio Divergence，基于自监督音频嵌入）对音乐属性的平均排序相关 **0.84 vs FAD 0.49**，与 MusicPrefs 人类偏好相关 **0.62 vs FAD 0.14**。作者结论更狠："几乎所有现有指标都无法有效刻画音乐 desiderata"。[Zenodo 17811347](https://zenodo.org/records/17811347)
- **统计假设与成本**：KAD（ICML 2025 "AI Heard That!" workshop）明确列出 FAD 的三大限制——依赖高斯假设、对样本量敏感、计算复杂度高，并提出无分布假设、无偏、可 GPU 加速的 MMD 版本；声称收敛更快、小样本更可靠、与人类感知对齐更强。[ICML 2025](https://icml.cc/virtual/2025/52889)
- **编码器任务偏置（2026 受控实验）**：Interspeech 2026 论文把评测拆成 Recall/Precision/Alignment（语义+结构），在 6 个编码器 × 2 数据集上发现"四轴权衡"：AudioMAE（重建任务）主导 precision 敏感度；Whisper（ASR 任务）结构检测强但对信号退化**失明**；VGGish（分类任务）语义检测最强但会惩罚合法的类内变化。作者结论：**没有单一编码器是通用评测器**，应转向"评测原生"编码器。[arXiv:2602.23958](https://arxiv.org/abs/2602.23958)（代码 `wonwoo-jeong/fad-encoder-bias`）

> 工程含义：FAD 数字不可跨论文比较（编码器/采样数/参考集不同），只能固定编码器 + 固定参考集做版本间横比；报告时必须写清 encoder、reference set、样本数。

**CLAP score 的效度问题**

- Human-CLAP：CLAPScore 已是 TTA 主流的文本-音频相关性指标，但其与人类主观分的关系此前未被澄清；该文显示 **CLAPScore 与人类主观评分低相关**，并据此提出人感知驱动的 CLAP 变体。[IEEE 11249121](https://ieeexplore.ieee.org/document/11249121)
- Don't CLAP（2026-09）：用"属性交换"扰动（timbre / lead-vs-accompaniment / 首次出现顺序）测试 4 个对比式 music-text 模型 + 1 个大型 audio-language 模型。结果：**没有任何对比模型能可靠区分原 caption 与扰动 caption**；audio-LM 稍好，但优势主要来自与音频无关的语言先验。结论：CLAP 类表示接近 bag-of-words，对改变语义的 caption 扰动不敏感。[arXiv:2609.30540](https://arxiv.org/abs/2609.30540)
- 旁证（benchmark 层面）：CMI-RewardBench 的表格中，CLAP score 在各类音乐偏好/对齐子集上的 pairwise 准确率约 **51%–67%**，论文的立论是"音乐生成的评测机制显著落后于生成能力"，并给出专门的 reward model 基线。[arXiv:2603.00610](https://arxiv.org/abs/2603.00610)（数字取自论文 HTML 表格，非摘要）

**KL / 散度类指标的批评**：2025–2026 专门针对"KL-based audio metric"的批评论文**未找到**。可引用的间接证据是上述三条对 FAD 的批评（KL 与 FAD 同属"嵌入空间分布比较"，同样受编码器/分箱/样本量影响；KAD 论文把"对分布假设与采样数敏感"作为整类分布指标的问题提出，而非 FAD 独有）。工程上 KL 常作为 FAD 的陪跑项出现，不建议单独作为主指标。[ICML 2025](https://icml.cc/virtual/2025/52889)

**AudioBox Aesthetics**

- 定位：无参考、per-item、四轴（Production Quality / Production Complexity / Content Usefulness / Content Enjoyment）预测，标注指南把听感拆成四个维度；与人类 MOS 及既有方法比较"comparable or superior"；开源模型与数据。[arXiv:2502.05139](https://arxiv.org/abs/2502.05139)
- 被下游采纳：AudioMOS Challenge 2025 第 2 赛道直接以 Meta Audiobox Aesthetics 的四个维度为评测目标，测试集覆盖 TTS/TTA/TTM，24 支队伍参赛。[arXiv:2509.01336](https://arxiv.org/abs/2509.01336)
- 已知缺陷：① 它是**训练出来的偏好预测器**，不是物理测量，跨域（自然素材 → 合成音频）存在 domain shift，2025 年 ICASSP 系论文专门用 triplet loss + 自监督嵌入来缓解这一 shift（[IEEE 11434688](https://ieeexplore.ieee.org/document/11434688)）；② 四轴不覆盖立体声相位、单声道兼容、响度合规、带宽截止等工程维度；③ 分数是 per-item 的绝对预测，未校准到"这批样本"的相对尺度，跨数据集比较需谨慎。

### 2.2 MOS 预测器：DNSMOS / NISQA / UTMOS 与 2025–2026 新模型

**一句话判读：三个经典预测器都是"语音质量"工具，不能直接拿来给音乐/音效打分；48k 立体声目前只有 RF-GML 明确覆盖，且它面向编码失真而非生成质量。**

| 预测器 | 训练域 / 标签来源 | 输入假设 | 音乐 / 音效适用性 | 48k 立体声 | 证据 |
|---|---|---|---|---|---|
| DNSMOS（P.835 系） | DNS challenge 语音；SIG/BAK/OVRL 三维 | 语音、单声道、通常 16 kHz 重采样 | 否：标签是语音降噪主观分 | 未验证 | 语音质量 NR 指标综述将其列为 DNN 类代表，并指出此类指标在高质量端饱和、伪影类型变化时分数失真（[综述页](https://www.emergentmind.com/topics/objective-audio-quality-metrics)） |
| NISQA | 语音（电话/TTS/码流）；noisiness/coloration/discontinuity/loudness 多维 | 语音、可重采样多采样率 | 否：语义与标签都是语音 | 未验证（语音域指标，不评音乐） | 同上；AudioMOS Challenge 2025 的语音赛道仍以 MOS 为 gold（[arXiv:2509.01336](https://arxiv.org/abs/2509.01336)） |
| UTMOS | VoiceMOS；语音 MOS | 语音、16 kHz 为主 | 否 | 未验证 | 同上 |
| **AudioBox Aesthetics** | 语音+音乐+音效统一；四轴 per-item | 任意音频（模型自带前端） | **是（当前最实用）** | 未在摘要中声明 | 开源权重、与 MOS 比较"comparable or superior"（[arXiv:2502.05139](https://arxiv.org/abs/2502.05139)）；被 AudioMOS 2025 第 2 赛道采用为评测维度（[arXiv:2509.01336](https://arxiv.org/abs/2509.01336)） |
| **RF-GML**（ICASSP 2025） | 编码音频；full-reference GML 迁移学习 | **48 kHz；mono / stereo / binaural** | 面向编码失真，不评音乐性 | **是（明确声明）** | 摘要：reference-free metric "designed to evaluate coded mono, stereo, and binaural audio at a 48 kHz sampling rate"，用 FR-GML 迁移、最小架构改动（[IEEE 10888107](https://ieeexplore.ieee.org/abstract/document/10888107)、[ICASSP 2025 报告页](https://sigport.org/sites/all/modules/pubdlcnt/pubdlcnt.php?fid=10089)） |
| **SCOREQ / SCOREQ_NR**（NeurIPS 2024；权重 2025-06；NR 版 2025-09） | 语音；对比回归 + 非匹配参考 | 语音 | 否 | 未验证 | 权重与代码公开（[Zenodo](https://zenodo.org/records/15739280)）；2025-09 的 SCOREQ_NR 被列为新 NR 指标（[综述页](https://www.emergentmind.com/topics/objective-audio-quality-metrics)） |

**2025–2026 的新动向（可引用）**

1. **AudioMOS Challenge 2025**（ASRU 2025，首届"合成音频自动主观质量预测"挑战）：三赛道 = ①TTM 总体质量 + 文本对齐；②Meta Audiobox Aesthetics 四维（TTS/TTA/TTM 混合测试集）；③不同采样率下的合成语音质量。24 支队伍，基线被普遍改进。[arXiv:2509.01336](https://arxiv.org/abs/2509.01336)
2. **音乐专用人评数据集/预测器**：MusicEval（2,748 clips × 31 模型 × 384 prompts，14 位音乐专家 13,740 条评分，ICASSP 2025，[arXiv:2501.10811](https://arxiv.org/abs/2501.10811)）；SongEval（2,399 首全长歌曲、140+ 小时、16 位专业标注者、五维美学：整体连贯/记忆点/换气与分句自然度/结构清晰/整体音乐性，[arXiv:2505.10793](https://arxiv.org/abs/2505.10793)）。二者都报告"优于既有客观指标"，但都是**数据集+基线**，不是开箱即用的通用 48k 立体声质量模型。
3. **TTS 评测器的系统审计**：2026-08 的工作把 MOS predictors 与 audio-LLM judges 放在同一协议下审，指出"欠指定 MOS 式 prompt"会显著改变结论（[arXiv:2608.09930](https://arxiv.org/abs/2608.09930)）。

**结论**：音乐/音效要做 per-item 质量回归，用 AudioBox Aesthetics（或在其上微调）；语音/码流可用 NISQA/DNSMOS/UTMOS/SCOREQ；48k 立体声的真实工程链路上，RF-GML 是 2025 年唯一在摘要层面明确覆盖 "48 kHz + stereo + binaural" 的无参考指标。**"音乐/音效 + 48k 立体声 + 开源 + 与人类 MOS 校准"四者同时满足的模型：未找到。**

### 2.3 MLLM-as-audio-judge：谁在被当作 judge、有没有开源 reward model

**被当 judge 的模型（2025–2026 有出声的）**

| 模型 | 出处 / 定位 | 作为质量 judge 的证据 |
|---|---|---|
| Qwen3-Omni（30B-A3B MoE） | 技术报告称 36 个音频/音视频 benchmark 中 32 个开源 SOTA、22 个总体 SOTA，音频任务超过 Gemini-2.5-Pro（[arXiv:2509.17765](https://arxiv.org/abs/2509.17765)） | 2026-10 的四探针研究里是 5 个开源 judge 中与专家相关最高者：MusicEval 质量 **0.31**、对齐 **0.34**（单专家对均值 pooled 0.61 / within-model 0.25）（[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)） |
| Audio Flamingo 3 | 全开源 LALM，20+ benchmark SOTA，10 分钟长音频（NeurIPS 2025，[arXiv:2507.08128](https://arxiv.org/abs/2507.08128)） | 作为质量 judge 质量相关 **0.24**、对齐 **0.23**；音频消融后跌到 0.02，说明它确实在听，但绝对相关性不高（[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)）。**专门的质量 judge 可靠性研究：未找到** |
| Gemini 家族 | 无公开 judge 论文，但 2026-07 有第三方可靠性评估：直接吃**原始立体声波形**给全双工对话打 8 个生产维度（2.5 Flash / 3.5 Flash / 3.1 Pro，209 个 stereo sessions，3 名校准人类评分员）（[arXiv:2607.07985](https://arxiv.org/abs/2607.07985)） | 见 §3：5/8 维度 LALM-人 Spearman 与"人-人"差距 ≤0.07；但换模型必须重新做校准，不能假设排序能力可迁移 |
| GPT/其他 audio-LLM | AudioJudge 用 LAM 做语音 judge，不是特定厂商模型 | 多维度 ensemble 与人类系统排序相关最高 **0.91 Spearman**，但存在显著 verbosity / position bias（[arXiv:2507.12705](https://arxiv.org/abs/2507.12705)） |

**开源 audio reward / 质量模型（截至 2026-12）**

| 名称 | 类型 | 开放程度 | 关键数字 / 说明 |
|---|---|---|---|
| **MuQ-Eval** | per-sample 音乐质量预测（冻结 MuQ-310M + 轻量 head） | 代码+权重全开源（`dgtql/MuQ-Eval`）；单卡实时 | 用 MusicEval 训练：**system-level SRCC 0.957，utterance-level SRCC 0.838**；编码器选择是主导因素；仅 150 clips LoRA 即可用；**对信号级伪影敏感、对音乐结构失真不敏感**（[arXiv:2603.22677](https://arxiv.org/abs/2603.22677)） |
| **TuneJury** | instance-level pairwise 音乐偏好 reward model（text+audio） | 开源 checkpoint（`yonghyunk1m/TuneJury`） | 训练于 arena 投票、指标对齐偏好对、众包 pairwise、专家美学评分；margin 在 held-out 上校准良好；提出 anchor calibration 适配新生成器；模型卡列出的 SRCC：MusicEval 0.6441、PAM 0.6734、CMI-Pref 0.6980（[arXiv:2606.17006](https://arxiv.org/abs/2606.17006)、[HF](https://huggingface.co/TuneJury/tunejury)） |
| **CMI-RM** | 音乐 reward model 家族（支持 text/lyrics/audio 组合条件） | 权重+数据集开源（`HaiwenXia/CMI-RM`） | 配套 CMI-RewardBench（musicality / text-music alignment / compositional instruction alignment 三类样本）与 CMI-Pref 人评集；ICML 2026（[arXiv:2603.00610](https://arxiv.org/abs/2603.00610)） |
| **Meta Audiobox Aesthetics** | 无参考 per-item 质量/美学四轴 | 开源权重 | 被 SMART 等工作当作"当时唯一公开可用的美学偏好模型"直接做 RL 奖励（[arXiv:2504.16839](https://arxiv.org/abs/2504.16839)）；注意其奖励优化会改变低层特征 |
| **WavReward** | 口语对话通用 reward evaluator（audio LLM + 推理） | 声称代码/数据公开 | 面向 spoken dialogue 质量，不是音乐（[arXiv:2505.09558](https://arxiv.org/abs/2505.09558)） |
| **AudioJudge** | 方法/协议（LAM judge + ensemble），非发布 reward 模型 | 论文 | 语音质量/偏好模拟（[arXiv:2507.12705](https://arxiv.org/abs/2507.12705)） |

> 判读：**开源可用的"音频质量 reward model"已经出现（MuQ-Eval 做质量回归、TuneJury/CMI-RM 做 pairwise 偏好）**，但它们都以音乐/生成音乐为训练域，且 MuQ-Eval 自报"对音乐结构失真不敏感"——不能当通用音效/立体声/混音质量模型。

### 2.4 工程 QC 指标（LUFS / true peak / clipping / phase / mono / 带宽 / DC）在音频生成评测里有没有人用？

**一句话结论：几乎没有。** LUFS 只作为**生成控制量/后处理**出现（Tri-Ergon 在视频转音频里用 LUFS 做精确响度控制，AAAI 2025，[AAAI 论文页](https://ojs.aaai.org/index.php/AAAI/article/download/32487/34642)）；clipping 只出现在**数据集清洗**工具里（WaveWash 检查 clipping/噪声/重复/坏文件，[GitHub](https://github.com/BoobalanArjunan/wavewash)）；立体声质量直到 2026-04 的 StereoFoley 才因为"**no established metrics exist**"而自造了一个 "stereo object-awareness metric" 并配人听测试（[Apple ML Research](https://machinelearning.apple.com/research/stereofoley-object-aware-stereo-audio)）。相位相关/单声道兼容的概念在母带/混音侧是成熟仪表（+1=双单声道、0=很宽、负值折叠到单声道会抵消；[Sound on Sound](https://www.soundonsound.com/sound-advice/q-what-are-my-phase-correlation-meters-telling-me)、[Logic 文档](https://support.apple.com/el-cy/guide/logicpro/lgcef24f45d0/10.7)），但**没有一篇音频生成评测论文把它列进指标表**。带宽截止/DC offset 同理：无标准报告项。

→ 这正是 blank：生成模型实际会产出削波、超响、相位抵消、codec 低通、DC 偏置，而公开 benchmark 不测。

---

## 3. Judge 可靠性证据（2026 年最硬的一批）

### 3.1 音乐 judge 四探针：相关不等于"在听"

Modrzejewski & Radzikowski（2026-10）用 4 个探针审计 5 个开源 judge（Qwen2-Audio、Qwen2.5-Omni、Audio Flamingo 3、Music Flamingo、Qwen3-Omni-30B-A3B-FP8），数据是 MusicEval 全部 2,748 clips + SongEval；每个探针都有"人类评分算出的对照基线"。[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)

**(a) 去掉音频后，没有任何 judge 超过"仅凭 prompt"的天花板。** 质量任务上所有 judge 掉到 0.01–0.05（人类 prompt-only 地板 0.08），对齐任务上全部低于 0.08 的地板（0.02–0.07 vs 地板 0.19）。加音频相对不加音频的提升（Δw）在质量上 0.05–0.23、对齐上 0.08–0.31。

**(b) 同样的 prompt 换成另一个模型的 clip（same-prompt swap）。** 只有 Audio Flamingo 3（played 0.17 vs replaced 0.07，差 0.10）和 Qwen3-Omni（0.24 vs 0.07，差 0.17）在**质量**打分上真正跟随"听到的 clip"；Qwen2.5-Omni 的质量分甚至不跟随（差 −0.06，区间含 0）。对齐任务上 5 个 judge 全部跟随播放的 clip。Qwen3-Omni 的"质量"分更多载荷在专家的**对齐**评分上（0.37）而不是质量评分（0.07）。

**(c) 成对比较的位置偏见（order swap，600 对 × 两种顺序）。**
| Judge | 同槽位率 | 选第二个的比例 | 与专家一致率 |
|---|---|---|---|
| Qwen2-Audio | 0.95 | 0.86 | 0.46 |
| Qwen2.5-Omni | 0.69 | 0.42 | 0.55 |
| Audio Flamingo 3 | 0.78 | 0.40 | 0.50 |
| Music Flamingo | 0.99 | 0.99 | 0.66 |
| Qwen3-Omni | 0.25 | 0.21 | **0.67** |
| 随机基线 | — | 0.25 | 0.50 |

四个较小 judge 的"同槽位率"在专家质量差的不同分箱里几乎不变（每箱差 ≤0.05）——说明它们不是在比较质量，而是**在比较位置**。Qwen3-Omni 呈现语音 judge 已知的规律：质量差小时同槽位率 0.30，差最大时降到 0.19；其 Thinking 变体在所有分箱都是 35–41%。[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)

**(d) 改措辞 ≈ 换 judge。** 300 clips 上三种指令措辞：Music Flamingo 的质量相关在 −0.01~0.21 之间、Audio Flamingo 3 在 0.01~0.17、Qwen3-Omni 在 0.12~0.24；全量 2,748 clips 上 Music Flamingo 0.00~0.25（paired 差 0.24 [0.21,0.27]）、Qwen3-Omni 0.13~0.31。对 5 个 judge 中的 4 个，"措辞带来的波动"与"五个 judge 之间的差距"不可区分。响应格式影响较小（1–5/1–7/1–9 相关 ≥0.95），但 yes/no 概率与评分相关只有 0.58–0.96。

**(e) 打分扎堆的直接证据。** 多轮对话里先问"匹配概率"再问评分时，4 个较小 judge 里有 3 个更跟随自己写下的概率（0.23–0.37），且**写出的概率只取少数几个值：出现最多的 3 个值覆盖 54%–98% 的回答**； verbally 表达的概率与专家一致性比 token 概率还低 0.14–0.20。Gemini 那份可靠性报告也从另一侧说明：人类在高端饱和时 rank correlation 无信息量，应改用 simple agreement。[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)、[arXiv:2607.07985](https://arxiv.org/abs/2607.07985)

**(f) judge 排序不跨数据集迁移。** 同一批 judge 在 SongEval 上一致率 0.27–0.67（比对 MusicEval 高）：Qwen3-Omni 在两个集合都最高（SongEval 0.67）；Qwen2.5-Omni 在 MusicEval 质量上是最弱的，在 SongEval 上却是四小只里最强的（0.57–0.60）。**在 A 榜上选出的最好 judge，不能假设在 B 榜仍最好。**

### 3.2 语音 judge 的协议级捷径（与音乐互证）

- **AudioJudge**（2025-07）：多维度 ensemble 与人类系统级偏好相关最高 **0.91 Spearman**，但作者自己报告 significant verbosity 与 positional biases；后续工作引用其结论：**位置偏见随质量差缩小而增大**。[arXiv:2507.12705](https://arxiv.org/abs/2507.12705)
- **协议级 shortcut 审计**（2026-07）：6 个 judge × 4 个属性 × 3 种部署协议。feature-blueprint 协议（用文本描述替换音频）里，**给错专家标签能把 5 个 judge 的情绪准确率打到 ≤0.10**；拼接式 A/B 里 Qwen3-Omni-Thinking 常常无论顺序都选同一槽位。结论：聚合一致率会高估 judge 效度，**每个 model-protocol 组合都要配一个 matched shortcut probe**。[arXiv:2607.13477](https://arxiv.org/abs/2607.13477)
- **没有音频也答题**：audio-LM 在 QA benchmark 上保留 60–72% 准确率（Foo et al., 2026，转引自 [arXiv:2610.13247](https://arxiv.org/abs/2610.13247) 的相关工作）。

### 3.3 Gemini 作为 audio judge：目前最像"可部署"的证据，但条件苛刻

2026-07 的可靠性评估：**原始立体声波形**直接输入，8 个生产维度，209 个 stereo sessions（152 个全双工对话、13 个口音×条件分层 + 57 个注入缺陷 clip），3 名校准人类评分员作 ground truth。[arXiv:2607.07985](https://arxiv.org/abs/2607.07985)

- 5/8 维度上，LALM-人 Spearman 与"人-人" Spearman 相差 ≤0.07；7/8 维度两者 95% bootstrap CI 重叠。
- 6/8 维度上，LALM 与三人均值在 1 分以内的 session 占 **60%–92%**。
- 45/48 个（缺陷 × 维度）格子上，LALM 的敏感度不弱于人类（Newcombe-Wilson 95% CI）——但作者明确警告多数是 underpowered null，不能当"已证明等效"。
- 换模型不能沿用校准：3.5 Flash 把 simple agreement 提到 8/8 维度；3.1 Pro 排序相关相当但**系统性打低分**。作者结论：模型替换必须在 calibration 上重验，不能只看 rank correlation。
- 成本：人评约是等价 LALM 工作量的 **两个数量级**。

### 3.4 可靠性结论（可操作）

1. 一个 judge 的"与人类相关 0.3"不构成可用性；**先跑四探针**（去音频、同 prompt 换 clip、换顺序、换措辞），任一探针失败就不能用于门禁。
2. 成对比较必须**双向各跑一次**并统计同槽位率；>70% 同槽位即判该 judge 不可用于 pairwise。
3. 分数必须做**校准锚定**（固定一批人类已评分样本），换 judge / 换 prompt / 换模型版本都重校准。
4. 报告中位数与 CI，不报单次分数；Gemini 类闭源 judge 的版本不可复现，需锁定 model version + 记录日期。

---

## 4. 人评协议建议（含标准依据与最小样本量）

### 4.1 标准依据（可直接引用）

| 依据 | 关键规定 | 来源 |
|---|---|---|
| ITU-T P.800 | 主观传输质量测定方法；定义 ACR（5 级绝对类别评分，即 MOS）与比较类判断（CMOS 的母体） | [ITU-T P.800 页](https://www.itu.int/rec/T-REC-P.800/en)（本次仅取到 ITU 元数据页，未读正文；量表与流程为该标准通行内容） |
| ETSI TS 103 624（基于 P.800 的操作化实施） | **每个实验 24 名受试者**；≥4 名说话人（2 男 2 女）；每说话人 ≥6 样本；每样本 ≥4 票；**每条件 ≥96 票**；每 panel 独立随机化 | [ETSI TS 103 624](https://www.etsi.org/deliver/etsi_ts/103600_103699/103624/01.02.01_60/ts_103624v010201p.pdf)（检索摘要） |
| ITU-R BS.1534-3（MUSHRA） | 受控条件下"**不超过 20 名评价者的数据经常足以**"得出结论；控制不严时需更多 | [BS.1534-3 中文版](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-C.pdf)（检索摘要） |
| MPEG 3D Audio 验证测试 | 后筛选后每个测试 **≥35 名听者**，明确"远超 BS.1116-3 / BS.1534-3 建议的每测试至少 20 名" | [MPEG 测试报告](http://mpeg.chiariglione.org/sites/default/files/files/standards/parts/docs/w16584_(3D_Audio_Verification_Test_Report).docx)（检索摘要） |
| 听测参与者下限（二次引用） | Wester et al. (2015) 建议**至少 30 名**参与者；Blizzard 类测试实际招 60 名 | [Edinburgh 学位论文](https://era.ed.ac.uk/bitstreams/6c85f308-340d-40c7-a0cf-ba0e21deec23/download)（检索摘要） |

### 4.2 音乐/音频生成的最小可靠配置（建议）

- **成对偏好（2AFC / pairwise，最省人）**：≥**20 名**评分员（音乐背景），每个模型对 ≥**100 对**，左右顺序平衡（每对正反各一次），成对比较在相同标注量下比 MOS 更可靠（[Edinburgh CSL 2026 直接比较研究](https://www.research.ed.ac.uk/files/686247709/Valentini-BotinhaoEtalCSL2026DirectComparisonTests.pdf)；BWS 同标注量下优于 MOS 的结论见 [Edinburgh 论文](https://era.ed.ac.uk/bitstreams/6c85f308-340d-40c7-a0cf-ba0e21deec23/download)）。
- **CMOS（比较 MOS）**：适合"新模型 vs 基线"；P.800 比较判断 + 每对 ± 计分，**≥16–24 名**评分员/条件，报告均值差 + 95% bootstrap CI；**CI 跨 0 或与区间重叠时不得宣称提升**，不要用点估计差异下结论。
- **ACR/MOS（绝对分）**：ETSI 操作化数字（24 人、每条件 ≥96 票）可直接照搬；音乐生成若用专家，参考 MusicEval（14 位专家 / 2,748 clips ≈ 每 clip 5 票）与 SongEval（16 位专业标注者 / 2,399 首）。
- **MUSHRA**：适合编解码/有隐藏参考的降质对比，20 名受控听者起步；不适合"无参考生成质量"的绝对评价。
- **统计方法**：
  - 相关一律报 **95% bootstrap CI**（1,000 次重采样；模型级要按模型再按 clip 分层），成对差异用 **paired bootstrap（10,000 次）+ Holm 校正**（[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)）。
  - **必须报 within-model 相关**：单专家 vs 其余专家均值，pooled Spearman 0.605，但 within-model 只有 **0.252**——pooled 数字会被"模型间差异"灌水（[arXiv:2610.13247](https://arxiv.org/abs/2610.13247)）。
  - 客观指标也要给 CI，不能只给点估计（[IEEE 10898001](https://ieeexplore.ieee.org/abstract/document/10898001/references)）；预测 MOS 必须报不确定性（[arXiv:2510.06927](https://ar5iv.labs.arxiv.org/html/2510.06927)）。
  - 评分员效应建议用混合效应模型 / Bradley-Terry（pairwise）显式建模，而非直接平均。

---

## 5. 推荐组合

| 场景 | 组合 | 说明 |
|---|---|---|
| **无参考快速筛**（每次 release / CI 门禁） | ① MuQ-Eval（音乐质量，SRCC 0.84 utterance）或 AudioBox Aesthetics（跨语音/音乐/音效四轴）；② CLAP score 仅作粗对齐，且已知会被语言先验刷分；③ 工程 QC 脚本：integrated LUFS、true peak、clipping 比例、L/R 相位相关、mono fold-down 损失、频谱带宽截止、DC offset | 全部无需参考集，可跑在 48k 立体声上；FAD/KAD 不适合单样本门禁（分布指标） |
| **有参考精评**（论文/版本对比） | ① KAD（MMD，无高斯假设）为主、FAD 仅作同编码器同采样数的内部横比；② MAD（MAUVE Audio Divergence）作为与人类偏好更相关的分布指标；③ 对齐/偏好用 TuneJury 或 CMI-RM（开源 pairwise reward）；④ 报告 bootstrap CI + within-model 相关 | 必须固定 encoder、reference set、样本数；跨论文 FAD 数字不可比 |
| **人评 gold**（对外结论/榜单） | 2AFC pairwise（20+ 评分员、顺序平衡、≥100 对/模型对）为主；需要绝对分时叠加 ACR/MOS（24 人、≥96 票/条件）或 MUSHRA（20 人）；统计用 paired bootstrap + Holm + Bradley-Terry | CMOS 只用于"vs 基线"，不用于绝对质量 |
| **Judge 辅助（不作门禁）** | 先跑四探针 + 双向 order swap + 校准锚定；仅用于**预筛候选**或**第 4 名评分员**；报告 calibration 误差与模型版本 | Gemini 类闭源需锁版本；开源 Qwen3-Omni 是当前音乐 judge 最强者但仍只有 0.31 质量相关（单专家 0.61） |

---

## 6. 明确空白（截至 2026-12 没人系统测的）

1. **立体声相位 / 单声道兼容 / 声场宽度 / 对象定位**：无公认指标。StereoFoley（ICASSP 2026）明确说 "no established metrics exist"，只能自造 stereo object-awareness metric + 人听；相位相关在混音侧是成熟仪表，但生成评测论文不报。
2. **响度与混音质量**：LUFS/LRA/true peak 只作为生成控制（Tri-Ergon）或后处理（loudnorm），**不作为评分维度**；"混音是否专业"（频谱平衡、动态、声部层次）没有自动指标。
3. **带宽截止 / DC offset / codec 低通**：无标准报告项；只有数据集清洗工具顺手查 clipping。
4. **48k 立体声音乐/音效的 MOS 预测器**：DNSMOS/NISQA/UTMOS 是语音；RF-GML 覆盖 48k stereo 但面向编码失真；AudioBox/MuQ-Eval 未在摘要中声明 48k 立体声校准；**"音乐/音效 + 48k 立体声 + 开源 + MOS 校准"四者齐全的模型未找到**。
5. **音频 judge 的公共 leaderboard 与探针规范**：四探针 2026-10 才提出，尚未成为审稿/榜单惯例；闭源 judge 的版本不可复现。
6. **音效（sound effects）专属质量维度**：现有 per-item 模型以音乐/TTS/TTA 混合训练，音效的"空间感/材质真实感/瞬态"没有独立轴。
7. **judge 的分数扎堆校准**：只被观测到（top-3 概率值覆盖 54–98%），没有标准的去扎堆/温度校准流程。

---

## 7. 摘要（300 字内）

别只靠 FAD+CLAP：FAD 与人类偏好相关仅 0.14（MAD 0.62）；CLAP 近乎词袋。音乐/音效用 Audiobox 或 MuQ-Eval（SRCC 0.84），48k 立体声仅 RF-GML。MLLM judge 不可单独信：四探针示去音频不超 prompt 地板，小 judge pairwise 69–99% 跟位置，Qwen3-Omni 最高 0.31。工程 QC（LUFS/相位/单声道/带宽/DC）几乎无人测。建议：快筛 MuQ-Eval+QC，精评 KAD/MAD+TuneJury，gold 2AFC 20 人+bootstrap CI，judge 仅预筛。
