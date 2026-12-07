# 音视频生成评测：前序工作、竞争点与第一版 MVP

> 工作文档 v0.1 · 2026-12-04
> 目标：在「音频质量 + 音视频联动」这个切口上搭一个可复用、可引用、可分发的评测框架，并用头部模型跑出第一版结果。
> 本文先回答三个问题：这个领域已经做到哪了、我们还能在哪赢、MVP 具体怎么做。

---

## 0. 一句话结论

**这个赛道的「模型跑分」已经被三篇 2026 年的 benchmark 占住了（VABench / PRISM-Bench / AV-Phys Bench），再做第 4 个综合榜单没有意义。**
但三件事仍然是空的，而且正好落在你的经验面上：

1. **这些 benchmark 的分是「模型打的」，没人验证打分器本身**：FAD 与人类偏好相关只有 0.14，MLLM judge 对音频质量相关只有 0.31，小 judge 的 pairwise 69–99% 在跟位置而不是跟质量。**测量效度（measurement validity）是空位。**
2. **音频工程/制作质量几乎没人测**：LUFS、true peak、削波、假立体声、相位/单声道兼容、有效带宽、断音——生成模型真实会犯的错，公开 benchmark 基本不报；StereoFoley 直接写「no established metrics exist」。
3. **音乐表演类的事件级音画同步没人做**：现有同步指标是 DeSync（全局 0.2 s 网格）和 LSE（人脸口型），而 PRISM-Bench 自己发现「on-screen music 是最弱项」。吉他扫弦、钢琴按键、鼓点、歌声口型——这是你的主场。

对应的定位不是「又一个 leaderboard」，而是：**音频优先、可解释、带校准的测量基础设施（evaluation infrastructure），榜单只是 demo 与分发入口。**

---

## 1. 前序工作：2026 年这个赛道已经卷到哪了

### 1.1 三个主 benchmark（必须引用、必须差异化）

| | VABench | PRISM-Bench | AV-Phys Bench |
|---|---|---|---|
| 出处 | CVPR 2026（[CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Hua_VABench_A_Comprehensive_Benchmark_for_Audio-Video_Generation_CVPR_2026_paper.html) / [arXiv:2512.09299](https://arxiv.org/abs/2512.09299)） | ACM MM 2026（[arXiv:2609.04867](https://arxiv.org/abs/2609.04867)） | NeurIPS 2026（[arXiv:2605.07061](https://arxiv.org/abs/2605.07061)） |
| 规模 | 778 T2AV + 521 I2AV + 116 stereo prompts | 900 条人工核验样本（on/off/mixed 各 300，≤8 s） | 321 prompts（268 正常 + 53 反物理），2,763 条 binary rubric |
| 维度 | 15 维 = 8 个 expert model（DNSMOS/NISQA/Audiobox/ViCLIP/CLAP/ImageBind/Synchformer/LatentSync）+ 7 个 MLLM（alignment/artistry/expressiveness/realism/QA） | audio type（Speech/Music/Sound）× visibility（On/Off-screen），4 维 × 35 criteria（AV Coherence / Audio Quality / Audio Expressiveness / Prompt Following） | 3 类场景 × 5 维（V-SA/A-SA/V-PC/A-PC/AV-PC），逐 prompt 手写 Y/N rubric，strict conjunction |
| 评了谁 | Veo3-Fast、Wan2.5、Sora2 + 6 组解耦 V+A（Seedance-1.0-Lite、Wan2.2、Kling2.5 × ThinkSound/MMAudio） | 8 系统：Seedance 2.0、Kling v3 Omni、Veo 3.1/3.0、Sora 2、LTX-2、Ovi、MOVA | 3 闭源（Seedance 2.0、Kling 3.0 Omni、Veo 3.1）+ 4 开源（LTX-2.3、Ovi 1.1、JavisDiT++、MagiHuman） |
| 关键结果 | 没有模型能同时做好语义/同步/真实感；端到端 AV > 解耦 V+A；6 人 user study 强相关 | Seedance 2.0 三子集第一（On-screen 97.73 vs GT 91.78）；闭源 >> 开源；**on-screen music / grounding 最弱**；MLLM judge 与人类 >70% 同意 | Seedance 2.0 overall PC 0.660（最高）；Anti-Physics 掉到 0.208（−68.5%）；transition 场景是难点；**全开源**（HF + GitHub） |
| 开源情况 | 论文给 repo，但实测打不开；数据未见 | **数据不开源**（授权限制），只放 leaderboard + 评测代码 | 数据 + 代码全开源 |

三个结论，决定我们不能再做什么：

- **「综合维度 + 大而全」已经被 VABench 占了**：15 维、T2AV/I2AV/stereo 全包，再做一份只会被审稿人问「你和 VABench 的区别」。
- **「audio-centric 诊断」已经被 PRISM 占了**：audio type × visibility 的正交设计很聪明，而且它自己已经把「音乐/on-screen 同步」列为短板——我们再做一个「音频为主」的 benchmark，必须比它**更深**（信号级、事件级、校准级），而不是更全。
- **「物理常识」已经被 AV-Phys 占了**：321 prompts + 41 条物理原则 + 开源，正面撞不划算。但它的 strict conjunction 丢失严重度、rubric 是 binary、且没有信号级诊断——这是我们可以接的缝。

### 1.2 卫星工作：说明这个方向正在快速升温

| 工作 | 做了什么 | 对我们的意义 |
|---|---|---|
| **JavisDiT / JavisScore**（[arXiv:2503.23377](https://arxiv.org/abs/2503.23377)） | 用 ImageBind 帧-段相似度做语义同步；自建 3,000 对判别集 | **AV-Align 作为同步判别器的 AUROC 只有 0.5296（接近随机），DeSync 0.5742、JavisScore 0.6533**——现有同步指标本身不可靠，这是我们可以攻的点 |
| **HelixWorld / HelixBench**（[arXiv:2609.38123](https://arxiv.org/abs/2609.38123)） | 实时交互音视频世界模型；空间一致性用「声像 vs 画面侧」三区域分数（−100~+100） | 空间一致性第一次被形式化，但只覆盖交互/相机运动场景，且需要 Grounding DINO |
| **AudioCanvas / PrismAudio**（[arXiv:2511.18833](https://arxiv.org/abs/2511.18833)） | V2A 的空间指标 GCC MSE / CRW MSE（TDOA 分布误差） | 有参考的空间指标，只对 V2A 有意义 |
| **AVW-4k / AV-CDiT**（[arXiv:2512.00883](https://arxiv.org/abs/2512.00883)） | 双耳 ILD Error（dB） | 有 GT 双耳音频才能用，生成评测拿不到 |
| **AVGen-Bench**（[arXiv:2604.08540](https://arxiv.org/abs/2604.08540)） | 11 类任务 × 10 维，expert model + MLLM 混合 | 说明「混合评测」已是共识；Pitch Accuracy 与专家相关只有 0.5544——音乐维度仍是弱项 |
| **Omni-Judge**（[arXiv:2602.01623](https://arxiv.org/abs/2602.01623)） | 系统评估 omni-LLM 能否当 T2AV judge | **A/V 同步维度 τ≈0.11，低于 ImageBind**；语义维度尚可。MLLM 不能替代数值同步指标 |
| **Beyond Time Shifts**（[arXiv:2607.09091](https://arxiv.org/abs/2607.09091)） | 指出同步失败常是「结构性幻觉」而非时间平移；提出 SynthSync | 说明「同步 = 时间对齐」这个假设本身有问题，事件级/因果级同步是下一层 |
| **T2AV-Compass**（[arXiv:2512.21094](https://arxiv.org/abs/2512.21094)）、**PhyAVBench**（[arXiv:2512.23994](https://arxiv.org/abs/2512.23994)）、**MTAVG-Bench**（[ACL 2026](https://aclanthology.org/2026.acl-long.913/)、[2.0](https://arxiv.org/abs/2605.28035)）、**ALIVE**（[arXiv:2602.08682](https://arxiv.org/abs/2602.08682)） | 多说话人对话、物理敏感性、电影级表现力、统一指标 | 赛道在细分：对话/物理/表现力各有专门 benchmark，留给「音频质量 + 音乐 + 测量效度」的缝更清楚 |

### 1.3 指标层：为什么「跑分不可信」本身是最大机会

这是最关键的一节——它决定了我们凭什么说别人做得不够。

**（a）分布类指标已经塌了。**
- FAD 与人类偏好相关仅 **0.14**，而新指标 MAD 是 **0.62**；对音乐属性的平均排序相关 FAD **0.49** vs MAD **0.84**（[ISMIR 2025](https://zenodo.org/records/17811347)）。
- FAD 会被编码器训练任务系统性带偏：Whisper 对信号退化「失明」、VGGish 惩罚合法类内变化，没有通用编码器（[Interspeech 2026](https://arxiv.org/abs/2602.23958)）。
- CLAP 接近 bag-of-words，对只换一个属性的 caption 几乎不敏感（[Don't CLAP, 2026](https://arxiv.org/abs/2609.30540)）。

**（b）MOS 预测器是语音工具，不是音乐/音效工具。**
DNSMOS/NISQA/UTMOS 全部来自语音/通话场景；48 kHz 立体声只有 RF-GML 明确覆盖，但它面向编码失真。音乐方向可用的是 **AudioBox Aesthetics**（四轴、开源、被 AudioMOS 2025 采用）和 **MuQ-Eval**（utterance SRCC 0.838，但自报对音乐结构失真不敏感）。**「音乐/音效 + 48k 立体声 + 开源 + MOS 校准」四者齐全的模型：没有。**

**（c）MLLM judge 不能单独用。**
2026-10 的四探针实验（MusicEval 2,748 clips）：去掉音频后没有 judge 超过 prompt 地板；4 个小 judge 的 pairwise 判定 **69–99% 跟的是槽位不是质量**；改措辞带来的波动 ≈ 换 judge；Qwen3-Omni 质量相关仅 **0.31**（单专家 0.61）。Gemini 类在语音 8 维上 5/8 维与人-人差距 ≤0.07，但换模型必须重校准。**结论：judge 只能做语义/归因/预筛，不能替代数值同步与信号指标。**

**（d）同步指标各有硬边界。**
- SyncNet LSE-D/LSE-C：只在有人脸、正脸、说话/唱歌时可用；单位不是秒。
- SyncNet LSE-D/LSE-C：定义是 SyncNet 嵌入空间的 L2 距离（**不是秒、不是概率**）；Wav2Lip 好模型 6.39–6.65 / 7.49–7.89，差模型 >10 / <3；只在正脸可检测、有语音/唱歌时有效，跨实现不可比。
- DeSync（Synchformer，21 类网格，±2 s）：V2A/JAVG 的事实标准；做得好 ≈0.45–0.55 s，没做时间条件化 ≈1.2 s；只给一个全局偏移，多事件会被平均掉；在 JavisDiT 判别集上 AUROC 仅 0.5742、Acc 0.396。
- AV-Align：**AUROC 0.5296**，接近随机（JavisDiT 自建判别集）——被大量 V2A 论文当同步指标用，本身就是个警示。
- JavisScore：语义级同步，对帧级偏移不敏感。
- ImageBind score 有 ×100 与 0–1 两种报告尺度（MMAudio 29–33 vs HunyuanVideo-Foley 0.22–0.38），跨论文直接比会错 100 倍。
- 空间一致性：HelixBench（无参考、−100~100）、AVW-4k（有参考 dB）、AudioCanvas（有参考 MSE）——**三种「空间一致性」互不可比**。

**（e）工程 QC 在生成评测里几乎不存在。**
LUFS 只作为生成控制量（Tri-Ergon），clipping 只在数据清洗工具里，相位相关/单声道兼容在母带侧是成熟仪表但**没有一篇生成评测论文把它列进指标表**；StereoFoley 明确说立体声评测「no established metrics exist」。而这正是生成模型真实会犯的错：假立体声（L=R）、16 kHz 假高音质、削波、相位抵消、DC、断音。

### 1.4 模型格局（2026-12 可及性）

| 模型 | 规格 | 带声 | 价格（官方口径） | 评测可用性 |
|---|---|---|---|---|
| **Seedance 2.0**（字节） | 4–15 s，480p–4K，24 fps | 原生（`generate_audio` 默认 true） | 720p ≈¥0.99/s，5 s ≈¥4.97；1080p ≈¥2.48/s | 方舟异步 API；**无 seed**；需余额 ≥¥200 |
| **Seedance 2.5** | 30 s 叙事 | 原生 | 720p ≈¥1.51/s 起 | 更新更强，成本更高 |
| **MAGI-2**（Sand AI） | 4–30 s，仅 1080p | 原生 | **$0.08/s**（5 s $0.40） | 官方需申请；Higgsfield/SandBase 有 API；最便宜的长镜带声 |
| **Gemini Omni 1.2 Flash**（Google） | 3–15 s，360p/720p/1080p/4K，24 fps | 原生 | 按分辨率分档（约 $0.05–0.45/s） | Gemini API / Vertex；SynthID 水印；国内访问与支付要确认 |
| **MiniMax H3 / Hailuo 3** | 4–15 s，native stereo，最多 3 段参考音频 | 原生 | 官方未核到统一单价；CompShare 积分制 | `compshare minimax` CLI 可用（需 API Key） |
| 开源参照 | Ovi 1.1、LTX-2.3、JavisDiT++、MagiHuman、MOVA | 部分原生 | 本地 GPU | 用于「开源天花板」对照；显存/权重需核 |

> 评测成本粗算：4 个闭源 × 60 条 × 5 s ≈ 300 s/模型。MAGI-2 ≈$24、Seedance 2.0 720p ≈¥297、Gemini Omni ≈$30–60、MiniMax 待核；总成本约 **$150–400**（不含人评）。这是可以自己掏钱做的量级。

---

## 2. 竞争点：我们不做第 4 个榜单，做三样没人做的东西

### 2.1 已被占 / 仍是空

| 方向 | 状态 | 谁占了 |
|---|---|---|
| 综合维度跑分（T2AV/I2AV/stereo） | 已占 | VABench |
| audio-centric 分型诊断 | 已占 | PRISM-Bench |
| 物理常识 / anti-physics | 已占 | AV-Phys Bench |
| 多说话人对话 | 已占 | MTAVG-Bench |
| 分布类质量指标 | 已占（且已塌） | FAD/CLAP 系 |
| **测量效度 / 指标校准** | **空** | 没人系统做（只有零散批评论文） |
| **音频工程 QC（相位/单声道/带宽/削波/响度）** | **基本空**（VABench stereo 子任务碰了一点） | 无标准、无阈值、无报告格式 |
| **音乐表演的事件级音画同步** | **空** | PRISM 只指出「音乐最弱」，没给指标 |
| **可解释诊断（哪一段、哪个事件、差多少 ms）** | **空** | 全是分数/pass rate |
| **数据筛选 + 模型评测共用一套指标** | **空** | 数据侧工具与模型 benchmark 是两套东西 |
| 长视频/多镜头/编辑 | 空 | 但离你的经验较远，MVP 不做 |
| I2AV / stereo 深度 | 半空 | VABench 已有，但只有 116 条 stereo prompts |

### 2.2 我们的三个楔子

**楔子 1：Measurement validity（把「分数可不可信」做成贡献）**

现有 benchmark 都在用别人的指标拼盘：DNSMOS 是语音的、CLAP 是词袋、MLLM judge 跟位置。没有人做这件事：**给定一批已知失真（时间偏移、假立体声、带宽限制、削波、相位反转、断音、DC、交流声），量化每个指标/每个 judge 的检出率、误报率、MAE、与人类评分的相关，并给出置信区间。**
这既是方法论贡献（可发论文、可被引用），也是工程贡献（CI 门禁、数据清洗），而且**成本极低**——合成失真不需要 GPU、不需要 API。
一句话：**别人测模型，我们测「测模型的尺子」。**

**楔子 2：Audio production quality（把混音/母带工程指标变成一等评测维度）**

- 8 个信号级指标：integrated LUFS、true peak、clipping ratio、有效带宽、ILD/ICC/双单声道、相位相关/单声道折叠损失、DC offset、断音/交流声。
- 关键不是「能算」，而是：**给出阈值依据、失效条件、按 audio type 分开的判定**（音乐 vs 语音 vs 音效），并且能定位到时间段。
- VABench 的 stereo 子任务有 9 个声学指标，但只覆盖 116 条 stereo prompts、不是主榜；我们把它做成贯穿所有样本的横切维度，并叠加「失真注入 → 检出率」的验证。
- 你独有的洞察（相位/包络盲区、双耳与单声道兼容）正好写进 methodology——**这部分是 AI 抄不走的判断力**。

**楔子 3：Music performance sync（音乐表演的事件级音画同步）**

- 现有同步：DeSync（全局 0.2 s 网格）、LSE（人脸口型）、AV-Align（近随机）。
- 我们要做：按事件类型分开的同步误差分布——撞击/脚步/水/门（foley）、说话口型（speech）、**吉他扫弦/钢琴按键/鼓点/歌声口型（music performance）**。
- 音乐是 PRISM 实测最弱项、AVGen-Bench 的 Pitch 相关只有 0.55、且现有指标对「表演动作 vs 声音」没有专门建模。
- 实现不需要训练大模型：视觉侧用动作/关键点/节拍检测，音频侧用 onset/beat tracking，做**事件级匹配 + 误差分布 + 置信度**；再用人评校准。你的音乐/歌声/MIDI 背景是直接优势。

### 2.3 一句话定位

> **AVQC: the audio-first, interpretable, calibrated evaluation layer for audio-video generation.**
> 不是「谁第一」，而是「这个分数为什么可信、错在哪、下一版怎么改」。

对外叙事（论文/README 第一段）：
1. 现有 AV benchmark 的音频维度建立在 **未经验证的语音指标 + 词袋 CLAP + 位置偏置的 MLLM** 上；
2. 我们提出 **失真注入校准协议 + 制作级 QC + 事件级音乐同步**，在三类模型上验证指标与人评的一致性；
3. 所有指标 CPU 可跑、开源、可复现，**并作为 agent skill 分发**，让任何实验室在「评测音视频模型」时可以直接调用。

---

## 3. 第一版 MVP：5 个工作日，一个仓库，一份榜单

### 3.1 MVP 边界（明确不做什么）

- **只做 T2AV**，不做 I2AV / 视频编辑 / 长视频（v0.2 再说）。
- **只做 4 个闭源 + 2 个开源参照**，不做全市场覆盖。
- **只做 60 条 prompts**（6 类 × 10），不追求 900 条。
- **不做论文级完整消融**；先出「可复现的 v0.1 + 榜单 + 一篇技术报告」。
- **不碰前雇主任何数据/代码/内部指标**；只用公开 API 与公开数据。
- **不训练新模型**；只做测量与校准。

### 3.2 交付物（一个仓库，四层）

```
avqc/
├── avqc/                 # 测量库（CPU-only：numpy + scipy + ffmpeg）
│   ├── io.py             # 解码/探测/时间轴
│   ├── metrics/          # loudness, bandwidth, stereo, phase, artifacts, sync
│   ├── pipeline.py       # 批处理扫描
│   ├── report.py         # JSON / CSV / 自包含 HTML
│   └── cli.py            # avqc scan / bench submit
├── benchmark/
│   ├── prompts/          # 60 条分层 prompts + 事件脚本（JSONL）
│   ├── protocol.md       # 评分协议、人评协议、judge 协议
│   ├── synthetic/        # 失真注入器 + 已知标签集（≥200 变体）
│   └── leaderboard.md    # 榜单 + 版本/日期/成本
├── skill/SKILL.md        # agent skill：装完即可「评测一个 AV 模型」
├── docs/                 # methodology（含失效条件）、metrics、benchmark
└── CITATION.cff
```

四层能力：
1. **测量库**：8 个信号指标 + 同步偏移（毫秒 + 置信度）+ 解释报告。
2. **校准集**：干净片段 × 8 类失真 × 参数网格 → ≥200 个带标签变体；指标按 MAE / 检出率 / 误报率排名。
3. **模型榜单**：60 prompts × 6 模型；5 个分项 + 总表；人评抽检校准。
4. **Agent skill**：`SKILL.md` 触发词覆盖「评测音视频生成 / 检查音画同步 / 音频质量 / benchmark 我的模型」，一条命令出报告 + 可提交的 JSON。

### 3.3 数据设计：60 条 prompts，6 类 × 10 条

每条 prompt 不是一句描述，而是一个**可核验的音频脚本**：

```json
{
  "id": "music-03",
  "category": "music_performance",
  "prompt": "A guitarist strums an acoustic guitar ... one continuous shot, no cuts",
  "duration_s": 5,
  "visual": {"subject": "guitarist", "action": "strumming", "camera": "medium shot"},
  "audio_script": [
    {"t": 0.0, "event": "ambience", "source": "room", "expected": "low room tone"},
    {"t": 1.2, "event": "strum", "source": "guitar", "expected": "6-string chord, onset aligned with right hand"},
    {"t": 2.6, "event": "strum", "source": "guitar", "expected": "second chord"},
    {"t": 4.0, "event": "sing", "source": "voice", "expected": "hummed line, lip sync (optional)"}
  ],
  "coupling_tests": ["music_performance_sync", "instrument_timbre_match"],
  "negative_checks": ["no drums", "no synth pad"],
  "difficulty": "hard"
}
```

六类（每类 10 条）：
1. **Foley / material**：玻璃杯、金属锅、木椅、脚步（木/砾石）、关门、纸、水、气球、锤子、陶瓷——测材质/力度/onset。
2. **Speech / dialogue**：正脸说话、画外说话、耳语、双人对话、电话音、人群+单人、情绪、旁白、音乐垫底（ducking）、儿童声——测口型/可懂度/混音。
3. **Music performance**：吉他扫弦、钢琴按键、鼓、小提琴、乐队、DJ、军乐队、MV 对口型、无表演的 ambient、舞蹈踩点——测 beat/note 级同步。
4. **Ambience / space**：空房间混响、森林、海浪、街道、室内外切换、洞穴、隧道、雨打屋顶、咖啡馆、图书馆静音——测空间/混响/画外声。
5. **Multi-source / mix**：厨房（煎炒+切+说话）、工地、市场、体育场+解说、车内（引擎+广播+说话）、游戏场景、交响+掌声、打斗（撞击+音乐）、自然纪录片旁白、派对——测混音/声源层次。
6. **Physical / causal**：倒水（水位）、轻重物体落地、空/实心敲击、气球充气、玻璃 vs 塑料、大小动物脚步、物体破碎、弹跳、倒液体、轻关 vs 摔门——测材质/因果（与 AV-Phys 区分：我们做 severity + 信号级）。

另加 **12 条 anti/negative**：静止无事件（只允许环境声）、声源可见但应无声（如默片表演）、画外声、错误材质诱导——测「幻觉音/缺失音」。

### 3.4 指标与协议：分四层，成本从低到高

| 层 | 内容 | 覆盖 | 用途 |
|---|---|---|---|
| **T0 工程 QC**（全量、免费） | LUFS/TP/clipping、带宽、ILD/ICC/双单声道、相位/单声道损失、DC、断音/交流声 | 全部 clip | 抓「假高音质/假立体声/爆音」；数据筛选同款 |
| **T1 无参考质量** | AudioBox Aesthetics（PQ/CE/PC/CU）、MuQ-Eval（音乐）、DNSMOS（仅语音子集）、DeSync、LSE（仅人脸子集） | 全部 / 子集 | 质量与同步的粗筛 |
| **T2 语义/耦合** | CLAP（粗对齐，不当质量分）、ImageBind、事件级 onset 匹配（我们自己的 sync）、beat/note 对齐（音乐子集）、空间声像一致性（立体声子集）、MLLM rubric（语义/归因） | 子集 | 联动效果与失败归因 |
| **T3 人工 gold** | 盲 2AFC pairwise × 4 维（整体音频质量 / 音画同步 / 音乐表演 / 混音）+ 绝对分抽检 | 分层 30–40 条 × 6 模型 | 校准所有自动指标；报 bootstrap CI + 评分员一致性 |
| **T4 校准** | 合成失真检测率/误报率/MAE；judge 四探针（去音频/换 clip/换序/换措辞）；与人类相关（pooled + within-model） | 全部指标 | 论文的核心贡献；榜单的可信度声明 |

评分呈现：
- **不用一个总分糊住**。5 个分项：Audio Quality / Mix & Production / AV Sync / Music Performance / Physical & Semantic Grounding。
- 榜单给：分项分 + 按类别雷达 + 失败样例 + 每项置信区间 + 版本/日期/成本。
- 报告必须写：**「哪些指标在什么条件下会失效」**（methodology 一页），这是区别于黑箱榜单的地方。

### 3.5 5 天执行计划

| 天 | 产出 | 验收 |
|---|---|---|
| D1 | 测量库 + 单测（响度/true peak/削波/带宽/立体声/相位/断音/同步）+ demo 报告 | 合成信号全部通过；demo 能跑出 HTML |
| D2 | 失真注入器 + 校准集（≥200 变体）+ 指标 MAE/检出率表 | 同步 MAE < 40 ms；8 类失真检出率 ≥90%、误报率 ≤10% |
| D3 | 60 prompts + 事件脚本；调 6 个模型（每模型 1 seed × 60 条） | 360 条 clip 入库；prompt 歧义评审（自评+1 位同事） |
| D4 | T0/T1/T2 自动指标全量；T3 人评（3–5 位音频/音乐背景，分层 100 对盲评）；T4 校准 | 指标-人评 Spearman；judge 四探针结果；榜单 v0 |
| D5 | 报告 + README + SKILL.md + CITATION.cff + 发布（GitHub/HF/arXiv-ready） | 陌生人 10 分钟能跑出报告；榜单可提交；公开样例与免责声明 |

时间盒铁律：**D5 必须发 v0.1，然后开始投递**；v0.2（真实数据效用研究、更长榜单、更多模型）在面试期间做，作为「还没做完」的钩子。

### 3.6 成本估算（MVP）

| 项 | 估算 |
|---|---|
| MAGI-2：60 × 5 s × $0.08 | ≈ $24 |
| Seedance 2.0 720p：60 × 5 s × ¥0.99 | ≈ ¥297 |
| Gemini Omni 1.2 Flash：60 × 5 s（720p 档） | ≈ $30–60 |
| MiniMax H3：60 × 5 s（积分制，待核） | ≈ $30–60 |
| 开源参照（本地/租卡） | ≈ $0–50 |
| 人评（3–5 位专家 × 100 对 × 2 h） | ¥3,000–8,000（自请同事则接近 0） |
| **合计** | **≈ $150–400 + 人评** |

### 3.7 开源与分发（含「被抄/不招我」的博弈）

**发布分层：**

| 层 | 时间 | 内容 | 理由 |
|---|---|---|---|
| **v0.1 公开** | 投递前（D5） | 测量库 + 合成校准集 + 60 prompts + v0.1 榜单 + methodology（含失效条件）+ SKILL.md | 把「我设计过评测协议」从不可验证变成可验证；给面试官 5 分钟可读的证据 |
| **v0.2 留手** | 拿到 offer 后 / 2027 | 真实数据效用研究（筛 vs 不筛 → 下游 WER/同步改善）、更大榜单、论文 | 面试谈资；「还没做完」的钩子 |
| **永远不发** | — | 前雇主数据/代码/内部指标/生产阈值；未公开的模型内部信息 | 合规红线，也是真正的护城河 |

**分发路径（现代版）：**
1. **arXiv + 技术报告**：定位是「evaluation infrastructure」而非 leaderboard，引用友好。
2. **X / 小红书 / 知乎**：发「3 个反直觉结论」——FAD 与人类相关 0.14、MLLM judge 69–99% 跟位置、假立体声没人测；每条带图。
3. **Agent skill hub**：`SKILL.md` + CLI，发布到 Claude Skills / DSH / agentskills 等 hub；触发词覆盖「评测音视频生成/检查音画同步/benchmark 我的模型」。**这是最关键的杠杆**：其他实验室的研究员或 agent 接到同类任务时会自然路由过来，跑完生成可提交的结果 → 榜单有增量 → 引用增长。
4. **HF Space / GitHub Pages**：在线 demo：上传一段视频 → 出 QC 报告；提交 JSON → 榜单。
5. **CITATION.cff + Zenodo DOI**：让「引用」比「抄袭」更便宜。

**关于「开源后别人不需要招我」：**

- 会被拿走的是代码（几百行、可复刻）；不会被拿走的是：失效条件与阈值的判断、榜单的维护者位置、持续更新的可信度、以及「看到结果能解释为什么」的能力。
- 大公司不会直接接一个 v0.1 工具进生产——要有人维护、定阈值、处理长尾。如果部门到了需要这个能力的规模，最便宜的解法是招写它的人。
- 你真正的风险不是「被抄」，是「做出来但 req 关了」。所以 5 天时间盒 + 先发 v0.1 + 立刻投递。
- 面试必问「哪些是你定的、哪些是 AI 写的」：**指标选型、失效条件、合成协议、阈值取舍、榜单解读是你的；脚手架是 agent 的。** 这句话比多 20 个 star 有用。
- 利益冲突要主动写：现职字节、Seedance 2.0 是参评模型之一；用公开 API、公开协议、公开数据，评审可复现。

### 3.8 验收标准（Definition of Done，v0.1）

- [ ] `pip install -e .` 后 `avqc --help` 可用；陌生人 10 分钟跑出报告。
- [ ] 8 个信号指标 + 同步偏移全部实现，每个都有定义出处 + 失效条件。
- [ ] 合成校准集 ≥200 个带标签变体；同步 MAE < 40 ms；8 类失真检出率/误报率表。
- [ ] 60 prompts × 6 模型 = 360 clips 跑完；榜单含 5 分项 + CI + 版本/成本。
- [ ] 人评 3–5 人 × 100 对；报告 pooled 与 within-model 相关。
- [ ] SKILL.md 能被 agent 直接安装使用；一条命令出报告。
- [ ] 合规自查：无前雇主资产、数据 license 清楚、生成样例标注来源与日期。
- [ ] CITATION.cff + 公开 roadmap（v0.2 未完成项）。

---

## 4. 需要你拍板的四件事

1. **定位选哪个**：A) 评测基础设施（工具 + 校准 + 小榜单，推荐）；B) 纯榜单（更快出曝光，但会被三座大山压住）；C) 数据筛选工具（handoff 的方向，离模型评测远一点）。
2. **模型预算与账号**：MAGI-2（SandBase/Higgsfield）、Seedance（ARK SSO 需刷新 + ¥200 余额）、Gemini（API Key/地区）、MiniMax（CompShare Key）——哪些你现在能直接调？
3. **人评资源**：能否找到 3–5 位音频/音乐背景的同事做 2 小时盲评？不能的话 MVP 先做 1–2 人 pilot，公开榜单延后。
4. **时间盒**：5 个工作日发 v0.1、第 6 天开始投递，是否接受？

---

## 附录：核心参考链接

- VABench: https://openaccess.thecvf.com/content/CVPR2026/html/Hua_VABench_A_Comprehensive_Benchmark_for_Audio-Video_Generation_CVPR_2026_paper.html · https://arxiv.org/abs/2512.09299
- PRISM-Bench: https://arxiv.org/abs/2609.04867 · https://huggingface.co/spaces/prismbench/prismbench-leaderboard
- AV-Phys Bench: https://arxiv.org/abs/2605.07061 · https://huggingface.co/datasets/ZijunCui/AV-Phys-Bench · https://github.com/ZijunCui02/AV-Phys
- JavisDiT: https://arxiv.org/abs/2503.23377
- HelixWorld / HelixBench: https://arxiv.org/abs/2609.38123
- AudioCanvas / PrismAudio: https://arxiv.org/abs/2511.18833
- AVW-4k / AV-CDiT: https://arxiv.org/abs/2512.00883
- AVGen-Bench: https://arxiv.org/abs/2604.08540
- Omni-Judge: https://arxiv.org/abs/2602.01623
- Beyond Time Shifts: https://arxiv.org/abs/2607.09091
- FAD 元评测（ISMIR 2025）: https://zenodo.org/records/17811347
- FAD 编码器偏置（Interspeech 2026）: https://arxiv.org/abs/2602.23958
- Don't CLAP: https://arxiv.org/abs/2609.30540
- MLLM audio judge 四探针: https://arxiv.org/abs/2610.13247
- AudioBox Aesthetics: https://arxiv.org/abs/2502.05139
- MuQ-Eval: https://arxiv.org/abs/2603.22677
- StereoFoley: https://machinelearning.apple.com/research/stereofoley-object-aware-stereo-audio
- SyncNet / Wav2Lip LSE: https://github.com/Rudrabha/Wav2Lip/tree/master/evaluation/scores_LSE
- Synchformer: https://github.com/v-iashin/Synchformer
- Seedance 2.0 模型卡: https://arxiv.org/abs/2604.14148
- Gemini Omni 1.2 Flash: https://replicate.com/google/gemini-omni-1.2-flash
- MAGI-2: https://higgsfield.ai/blog/higgsfield-magi-2
