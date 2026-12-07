# 音视频生成 Benchmark 核实：VABench / PRISM-Bench / AV-Phys Bench

> 核实时间：2026-12。范围：三个 2026 年发表的 audio-video generation benchmark 的关键细节，外加 2025–2026 年同类 benchmark 清单。
> 方法约束：web_search ≤ 8 次（实际用 3 次）；只读 abstract / HTML 页面，不抓 PDF 全文；每节核实完立即落盘。文中「未找到」表示在 abstract/HTML 与公开页面范围内无法证实。

## 结论先行（5 条）

1. **三个 benchmark 是互补的三条轴，不是三个竞品**：VABench 是「生成质量全面体检」（15 维、T2AV/I2AV/stereo，778+521 样本 + 116 条 stereo prompts）；PRISM-Bench 是「audio-centric 分型诊断」（900 样本，audio type × visibility 正交，35 criteria）；AV-Phys Bench 是「物理常识专项压力测试」（321 prompts，5 维 binary rubric + 53 条 Anti-Physics）。三者共同指向同一结论：**语义对齐已较好，物理/接地/音乐/控制仍是短板**。
2. **三家的分数不可直接横向比较**：VABench 混用 expert metrics（DNSMOS/NISQA/ViCLIP/CLAP/ImageBind/Synchformer 等）与 MLLM 1–5 分；PRISM 用 GT-calibrated 的 0–10 per-cell 求和；AV-Phys 用 strict-conjunction pass-rate。Scale 与口径都不同，只能比较「排名与 failure 趋势」。
3. **评测协议正从「单模型打分」转向「参考锚定 + judge 对齐」**：PRISM 用 blind side-by-side vs GT + GT 归一化；AV-Phys 用 per-prompt rubric + ReAct agent；VABench 用双轨自动化 + user study。MLLM-as-judge 已是事实标准，但三家都做了 human 对齐验证（PRISM >70% agreement；AV-Phys human gold standard；VABench Pearson 相关）。
4. **规模已不是瓶颈，覆盖与诊断力才是**：1415 / 900 / 321 条都能给出按类别、维度、场景切分的 failure profile；相比之下百万级 clip 的 TAVGBench 对 2026 年的诊断需求帮助有限。小规模 + 精细 rubric + 标签化分层是当前主流方法论。
5. **模型格局高度一致**：Seedance 2.0 在 PRISM-Bench 三个子集与 AV-Phys 均第一（VABench 发表时只有 Seedance 1.0-Lite）；闭源显著强于开源；共性短板集中在 **cross-modal grounding、audio-visual physics、transition 场景、on-screen music**。

## 总表

| Benchmark | Venue | 规模 | 任务 | 维度体系 | 指标 / 协议 | 评测模型 | 一句话结论 | 开源 |
|---|---|---|---|---|---|---|---|---|
| **VABench** | CVPR 2026 | 778 T2AV + 521 I2AV + 116 stereo prompts | T2AV / I2AV / stereo | 15 维 = 8 expert-model + 7 MLLM；7 大内容类 | 双轨（expert metrics + MLLM macro 1–5 / micro QA）；stereo 另用 9 项声学指标 + 人工；6 人 user study 对齐人类偏好 | Veo3-Fast、Wan2.5 Preview、Sora2；Seedance-1.0-Lite / Wan2.2-TI2V / Kling2.5-Turbo × ThinkSound / MMAudio | 无模型能同时兼顾语义、同步、真实感；端到端 AV > 解耦 V+A | 论文给出 Project Repository（github.com/tanABCC/VABench），本次未能打开验证 |
| **PRISM-Bench** | ACM MM 2026 | 900 样本（On/Off/Mixed 各 300），≤8s | T2AV | audio type（Speech/Music/Sound）× visibility（On/Off-screen）；4 维 + 35 criteria | GT-calibrated 0–10 per-cell；blind side-by-side；2-stage judge（Gemini-3.1-pro-preview, T=0）；>70% human agreement | Seedance 2.0、Kling v3 Omni、Veo 3.1、Veo 3.0、Sora 2、LTX-2、Ovi、MOVA | Seedance 2.0 三个子集第一；闭源 >> 开源；on-screen music / grounding 仍弱 | 数据未开源；evaluation code + leaderboard 公开（HF Space） |
| **AV-Phys Bench** | NeurIPS 2026 | 321 prompts（268 physics-following + 53 anti），2,763 条 rubric statements | T2AV（physics） | 3 类场景 × 4 子类（含 anti）；5 维（V-SA/A-SA/V-PC/A-PC/AV-PC） | 逐 prompt 手写 binary Y/N rubric，strict conjunction；human 3 人 majority；AV-Phys Agent 自动评 | Seedance 2.0、Kling 3.0 Omni、Veo 3.1；LTX-2.3、Ovi 1.1、JavisDiT++、MagiHuman | Seedance 2.0 overall PC 0.660 最强；SA→PC→AV-PC 递降；transition 与 anti-physics 是前沿 | 全开源（HF dataset + GitHub code） |

---

## 1. VABench（CVPR 2026, Hua et al.）

**来源**
- CVPR 2026 Open Access（abstract，页码 pp. 23345–23355）：https://openaccess.thecvf.com/content/CVPR2026/html/Hua_VABench_A_Comprehensive_Benchmark_for_Audio-Video_Generation_CVPR_2026_paper.html
- arXiv:2512.09299（HTML 版）：https://arxiv.org/abs/2512.09299
- 项目仓库（论文脚注给出，本次环境打不开 GitHub，未验证）：https://github.com/tanABCC/VABench
- CVPR 2026 virtual poster 页：https://cvpr2023.thecvf.com/virtual/2026/poster/39684

### 1.1 三个任务

| 任务 | 定义 | 关键难点 |
|---|---|---|
| T2AV（text-to-audio-video） | 从文本语义生成连贯的音视频序列 | 高保真运动一致性 + 跨模态语义对齐 |
| I2AV（image-to-audio-video） | 从单张静态图推断运动并生成同步音频 | 动作合理性、时序连贯、精确音画对齐 |
| Stereophonic（stereo audio-video generation） | 文生带明确空间线索的双声道音频（116 条指定左右声源的 prompts） | 空间解释准确性与声道分离 |

### 1.2 15 个维度（8 个 expert-model + 7 个 MLLM）

**A. Expert model-based（8 个，量化感知质量）**

| # | 维度 | 实现/指标 |
|---|---|---|
| 1 | Uni-modal Audio Quality – SpeechClarity | DNSMOS 的 OVRL 分数（仅 human linguistic 子集） |
| 2 | Uni-modal Audio Quality – SpeechQual&Nat | NISQAv2（mos-only weights）预测 MOS |
| 3 | Uni-modal Audio Quality – AudioAesthetic | Audiobox 的 CE/CU/PC/PQ，聚合式 (CE+CU+PQ−PC)/4 |
| 4 | Cross-modal Semantic Alignment – Text-Video Align | ViCLIP 视频-文本相似度 |
| 5 | Cross-modal Semantic Alignment – Text-Audio Align | CLAP 余弦相似度 |
| 6 | Cross-modal Semantic Alignment – Audio-Visual Align | ImageBind 联合嵌入相似度 |
| 7 | Temporal Synchronization – Desync | Synchformer 预测音画失同步偏移（首尾各 4.8s） |
| 8 | Temporal Synchronization – Lip-Sync | 仿 LatentSync 的 lip alignment confidence（仅检测到 talking head 时） |

**B. MLLM-based（7 个，judge 打分）**

| # | 维度 | 打分方式 |
|---|---|---|
| 9 | Macro – Alignment | 1–5 分，评音画时序同步 + 语义对应 |
| 10 | Macro – Artistry | 1–5 分，评融合的美学与表达性（风格统一、创作意图） |
| 11 | Macro – Expressiveness | 1–5 分，评音频的故事性/情绪与画面叙事的配合 |
| 12 | Macro – Audio Realism | 1–5 分，评音频物理合理性（响度、音色符合声学规律），virtual worlds 类别除外 |
| 13 | Macro – Visual Realism | 1–5 分，评画面物理合理性（光照、运动流畅），virtual worlds 除外 |
| 14 | Micro – Audio QA Pairs | 每个样本 3–7 题，判分 = Σ(C_i/K_i)/N（平均准确率） |
| 15 | Micro – Visual QA Pairs | 每个样本 3–7 题，同一公式 |

补充：stereo 任务另用 9 个核心声学指标 + 人工检查，分两个维度——Spatial Imaging Quality（stereo width / imaging stability / level stability / inter-channel temporal consistency）与 Signal Integrity & Compatibility（phase coherence、mono downmixing fidelity、Mono Compat 等）。

### 1.3 数据与提示词规模

- **T2AV：778 个样本；I2AV：521 个样本**（论文 Sec. 3.2）。
- **Stereo：116 条指定左右声源的 prompts**（Sec. 3.1.1）。
- 七个内容大类：Animals、Human Sounds、Music、Environmental Sounds、Synchronous Physical Sounds、Complex Scenes、Virtual Worlds（最后一类仅 T2AV）。
- 数据构造：T2AV 用专家模板 + LLM 批量生成 prompts，再生成 VQA/AQA pairs 并由人工校验；I2AV 人工挑选高质量图片、MLLM 生成统一音视频描述，人工复核听觉推断与问题可判别性。

### 1.4 评测了哪些模型

- **端到端 AV 模型（3 个）**：Veo3-Fast、Wan2.5 Preview、Sora2（均走官方 API；720P 输出，音频抽 48kHz stereo）。
- **解耦 V+A 组合（3 视频模型 × 2 音频模型 = 6 组）**：视频生成器 Seedance-1.0-Lite、Wan2.2-TI2V、Kling2.5-Turbo；音频模型 ThinkSound light、MMAudio。
- **User study**：6 名专业评测员对代表性视频子集打分（仅 3 个系统：Veo3、Seedance+MMAudio、Wan2.2+ThinkSound），1–5 分，覆盖 semantics / synchronization / realism 三个聚合维度，算人工 vs benchmark 的 pairwise win rate 的 Pearson 相关（论文称强相关）。

### 1.5 主要结论 / 模型短板

- **没有模型能同时做好语义一致性、音画同步与真实感**（论文原话：semantic consistency, synchronization, and realism are difficult to achieve simultaneously）。
- T2AV：Veo3 综合最强，尤其在 audio quality 与 cross-modal semantic alignment；Sora2 真实感强但 audio aesthetics 与同步偏弱；Wan2.5 的 AV 同步最好（尤其 Lip-Sync），语义对齐略逊。
- 纯视觉模型里 Kling 视觉质量几乎全项最高；Kling+MMAudio 是最强 V+A 组合；但**端到端联合训练的 AV 模型整体优于解耦 V+A**。
- I2AV：三个 AV 模型排序与 T2AV 一致；Seedance 视觉最强，Seedance+MMAudio 在主要指标上最好。
- 结论落点：benchmark 与人类偏好强相关，但揭示「语义—同步—真实感」三者难以兼得，是当前核心短板。

---

## 2. PRISM-Bench（ACM MM 2026）

**来源**
- ACM DL（MM '26, DOI 10.1145/3767308.3836100）：https://dl.acm.org/doi/10.1145/3767308.3836100
- arXiv:2609.04867（v2, 2026-09-09；19 页，含附录）：https://arxiv.org/abs/2609.04867
- 公开 leaderboard / 评测代码（HF Space）：https://huggingface.co/spaces/prismbench/prismbench-leaderboard

### 2.1 定位与 900 样本构造

- 定位：**首个 audio-centric 的 T2AV 诊断型 benchmark**——不把音频当视频质量的附属，而是按 audio type × grounding condition 做结构化诊断。
- 规模：**900 个 human-verified 样本**，组织为**三个 visibility-aware 子集各 300 条**（On-screen / Off-screen / Mixed）。基本评测单元为 **≤8 秒** 的 audio-video clip。
- 来源池：公开网络音视频 + 机构商业授权/购买素材（因此不可再分发）。用 PySceneDetect 切分候选 scene，按 Movie / Dialogue-centric / Documentary / Concert / Daily-life 平衡，同时监控 Speech/Music/Sound 与 On-screen/Off-screen 覆盖。
- 标注流水线（四段）：
  1. **Multi-Modal Captioning**：Gemini 2.5 Pro 生成 visual caption + audio caption；
  2. **Audio-only Captioning**：抽音轨喂 Qwen3-Omni（纯音频输入比音视频输入更准），并产出语言等辅助属性；
  3. **GPT-5 Chat Fusion**（gpt-5-chat-latest-2025-08-07）：融合两路 caption，产出结构化标签（该 clip 含哪些 audio type、声源是 On-screen 还是 Off-screen）；
  4. **Human Correction**：900 条全部人工核验同步描述、语音内容、副语言线索、音乐/环境声事件、audio type 与 visibility 标签。

### 2.2 两个正交轴与四个维度

- **轴 1：audio type** = Speech / Music / Sound（每类有独立的 type-aware 细项）。
- **轴 2：sound-source visibility** = On-screen vs Off-screen；两轴组合出三个评测 setting：**On-screen、Off-screen、Mixed**。
- **四个感知维度（35 条 fine-grained criteria）**：
  1. **Audio-Visual Coherence**：音频是否 grounding 到可见事件与发声源；只在有画面 grounding 时激活（On-screen 与 Mixed 的 On-screen 部分；纯 Off-screen 不激活）。关注时序对齐与物理合理性。
  2. **Audio Quality**：音频信号本身的感知保真与技术真实感（Speech 自然度/清晰度；Music 音色/节奏/音乐连贯；Sound 物理可信、无明显合成伪影）。
  3. **Audio Expressiveness**：是否传达恰当情绪、氛围、场景支撑（Speech 说话风格/情绪；Music 情绪与表现力；Sound 氛围贡献）。
  4. **Prompt Following**：只评音频侧对文本指令的遵循（Speech 内容与嗓音特征；Music 风格/配器/情绪；Sound 事件准确性与质感）。

### 2.3 评测协议

- **Tag-conditioned evaluation**：按人工核验的激活标签，只把相关维度与 rubric 送进 judge。
- **Blind side-by-side**：judge 同时收到「生成样本 + GT 参考」两段视频，每条视频开头加 0.5s 黑色标识帧（标 "1"/"2"，评审时忽略），不告知哪条是生成、哪条是 GT。
- **Two-stage judge**：Stage 1 用合并后的 clip + 激活标签评 AV Coherence / Audio Quality（无 caption）；Stage 2 用人工核验 caption（同时作为生成 prompt）评 Audio Expressiveness / Prompt Following。judge 为 **Gemini-3.1-pro-preview**，temperature=0。
- **Absolute scoring with evidence**：对两个候选分别按固定 rubric 独立打 pointwise 分（不是只给相对偏好），并输出简短 evidence trace。
- **GT-calibrated 归一化**：每个 metric×audio-type cell 的模型均分先除以配对 GT 均分，再缩放到全局 GT 均值；Final = 所有激活 cell 之和（表中单格为 0–10 分）。作者称与人类评分 **>70% mean agreement**，且 judge 侧方差远小于模型间差异。
- **未找到**：35 条 criteria 的逐条明细（正文只给词云 Figure 2c 与激活逻辑，未在可见 HTML 正文列出完整清单）。

### 2.4 评了哪些模型、结论

- **8 个系统**：闭源/商业 5 个——**Seedance 2.0、Kling v3 Omni、Veo 3.1、Veo 3.0、Sora 2**；开源 3 个——**LTX-2（19B dev）、Ovi、MOVA**。
- 结果（On-screen 子集 Final）：Seedance 2.0 **97.73** > Kling-v3-omni 85.99 > Veo 3.1 84.11 > Veo 3.0 83.52 > Sora 2 69.82 > LTX-2 49.50 > MOVA 45.04 > Ovi 40.15（GT 参考 91.78；单格 0–10、Final 为 cell 求和）。
- Off-screen 子集同样由 Seedance 2.0 第一（78.11，GT 71.10），其后 Kling 72.76、Veo 3.1 67.03、Veo 3.0 66.08、Sora 2 61.83，开源三强 34–40。
- **主要结论**：
  1. 前沿闭源 vs 开源存在**显著性能差距**；
  2. Seedance 2.0 三个子集均第一，但 factorized 分数暴露「总分掩盖的短板」——**On-screen 的 AV Coherence 低于其 audio quality / expressiveness / prompt following**，Off-screen 的 Sound Prompt Following 落后于 Speech/Music；
  3. 当前范式**overfit 感知保真**，在复杂 grounding 与控制任务上弱，**music 与 synchronized On-screen audio 尤其明显**（Conclusion 原话：audiovisual grounding remains a major challenge, especially for on-screen music）；
  4. 生成样本可在 quality/expressiveness/prompt following 上超过 GT，但 AV Coherence 仍低于 GT——说明协议不会机械偏向参考视频。

### 2.5 开源情况

- **数据：未开源**。因授权/再分发限制，音视频数据保留在受控内部环境，仅公开 leaderboard 与数据访问政策。
- **code：部分开源**。公开 leaderboard + evaluation code（HF Space: prismbench/prismbench-leaderboard）；训练/生成模型代码不涉及。

---

## 3. AV-Phys Bench（NeurIPS 2026, arXiv:2605.07061）

**来源**
- arXiv:2605.07061（v3, 2026-11-07；NeurIPS 2026 Evaluations & Datasets Track）：https://arxiv.org/abs/2605.07061
- 项目主页（taxonomy / leaderboard / 视频样例）：https://zijuncui.com/AV-Phys/
- 数据集（HF）：https://huggingface.co/datasets/ZijunCui/AV-Phys-Bench
- 代码（含 AV-Phys Agent）：https://github.com/ZijunCui02/AV-Phys

### 3.1 三类场景（scene-evolution taxonomy）

核心问题：**joint AV 生成模型是真懂 audio-visual physics，还是只会生成「看起来/听起来合理」但违反物理的帧与声？** 按「clip 内物理如何演化」分三类，每类含 3 个 physics-grounded 子类 + 1 个 Anti-Physics 子类：

| 类别 | 定义 | 子类 | prompts |
|---|---|---|---|
| C1 Steady State | source、action、environment 三者全程不变 | source_material、source_anchoring、sound_persistence、anti | 159（其中 physics-following 127） |
| C2 Event Transition | 一个离散 action 改变 source 状态（如敲击、倒水、开关） | source_body、source_excitation、source_radiation、anti | 119（physics-following 105） |
| C3 Environment Transition | source 固定，但传播路径/环境改变（如开门、进出隧道） | propagation_medium、enclosure_geometry、sound_attenuation、anti | 43（physics-following 36） |
| **合计** | 覆盖 **41 条 audio-visual physics principles** | | **321 prompts = 268 physics-following + 53 Anti** |

### 3.2 5 个指标与打分方式

五个维度（不是普通 MLLM judge 打分，而是**逐 prompt 手写 binary Y/N rubric**）：

| 维度 | 全称 | 评什么 |
|---|---|---|
| V-SA | visual semantic adherence | prompt 描述的视觉实体是否出现 |
| A-SA | audio semantic adherence | prompt 描述的声音是否出现 |
| V-PC | visual physical commonsense | 画面是否遵守物理（运动、接触、材质行为） |
| A-PC | audio physical commonsense | 音频是否遵守物理（音色、衰减、传播、频谱内容） |
| AV-PC | cross-modal physical commonsense | 音视频是否指向**同一个物理事件**：causal / temporal / spatial / source-identity coupling |

- **打分方式**：每个 prompt 有手写 rubric，平均 **8.6 条 Y/N 陈述**（全库 2,763 条）；每条给 binary Yes/No。**一个 clip 只有在某维度下所有陈述都为 Yes 时才算通过该维度**（strict conjunction）。
- **聚合**：SA = V-SA ∧ A-SA；PC = V-PC ∧ A-PC ∧ AV-PC；Both = SA ∧ PC。分数 = 通过该口径的 clip 比例（pass-rate ∈ [0,1]）。
- **Human eval 是 gold standard**：10 名内部标注员，每条由 3 人评（majority vote）；UI 同步网格展示 7 个模型输出。
- **自动评测**：AV-Phys Agent——ReAct-style agentic evaluator，MLLM（Gemini-3.1-Pro-preview 或 Qwen3-Omni-30B-A3B-Instruct）+ deterministic acoustic measurement tools（音频 DSP + 视觉抽帧检查工具），也对比了标准 MLLM-as-judge baseline；agent 与人类排名更接近（作者称 close alignment），可规模化复现。

### 3.3 评测模型（3 闭源 + 4 开源）

- **闭源（3）**：**Seedance 2.0（ByteDance）、Kling 3.0 Omni、Veo 3.1**。
- **开源（4）**：**LTX-2.3、Ovi 1.1、JavisDiT++、MagiHuman**。
- 统一 8 秒、16:9 左右、native synchronized audio。

### 3.4 Seedance 2.0 overall 0.660 的含义

- 0.660 = **Seedance 2.0 在 268 条 physics-following prompts 上的 overall PC pass rate**（Table 3 的 PC 列；human eval，严格 conjunction V-PC ∧ A-PC ∧ AV-PC）。即约 66% 的生成 clip 三条物理维度全过。
- 同表 SA = 0.903、Both = 0.653；分维度：V-SA 0.940 → AV-PC 0.750（Table 2），说明「语义对了、物理没对」。
- 对照：Kling 3.0 Omni PC 0.343、Veo 3.1 PC 0.216；开源最强 LTX-2.3 仅 0.097，Ovi 1.1 0.015，JavisDiT++ 0.000，MagiHuman 0.004。
- 含义：0.660 是「最强模型在 three-dimension conjunction 口径下的物理常识成绩」，不是及格线；单看 AV-PC 维度 Seedance 2.0 为 0.750，仍是七模型中最高，但离 1.0 很远。

### 3.5 Anti-AV-Physics prompts

- 定义：每个 scene category 的第 4 个子类，共 **53 条**，prompt 刻意要求生成**违反物理**的音视频行为（违背该 prompt 对应的物理原则，如故意打破因果/时序/空间/声源身份耦合）。用于区分模型是「真的懂物理」还是「只会按物理先验生成」：模型若照字面执行（成功制造物理违规）→ PC 高；若退回默认物理常识 → PC 低。
- 打分仍用同一套 PC rubric（V-PC ∧ A-PC ∧ AV-PC）。
- 结果（Table 5）：Seedance 2.0 从 0.660 掉到 **0.208（−68.5%）**；Kling 3.0 Omni 0.343→0.189（−44.9%）；Veo 3.1 0.216→0.113（−47.7%）。摘要称 proprietary leaders collapse by 45–69%。

### 3.6 主要结论

1. **semantics → physics 的落差**：所有 7 个模型都从 SA 降到单模态 PC 再降到 AV-PC，连 Seedance 2.0 也从 0.940（V-SA）掉到 0.750（AV-PC）。
2. **闭源显著强于开源**，且开源模型出现 A-SA > V-SA 的反转；错误画像不同：开源模型常「没生成出事件」，闭源模型常「画面对了但声音没对」。
3. **transition 是难度前沿**：C1 ≫ C2 ≈ C3；闭源模型在 event/environment transition 上最多掉 61%（如 Kling C1 0.433→C2 0.267）。
4. **Anti-Physics 暴露最强模型的脆弱**：即使 Seedance 2.0 也大幅 collapse，说明模型更多是编码物理先验而非可泛化的物理理解。
5. 结论落点：**cross-modal physical consistency 与 transition-driven scene dynamics 是 joint AV 生成的核心开放问题**；benchmark/agent 全部开源（data HF + code GitHub）。

---

## 4. 其他 2025–2026 年 AV 生成 benchmark（名称 + 一句话 + URL）

| Benchmark | 一句话 | URL |
|---|---|---|
| **T2AV-Compass**（ICML 2026） | 首个「统一 + 诊断」的 T2AV 评测：taxonomy-driven prompts，结合 signal-level 指标（DOVER++/NISQA 等）与 MLLM judge，做低层质量 + 跨模态对齐的多层评估。 | https://arxiv.org/abs/2512.21094 |
| **PhyAVBench**（2025-12） | 面向「物理 grounded T2AV」的 audio physics-sensitivity benchmark，500 条复杂 prompts，taxonomy-driven pipeline + dual-level（客观信号指标 + 物理敏感性）评测。 | https://arxiv.org/abs/2512.23994 |
| **MTAVG-Bench**（ACL 2026） | 多说话人对话场景 T2AV 的诊断 benchmark（半自动 pipeline），专门暴露 identity drift、不自然轮次切换、音画错位等结构性失败。 | https://aclanthology.org/2026.acl-long.913/ |
| **MTAVG-Bench 2.0**（arXiv 2605.28035） | 把诊断目标上移到「电影级表现力」：多说话人场景的叙事/氛围/角色表演，构建 10,000+ QA 评测实例。 | https://arxiv.org/abs/2605.28035 |
| **ALIVE / Alive-Bench 1.0**（arXiv 2602.08682） | 统一音视频生成模型自带的评测基准：264 条 prompts、6 大类、22 个细粒度指标，并用盲评 side-by-side 人工对比。 | https://arxiv.org/abs/2602.08682 |
| **TAVGBench**（ACM MM 2024，前置基础） | 更早的 Text-to-Audible-Video 大规模 benchmark（170 万+ clips），是后续 T2AV benchmark 的常用参照。 | https://arxiv.org/abs/2404.14381 |

> 说明：以上为搜索/论文 Related Work 中确认存在的条目；无法确认正式 URL 的工作（如 2026 workshop benchmark）不在此表硬凑。

---

## 空白与机会（5 条）

1. **I2AV 与 stereo / spatial audio 评测几乎空白**：三家里只有 VABench 系统覆盖（521 条 I2AV + 116 条 stereo prompts），PRISM 与 AV-Phys 都是纯 T2AV；stereo 也只有 116 prompts、9 个声学指标。新 benchmark 在 I2AV 与 stereo 上做深，竞争最小。
2. **「物理」与「audio type × visibility」标签没有交叉**：AV-Phys 的 physics taxonomy 最细（41 principles、transition 场景），但不区分 Speech/Music/Sound、不区分 on/off-screen；PRISM 有 audio type × visibility 正交轴，但物理只测到 AV Coherence 一层。做 **audio type × physics principle × scene transition** 的交叉诊断是明显空位。
3. **指标层缺「标定 + 不确定性」**：VABench 把不同量纲的 expert 分数与 1–5 MLLM 分拼在一张表；PRISM 的 GT 归一化依赖参考视频本身质量；AV-Phys 的 strict conjunction 丢失严重度（作者在 limitations 中自认）。可复现的 calibration 层（human MOS 锚定、bootstrap CI、severity-aware rubric）是方法论机会。
4. **长视频、多镜头、编辑/控制是空白**：三家都是 ≤8s 单 clip（AV-Phys 8s、PRISM ≤8s、VABench 默认短时长），无 multi-shot narrative、无 instruction-based AV editing 评测。谁先把「长时序一致性 + 编辑指令遵循」做成可复现 benchmark，谁定义下一个赛道。
5. **可复现性与成本**：闭源模型版本漂移（Veo 3.0/3.1、Kling v3 Omni、Seedance 2.0 等 API 随时更新），论文普遍不锁版本、不报成本；PRISM 数据不公开、VABench 虽有 repo 标注但本次未能验证内容。版本锁 + 成本报告 + 分层数据访问政策，是低成本差异化点。

---

## 对 MVP 的 3 条建议（样本量 / 维度取舍 / 协议）

**建议 1：样本量 150–250 条即可，分层比总量重要。**
按「audio type × 场景/物理类型」分层，每格 ≥25 条；先只做 T2AV 一个任务，另加 30–50 条 negative / anti prompts 做压力测试。参照 AV-Phys 的 321 条（268 physics-following + 53 anti）就能产出可解释的 failure profile，不必对标 900 或 1415。

**建议 2：维度砍到 3 个轴、8–10 个指标。**
- 语义 adherence：V-SA / A-SA（各 1 个）；
- 跨模态 grounding & sync：AV coherence、Desync、Lip-Sync（2–3 个）；
- 物理 / 控制：physics commonsense 或 prompt-following（2–3 个）；
- 每轴 1 个 overall 分。客观指标 3–4 个（CLAP / ImageBind / Synchformer / DNSMOS 类）+ 1 个 rubric-based MLLM judge + 人工抽检 10–15%。不要复刻 15 维或 35 criteria——那是「论文完整度」需求，不是 MVP 需求。

**建议 3：协议用「GT 参考锚定 + blind side-by-side + pointwise rubric」。**
不做纯 pairwise 偏好（易受顺序偏置）；judge 固定模型版本、temperature=0、强制输出 evidence trace 便于审计；报告 per-cell 均值 + bootstrap 95% CI（AV-Phys 的 std ≤ 0.03 可作目标）；闭源模型记录版本号与调用日期；公开 prompts + 评分脚本，数据可只放 sample。

---

## 摘要（约 300 字）

本文核实 2026 年三个音视频（AV）生成 benchmark 的关键细节。VABench（CVPR 2026）以 15 维双轨指标（8 个 expert model + 7 个 MLLM）、778 条 T2AV 与 521 条 I2AV 及 116 条 stereo prompts，评 3 个端到端 AV 模型与 6 组解耦 V+A，发现无模型能同时兼顾语义、同步与真实感，端到端联合训练整体优于解耦方案，且 6 人 user study 显示其与人类偏好强相关。PRISM-Bench（ACM MM 2026）用 900 条人工核验样本、audio type × sound-source visibility 两个正交轴、4 维 35 条 criteria，以 GT 锚定的 blind side-by-side MLLM judge 评 8 个系统（5 闭源 + 3 开源），发现 Seedance 2.0 三个子集均第一、闭源远胜开源，on-screen music 与 grounding 仍是短板；数据因授权不公开，仅放 leaderboard 与评测代码。AV-Phys Bench（NeurIPS 2026）用 321 条 prompt（268 physics-following + 53 Anti-Physics）、5 维 strict-conjunction binary rubric，评 3 闭源 + 4 开源，Seedance 2.0 overall PC 0.660 最高，但 transition 场景最多掉 61%、anti-physics 掉 45–69%；人工 3 人投票为 gold standard，Agent 自动评与人类排名接近。三者共同表明：语义对齐已较好，物理与跨模态 grounding 是主要瓶颈，且三家分数口径互不可比。对 MVP 的建议是 150–250 条分层 prompts、8–10 个指标、GT 锚定的 blind judge 协议，并报告置信区间与成本。
