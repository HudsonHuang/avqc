# 音视频同步与空间一致性指标：定义 / 量纲 / 实现核实

> 核实时间：2026-12-04（检索窗口 2026-12）。约束：≤8 次 web_search，只读 abstract/HTML 与源码，不读大 PDF。
> 本文件每条指标都尽量落到「定义来源 + 实现代码 + 量纲/典型值 + 失效模式」四件事上；找不到的显式写「未找到」。

## 一、结论先行

1. **口型同步不等于 AV 同步。** LSE-D/LSE-C 是 SyncNet 嵌入空间里的 L2 距离/谷深，只对"可逐帧检测正脸 + 语音"成立；Wav2Lip 级好模型 LSE-D≈6.4–6.6、LSE-C≈7.5–7.9，差模型 >10 / <3。阈值只在同一实现、同一预处理、同一 checkpoint 下有效，跨论文比绝对值是错的。
2. **事件级同步的事实标准是 DeSync（秒）。** 用 Synchformer 做 21 类偏移分类、取 |offset|；条件化同步好的模型 0.44–0.55 s，未做时间条件化的 ≈1.2 s，> 1 s 基本可判失步。但它的判别力依赖分布：在 JavisDiT 用 4 类增广构造的 3000 对"同步/错位"集上，DeSync AUROC 仅 **0.5742**（Accuracy 0.396，放宽判据 0.780），说明它衡量的是"真实拍摄分布下的时间偏移"，不是万能裁判。
3. **AV-Align（0–1）在生成视频上接近随机。** JavisDiT 的 3000 对验证集上其 AUROC 仅 **0.5296**、Accuracy 0.5254——任务描述里的 "0.5296" 就是指这个 AUROC，**不是** AV-Align 分数。原论文里真实视频 AV-Align 也只有 0.51，天花板本来就低。
4. **JavisScore 是更好的语义同步替代**：2 s 窗口（1.5 s 重叠）+ ImageBind 帧级 cosine + 每窗最低 40% 帧均值，AUROC 0.6533 / Acc 0.7514；但它是"语义对得上"，不是"帧级差多少"。
5. **"空间音频一致性"至少有 4 种互不可比的量纲**：HelixBench 三区域分（分，−100…+100）、AVW-4k ILD Error（dB）、AudioCanvas GCC/CRW MSE（TDOA 分布误差，单位未标明）、VABench 空间题项（题项/主观）。**0.98 vs −5.74 是同一列**（HelixBench Spatial）：0.98 ≈ 无空间感，−5.74 = 声音系统性跑到画面反侧，原生联合生成可达 33–42。
6. **V2A/Foley 已形成四轴组合**：FD/KL/IS（分布与质量）+ CLAP/IB（语义）+ DeSync（时间）+ PQ/MOS（听感），立体声再加 GCC/CRW 或 ILD。单指标论文基本不再出现。
7. **MLLM 当 AV judge：语义可用、帧级同步不可靠。** Omni-Judge 上 A/V 同步与人类 Kendall τ≈0.11，低于 ImageBind 的 0.16；但 audio-text 对齐 τ≈0.29。成对比较比绝对打分稳，目前**没有公认的 AV judge 基准**，只有 Omni-Judge / SynthSync / PRISM-Bench / AVGen-Bench 等雏形。
8. **所有空间指标都不做声源分离**（HelixBench 附录明说在混合音轨上算 pan；AVW-4k/AudioCanvas 同样在整段混合音频上算 ILD/TDOA），多声源/混音场景是共同盲区；且指标可被当 reward 刷（PrismAudio 自述语义与同步"超过 ground truth"），必须 held-out 指标 + 人工复核。
9. **无参考场景的最低要求**：DeSync + IB/JavisScore + （有立体声时）空间指标 + 小样本 MOS；**有参考场景**再加 FD/KL、ILD 或 GCC/CRW、onset ACC/AP。

## 二、指标总表

| 指标 | 测什么 | 需要什么输入 | 开源实现 | 量纲与典型值 | 失效模式 |
|---|---|---|---|---|---|
| **LSE-D** | 口型-语音特征最小距离 | 人脸视频 + 语音 | [syncnet_python](https://github.com/joonson/syncnet_python)、[Wav2Lip eval](https://github.com/Rudrabha/Wav2Lip/tree/master/evaluation/scores_LSE) | SyncNet 嵌入 L2 ↓；好 6.4–6.6，差 >10 | 无人脸/侧脸/小脸即失效；跨实现不可比 |
| **LSE-C** | 最优偏移比其它偏移好多少（同步置信度） | 同上 | 同上 | 距离差 ↑；好 7.5–7.9，差 <3 | 同上；静态/重复运动可能虚高 |
| **AV offset** | 音视频帧偏移 | 同上 | 同上 | 帧；搜索范围 ±15 帧（±0.6 s@25fps） | 仅口型；范围外无解 |
| **AV-Align** | 音频 onset 峰 vs 光流运动峰（±3 帧）的对称命中率 | 视频 + 音频 | [TempoTokens](https://pages.cs.huji.ac.il/adiyoss-lab/TempoTokens)、[V2A-Sonic av_align.py](https://huggingface.co/datasets/kaiw7/V2A-Sonic/blob/main/reward_models/av_align.py) | 0–1 ↑；真实视频 0.51 | 生成视频判别力≈随机（AUROC 0.5296）；光流抓不到细微嘴动 |
| **JavisScore** | ImageBind 帧-段语义同步（最低 40% 帧） | 视频 + 音频 + ImageBind | 无官方 repo（**未找到**，用 ImageBind 可复现） | cosine ↑；生成样本 0.05–0.2；AUROC 0.65 | 不测精确偏移；域偏移 |
| **DeSync** | 预测时间偏移绝对值 | 视频 + 音频 + Synchformer | [av-benchmark](https://github.com/hkchengrex/av-benchmark)、[FastVideo](https://haoailab.com/FastVideo/api/fastvideo/eval/metrics/audio/desync/metric.md)、[Synchformer](https://github.com/v-iashin/Synchformer) | 秒 ↓；好 0.44–0.55，差 >1.0 | 只测偏移不测内容；4.8 s 上下文；多事件被平均；合成错位集上判别力下降（AUROC 0.574） |
| **Onset ACC / AP** | 生成音频 onset 与 GT onset 的对齐 | 视频 + 音频 + GT onset | FoleyCrafter 评测脚本 | 0–1（%）↑；FoleyCrafter 28.5 ACC / 68.1 AP | 必须有 GT onset；只评事件 |
| **IB-score** | 视频-音频语义相似度 | 视频 + 音频 + ImageBind | [ImageBind](https://github.com/facebookresearch/ImageBind) | 0–1 ↑（或 ×100）；0.22–0.38 / 29–33 | 全局语义，不测时间；两种尺度易混 |
| **CLAP** | 音频-文本语义 | 音频 + 文本 | [LAION-CLAP](https://github.com/LAION-AI/CLAP) | 0–1 ↑；0.1–0.5 | 非语音/音乐类 foley 偏弱 |
| **FD / KL / IS / FAD** | 分布匹配 / 音频质量 | 生成音频 + GT 音频 | stable-audio-tools 等 | FD/KL ↓、IS ↑；FD_PANNs 6–33、FD_PaSST 67–475 | embedding 绑定，跨论文不可比 |
| **PQ / PC / CE / CU** | 无参考感知质量四轴 | 音频 | [Audiobox-Aesthetics](https://arxiv.org/abs/2502.05139) | 相对分；PQ 5.7–6.4 | 预测 MOS，非绝对人评 |
| **HelixBench Spatial** | 画面左右 vs 立体声声像左右的三区域一致率 | 视频 + 立体声 + caption | [HelixBench](https://huggingface.co/datasets/NoizAI/Helixbench)、[HelixWorld](https://github.com/NoizAI/HelixWorld) | 分，−100…+100；0≈随机，41.8 好，<0 反侧 | 检测失败、多声源混音、τ 敏感 |
| **ILD Error** | 双耳左右电平差误差 | 生成 + GT 双耳音频 | AVW-4k 论文（**未找到**开源代码） | dB ↓；2.47 好，22.89 差 | 只看电平差，忽略 ITD/前后；响度校准敏感 |
| **GCC / CRW MSE** | 左右声道 TDOA 分布误差 | 生成 + GT 立体声 | AudioCanvas（**未找到**独立代码） | MSE（论文未标单位）；7.7–22.8 | 混合声源无唯一解；跨论文不可比 |
| **Sync-C / Sync-D** | SyncNet confidence / distance 的别名 | 同 LSE | 同 LSE | 同 LSE-C / LSE-D | 同 LSE |
| **MLLM judge** | 语义/成对偏好判断 | 视频 + 音频 + 文本 + omni-LLM | Qwen3-Omni 等 | 与人类相关 τ/ρ≈0.1–0.35 | 帧级同步不可靠（低帧率限制） |

## 三、分类详解（口型 / 事件级 / 语义 / 空间）

### 三.1 口型级（lip-level）
- **代表指标**：LSE-D、LSE-C、AV offset（帧）、Sync-C/Sync-D（同一 SyncNet 指标的别名，JAVG 论文常用）、LMD（口型关键点距离，视觉-视觉）。
- **测什么**：嘴部运动与语音音素在 20–200 ms 尺度上的对应；本质是"嵌入空间最近邻偏移搜索"。
- **边界**：必须有人脸检测 + 正脸/半正脸 + 固定帧率；非人脸视频无定义。它能告诉你"口型对没对上"，不能告诉你"脚步声与画面撞击是否同步"。
- **详见 §A1。**

### 三.2 事件级（event-level）
- **代表指标**：DeSync（秒，Synchformer）、Onset ACC/AP（需 GT onset）、AV-Align（峰匹配，0–1）、AVW-4k 的 AV-Lag / AV-Corr Error。
- **测什么**：声音事件起始/运动能量峰与画面动作在 0.2–1 s 尺度上的时间对齐；输出可换算成"秒"，最接近人感知。
- **边界**：不需要人脸，但需要"有能量峰"的事件；对持续声/环境声/多事件场景不敏感；DeSync 只测偏移，结构性错误（画面没有声源）测不出。
- **详见 §A2（AV-Align）、§A3（DeSync）、§A5（onset）、§A4.2（AV-Lag）。**

### 三.3 语义级（semantic-level）
- **代表指标**：IB-score（视频-音频）、CLAP（音频-文本）、JavisScore（ImageBind 帧-段）。
- **测什么**："声音内容是否属于这个画面/这段文本"，约 2 s 窗口或全局；通常可用作**无参考**指标（不需要 GT 音频）。
- **边界**：不测精确时间偏移；对"音色/材质/远近"不敏感；ImageBind/CLAP 有训练分布偏置。
- **详见 §A2.2、§A5。**

### 三.4 空间级（spatial-level）
- **代表指标**：HelixBench Spatial three-region score（无参考，分）、AVW-4k ILD Error（有参考，dB）、AudioCanvas GCC/CRW MSE（有参考，TDOA 分布 MSE）。
- **测什么**：声音的左右方向（以及电平/时差）是否与画面中声源位置/相机运动一致；需要立体声/双耳输出。
- **边界**：三种量纲不可互换；都不做声源分离；HelixBench 还依赖 Grounding DINO 与 caption 质量；ILD 忽略前后与 ITD。
- **详见 §A4。**

## 四、实际用法与阈值

### 四.1 阈值速查（同实现、同预处理前提下）
| 指标 | 良好 | 中等 | 差/不可用 | 备注 |
|---|---|---|---|---|
| LSE-D ↓ | < 7 | 7–10 | > 10 | 仅口型；同 checkpoint |
| LSE-C ↑ | > 7 | 3–7 | < 3 | 仅口型 |
| DeSync ↓ | < 0.55 s | 0.55–1.0 s | > 1.0 s | 事件级通用 |
| AV-Align ↑ | > 0.5（真实视频参考） | 0.3–0.5 | 生成视频上 ≈ 随机 | 只做 sanity check |
| JavisScore ↑ | 同 benchmark 内相对比较 | — | — | 0.1 左右属正常生成水平 |
| IB-score ↑ | > 0.3（0–1 尺度） | 0.2–0.3 | < 0.2 | 注意 ×100 报告 |
| HelixBench Spatial ↑ | > 20 | 0–20 | < 0（声音反侧） | 0 ≈ 随机 |
| ILD Error ↓ | < 3 dB | 3–10 dB | > 10 dB | 双耳有参考 |
| CRW / GCC ↓ | 相对比较（< 10 量级较好） | — | — | 单位未标明，勿跨论文 |
| PQ ↑ | > 6 | 5.5–6 | < 5.5 | 无参考预测分 |

### 四.2 报告规范（避免"数字好看但不可信"）
1. 固定并写明：模型/checkpoint 版本、face detector、vshift、采样帧率、音频采样率与响度归一化、face crop 策略。
2. 同一张表里**只放同一 benchmark、同一实现**的数字；跨论文的绝对值（尤其 LSE、FD、CRW、IB）不要直接比。
3. 报**均值 ± 方差**、样本数（≥100 clip；LSE 类建议只统计可检测到人脸的片段并报告人脸帧占比）。
4. 生成视频要注明域偏移：LSE-D/C 在合成人脸上整体偏移、DeSync 在风格化视频上可能漂移。
5. 至少做一次小样本人工校准（20–30 人 × 30 clip，MOS 或成对偏好），尤其当用指标做训练奖励时。

## 五、推荐最小指标集（无参考 vs 有参考）

### 五.1 无参考（没有 GT 音频，评生成结果）
| 维度 | 指标 | 输入 | 成本 | 说明 |
|---|---|---|---|---|
| 时间 | **DeSync**（秒） | 视频+音频+Synchformer | 低 | 必备；报告均值+方差 |
| 语义 | **IB-score** + **JavisScore** | 视频+音频+ImageBind | 低 | 两者互补：全局语义 vs 最差帧敏感 |
| 空间 | **HelixBench-style 三区域分** | 视频+立体声+caption | 中 | 有相机运动/双耳时必备；自己实现需 Grounding DINO |
| 质量 | **PQ**（Audiobox-Aesthetics）或小样本 MOS | 音频 | 低/中 | 无参考听感 |
| 口型 | **LSE-D / LSE-C** | 人脸视频+语音 | 低 | 仅当有人物说话；否则跳过 |
| 文本 | **CLAP** | 音频+文本 | 低 | T2AV/T2A 场景 |

### 五.2 有参考（有 GT 音视频）
| 维度 | 指标 | 输入 | 说明 |
|---|---|---|---|
| 时间 | DeSync + **Onset ACC/AP** | 视频+音频+GT onset | onset 指标需标注；事件级更准 |
| 分布/质量 | **FD_PANNs + KL_PaSST**（+IS/FAD） | 生成+GT 音频 | 固定 embedding |
| 语义 | CLAP（文本）+ IB（视频） | 视频+音频+文本 | — |
| 空间 | **ILD Error**（双耳）或 **GCC/CRW MSE**（立体声） | 生成+GT 立体声 | 二选一，不要混用 |
| 口型 | LSE-D/C | 人脸视频+GT 语音 | — |
| 主观 | MOS-Q / MOS-C（20–30 人） | 人工 | 校准自动指标 |

**一句话**：无参考看 DeSync + 语义 + 空间 + 质量；有参考再加分布与 onset/ILD，并永远配一次人工校准。

## 六、空白与机会

1. **空间同步没有统一定义/实现**：HelixBench 三区域分、AVW-4k ILD、AudioCanvas GCC/CRW 的参考系、单位、阈值完全不同，且 HelixBench 依赖 Grounding DINO + caption、AudioCanvas 依赖 StereoCRW。**机会**：定义一个开源、与相机位姿解耦、带声源分离的 spatial consistency 指标，并给出跨数据集校准。
2. **无参考的"内容级同步"刚起步**：DeSync 只测偏移、IB 只测全局语义；Beyond Time Shifts / SynthSync 提出无参考因果-语义 judge，但数据集仅约 1.8k 对、无第三方复现。**机会**：独立复现 + 扩大成 meta-evaluation 基准。
3. **LSE 系列缺现代校准**：SyncNet 训练于真实人脸视频，生成视频域偏移、阈值（7/7）来自 2020 年 LRS 数据，缺少"生成视频专用"的重新标定与置信区间。**机会**：发布生成视频版 LSE 校准集与阈值表。
4. **非人脸视频没有任何"口型级"替代**：物体交互、动物、多人场景的口型/事件同步只能靠 DeSync/onset；**机会**：object-aware event sync（检测发声物体 + 事件对齐）。
5. **MLLM judge 的元评估缺失**：Omni-Judge 只是一篇 study、AVGen-Bench/PRISM-Bench 样本 85–900 题、任务偏 T2AV；没有公开的 judge leaderboard 与 judge 鲁棒性测试（帧率、时长、音质扰动）。**机会**：做 AV judge 的 meta-benchmark。
6. **指标 Goodhart 化**：PrismAudio 用 CLAP/DeSync/PQ/CRW 作 RL 奖励并在语义/同步上超过 GT，说明这些指标可被优化。**机会**：held-out 指标、对抗样本、以及"指标不可全信"的报告规范。

---

# 附录：逐节核实（原始出处、代码行号、检索记录）

> 检索约束：8 次 web_search（全部用在 SyncNet / AV-Align+JavisScore / DeSync / HelixBench+AVW-4k / AudioCanvas+空间 / V2A 组合 / MLLM judge / Beyond Time Shifts），其余靠 arXiv HTML/ar5iv HTML 与 GitHub raw 源码核对；未读大 PDF。下文 URL 均为实际访问来源。


## A1. SyncNet 的 LSE-D / LSE-C

### A1.1 出处与开源实现
- 网络：SyncNet，Chung & Zisserman, *Out of Time: Automated Lip Sync in the Wild*（ACCV 2016 workshop）。原始代码 [joonson/syncnet_python](https://github.com/joonson/syncnet_python)（含 `download_model.sh`、S3FD 人脸检测器、`run_pipeline.py` / `run_syncnet.py`）。
- 指标命名与大规模使用：Wav2Lip，Prajwal et al., *A Lip Sync Expert Is All You Need for Speech to Lip Generation In the Wild*（ACM MM 2020），[arXiv:2008.10010](https://arxiv.org/abs/2008.10010)。LSE-D/LSE-C 的评测脚本在 [Rudrabha/Wav2Lip/evaluation/scores_LSE](https://github.com/Rudrabha/Wav2Lip/tree/master/evaluation/scores_LSE)，核心是 [`SyncNetInstance_calc_scores.py`](https://github.com/Rudrabha/Wav2Lip/blob/master/evaluation/scores_LSE/SyncNetInstance_calc_scores.py)。

### A1.2 定义（按实现代码逐行核）
设视频以 25fps 采样，第 t 个视频位置取 5 帧嘴部区域（224×224）→ 视觉分支得 `im_feat[t]`（1024 维）；同一位置取 20 帧 13 维 MFCC（200ms，对应 1 个视频帧）→ 音频分支得 `cc_feat[t]`（1024 维）。

对偏移量 δ ∈ [−15, +15] 帧（`--vshift` 默认 15，即 ±0.6 s @25fps）：

1. 每个时间点 t、每个偏移 δ，算视觉特征与平移后音频特征的 L2 距离 `d(t,δ)`；
2. 对时间取均值得 `mdist(δ) = mean_t d(t,δ)`（共 31 个值）；
3. **LSE-D = min_δ mdist(δ)**（也就是最优偏移下的平均特征距离，越小越同步）；
4. **LSE-C = median_δ mdist(δ) − min_δ mdist(δ)**（"谷深"：最优偏移比其余偏移好多少，越大越自信）；
5. 附带输出 **AV offset = 15 − argmin_δ mdist(δ)**（帧；正负号约定以代码/评测脚本为准，用前需用已知偏移样本自检）。

关键实现事实（`SyncNetInstance_calc_scores.py` 第 131–150 行）：
```python
dists = calc_pdist(im_feat, cc_feat, vshift=opt.vshift)
mdist = torch.mean(torch.stack(dists, 1), 1)
minval, minidx = torch.min(mdist, 0)
offset = opt.vshift - minidx
conf   = torch.median(mdist) - minval    # LSE-C
return offset, conf, minval              # minval 即 LSE-D
```
- **量纲**：两者都是 SyncNet 嵌入空间里的 **L2 距离**（无归一化、无物理单位）。LSE-D 与特征尺度绑定；LSE-C 是"距离差"，与 LSE-D 同量纲。距离开方后大致在 0–15 区间，因此数值只可在**同一 checkpoint + 同一预处理**下横向比较，跨实现（如换了 syncnet-python 新版/不同 face crop）不可比。
- 注意：Wav2Lip 论文只把 LSE-D 当作"同步误差"，LSE-C 当作"置信度"；两者都不是秒，也不是概率。想拿"秒"要用 AV offset（帧/25）或 DeSync（见 §A3）。

### A1.3 典型阈值与数值（Wav2Lip 论文 Table 2，LRS2/LRS3/LRW）
| 方法 | LSE-D ↓ | LSE-C ↑ |
|---|---|---|
| Speech2Vid（差） | 13.1–14.2 | 1.6–1.8 |
| LipGAN（中） | 10.0–10.7 | 2.9–3.4 |
| Wav2Lip（好） | **6.39–6.65** | **7.49–7.89** |
| 人工错位/配音原视频 | 12.63 | 0.896 |

经验阈值（社区通用、非论文硬性规定）：**LSE-D < 7 且 LSE-C > 7 可视为口型同步良好；LSE-D > 10 或 LSE-C < 3 基本可判定失步**。生成视频（非真实人脸统计）常见 LSE-D 7–9、LSE-C 5–7，域偏移会让绝对值整体偏移，因此**只适合同 benchmark 内比排名，不适合跨论文比绝对值**。

### A1.4 对生成视频的适用条件（重要）
SyncNet 度量的是**嘴部动作与语音音素的对应**，能用/不能用的边界很硬：
- ✅ 需要：**逐帧可检出人脸**（S3FD，`conf_th=0.9`、多尺度）、近似**正脸/半正脸**、嘴部区域占足够像素、近似固定帧率（代码按 25fps 硬编码 5 帧/20 MFCC 帧的对齐）、语音/唱歌类内容。
- ❌ 失效：侧脸/背影/遮挡/小脸、多说话人、镜头切变或大运动、非人脸视频（风景、物体交互、动物）、无人声只有环境音/音乐、以及"画面里没有发声源但音频有声音"的场景——此时 LSE-D/C 与"同步"无关，甚至无定义。
- ⚠️ 生成视频特有：合成纹理/身份变化可能让 SyncNet 特征分布漂移；常用做法是**先做人脸检测+对齐裁剪再评**，并同时报告身份保持（CSIM）与口型关键点距离（LMD），避免只靠 LSE 掩盖画质崩坏。
- 结论：LSE-D/C 是"口型级/人脸受限"指标，**不能**替代事件级（脚步、撞击）与语义级（声画内容是否匹配）指标。

### A1.5 复现要点
`syncnet_python` 需要 Python2 时代依赖（旧版）；现代替代：[`syncnet-python` PyPI 包](https://pypi.org/project/syncnet-python/)（封装了原模型+S3FD，输出 offset/confidence/min distance，对应 LSE-C/LSE-D）。复现时务必记录：checkpoint（`data/syncnet_v2.model`）、vshift、帧率、face detector 版本、是否只评人脸段。

## A2. AV-Align（TempoTokens）与 JavisScore（JavisDiT）

### A2.1 AV-Align：定义与量纲
- 出处：Yariv et al., *Diverse and Aligned Audio-to-Video Generation via Text-to-Video Model Adaptation*, AAAI 2024，[arXiv:2309.16429](https://arxiv.org/abs/2309.16429)；项目页 `pages.cs.huji.ac.il/adiyoss-lab/TempoTokens`。被 JavisDiT 等大量 JAVG 工作当基线指标。
- 定义（论文 Eq.9）：对音频做 onset detection 得到峰值集合 𝒜（Böck & Widmer 2013），对视频用光流能量得到运动峰值集合 𝒱；若某峰在另一模态 **±3 帧窗口**内有峰即算命中。则
  `AV-Align = (1 / (2|𝒜∪𝒱|)) · ( Σ_{a∈𝒜} 1[a∈𝒱] + Σ_{v∈𝒱} 1[v∈𝒜] )`，
  本质是"带 3 帧容差的对称 IoU/命中率"。
- **量纲**：无量纲，**0–1 越大越好**；等价于"峰级精确率/召回率的对称平均"。
- 典型值（原论文 Table 1/2）：VGGSound 原始真实视频仅 **0.51**；TempoTokens 在 VGGSound 0.35、AudioSet-Drums 0.61、Landscape 0.54；baseline 0.26–0.41。也就是说该指标**天花板本来就不高**。
- 已知问题（JavisDiT §D.4 明确指出）：光流难以捕捉细微嘴部动作；onset 检测对多事件/复杂声景不可靠；全局统计对局部错位不敏感；非发声的运动（镜头推拉、物体移动）会产生假峰。在 JavisDiT 自建的 3000 对"同步/错位"验证集上，**AV-Align 的 AUROC 仅 0.5296、Accuracy 0.5254，接近随机猜**——这正是任务描述里 "0.5296 这类数" 的真实含义：它不是某个模型的 AV-Align 分数，而是**AV-Align 作为二分类判别器的 AUROC**（判"这对音视频是否同步"的能力）。

### A2.2 JavisScore：JavisDiT 提出的替代指标
- 出处：JavisDiT，Liu et al.，[arXiv:2503.23377](https://arxiv.org/abs/2503.23377)（v2, 2026-02），§4.2 + §D.4.1。
- 算法（可完全复现，不需要训练）：
  1. 把 (V,A) 按 **2 s 窗口、1.5 s 重叠**切段（2 s 是为了满足 ImageBind 音频编码器的最短输入）；
  2. 用 **ImageBind** 的视觉/音频编码器，算窗口内**每一帧视觉特征与整段音频特征的 cosine similarity**；
  3. 每窗口取**相似度最低的 40% 帧**求均值（"最不协调帧"更能暴露局部失步，避免 70% 同步帧把均值拉高）；
  4. 对所有窗口取平均 = JavisScore。
  `S_Javis = (1/W) Σ_i (1/k) Σ_{j=1..k} min-top-k { cos(E_v(V_ij), E_a(A_i)) }`
- **量纲**：ImageBind 跨模态 cosine 相似度，无量纲；JavisDiT 报告生成样本约 **0.05–0.2**（Table 1 中 AV-Synchrony 列的 JavisScore 多为 0.08–0.16，JavisDiT 自己 0.154），越高越好。与人眼判断的一致性验证（3000 对，含 1000 正例 + 2000 负例）：Random-Guess 0.5000/0.5000，**AV-Align 0.5296/0.5254**，**DeSync 0.5742/0.3961**，DeSync（放宽判据）0.5742/0.7797，**JavisScore 0.6533/0.7514**（AUROC/Accuracy）。即在这个合成错位集上，JavisScore > DeSync > AV-Align ≈ 随机；但也要注意该验证集由空间/时间增广与"文生音频错配"构造，偏向语义一致性，真实视频 benchmark 上 DeSync 仍是主流。
- **开源实现**：JavisDiT 官方代码/权重——**未找到**公开 repo（论文 HTML 无 GitHub 链接，项目页未核实到）；但 JavisScore 只依赖公开的 [ImageBind](https://github.com/facebookresearch/ImageBind)，约 40 行代码即可复现（2 s/1.5 s 滑窗 + 帧级 cosine + 最低 40% 均值）。**引用时必须说明这是 JavisDiT 自定义指标、非标准 benchmark**。

### A2.3 两者关系与选用建议
- AV-Align 便宜、无需模型、0–1 直观，但对生成视频（尤其非人脸/复杂场景）判别力接近随机；**只适合当辅助/消融参考，不适合当主指标**。
- JavisScore 本质是"ImageBind 域内的帧-段语义同步"，对"声画语义是否对得上"敏感，但对"精确到帧的时间偏移"不敏感（cosine 相似度在整个 2 s 窗口内都偏高）；因此它测的是**语义级同步**，不是秒级对齐。与 DeSync/LSE 互补。

## A3. DeSync（秒）

### A3.1 定义与出处
- 出处：Synchformer（Iashin et al., *Synchformer: Efficient Synchronization from Sparse Cues*, 2024，[arXiv:2401.16423](https://arxiv.org/abs/2401.16423)）作为**预测器**；作为指标被 MMAudio（[arXiv:2412.15322](https://arxiv.org/abs/2412.15322)）等 V2A/JAVG 工作推广。
- 定义：用预训练 Synchformer 对音视频对做 **21 类时间偏移分类**（网格 [−2 s, +2 s]，步长 0.2 s），取 argmax 得预测偏移；**DeSync = 预测偏移的绝对值（秒），越低越好**。由于 Synchformer 的有效上下文只有 4.8 s，官方协议对每个音视频对**分别取前 4.8 s 与后 4.8 s 预测、再平均**（[hkchengrex/av-benchmark README](https://github.com/hkchengrex/av-benchmark) 原文："average the results from the first 4.8 seconds and last 4.8 seconds"；checkpoint 为 AudioSet 训练的 `24-01-04T16-39-21`，MMAudio 沿用）。FastVideo 的移植版（[文档](https://haoailab.com/FastVideo/api/fastvideo/eval/metrics/audio/desync/metric.md)）写成"前 14 段 + 后 14 段"，是其实现细节，数值口径与原版一致（秒、越低越好）。
- **量纲**：秒（|offset|），理论范围 0–2 s，0 = 完美对齐。典型值：条件化好的 V2A 模型 **0.44–0.55 s**（MMAudio 0.44），未做时间条件化的 **1.2 s 左右**（FoleyCrafter 1.22）；HelixWorld 的 HelixBench 上 LTX-2.3 0.4042、EchoWM 0.6745、HelixWorld+ThinkSound 0.4236（见 §A4.1 表）。PrismAudio 报 0.35–0.43，ThinkSound 在复杂集上退化到 0.80。
- 开源实现路径（择一）：
  - [hkchengrex/av-benchmark](https://github.com/hkchengrex/av-benchmark)（原版评测协议，含 DeSync）；
  - [FastVideo](https://haoailab.com/FastVideo/api/fastvideo/eval/metrics/audio/desync/metric.md) 已将其移植为 `fastvideo.eval.metrics.audio.desync`（文档：argmax over 21-class grid in [−2,+2] s，lower better）；
  - [v-iashin/Synchformer](https://github.com/v-iashin/Synchformer) 官方权重与推理代码。

### A3.2 适用条件与失效模式
- ✅ 适合：**事件级/片段级**同步（脚步、敲击、说话、音乐节拍），跨场景类型通用，输出单位是秒，最接近人感知的"差多少"。
- ❌ 失效/注意：
  1. 只给**全局单偏移**，多声源/多事件不同步时会被平均掉；
  2. 依赖 Synchformer 训练分布（YouTube 类真实视频），合成/风格化视频可能域偏移；
  3. 4.8 s 上下文 → 长视频必须分段，段边界附近不可靠；
  4. **0 偏移 ≠ 内容对**：静音/恒定噪声也可能被判 0 偏移（对齐"无信息"）；
  5. 与 LSE-D 不可换算：一个是 Synchformer 分类网格，一个是 SyncNet 嵌入距离。

## A4. 空间音频一致性：HelixBench / HelixWorld / AVW-4k / AudioCanvas

这一节是任务里最容易被"一个数字"误导的地方。四个工作里的"空间一致性"是**四种完全不同的度量**，量纲、参考系、数值范围都不同，只有名字像。

### A4.1 HelixBench 的 Spatial three-region score（**0.98 vs −5.74 就是它**）
- 出处：HelixWorld: A Real-time Interactive Audio-Visual World Model，[arXiv:2609.38123](https://arxiv.org/abs/2609.38123)（2026-09），项目页 helixworld.org，代码 [NoizAI/HelixWorld](https://github.com/NoizAI/HelixWorld)，HelixBench 数据集 [NoizAI/Helixbench](https://huggingface.co/datasets/NoizAI/Helixbench)。HelixBench 评 5 个维度：temporal synchronization / audio-visual semantics / text-audio alignment / acoustic dynamics / **spatial-acoustic consistency**，对应指标 DeSync(s)、ImageBind (IB)、CLAP、KL+FAD、**本 spatial score**。
- 定义（论文附录 D.4，逐句核过）：
  - **视觉侧定位**：按 10 Hz 采样生成视频，用 Grounding DINO 以"caption 里的物体类别"为 query 检测；候选框跨帧关联成 track，按检测置信度/时间覆盖/运动幅度选目标；track 失败时回退到"每帧与 caption 匹配的主检测"。目标框水平中心归一化 `d_t = 2x_t/W − 1`（W 为帧宽），d_t ∈ [−1,1]。
  - **音频侧方向**：左右声道能量按 **100 ms 窗、50 ms hop** 计算，得到声像 `p_t = (E_R,t − E_L,t)/(E_R,t + E_L,t)`，再插值到视觉采样时间戳；能量取自**混合音轨，不做声源分离**（对 V2A 基线就是替换音轨，视觉检测保持不变）。
  - **三区域规则**：视觉方向 `d_t < −0.2` 为左、`> 0.2` 为右，否则中（τ_v=0.2，即画面中间 40–60% 宽度算"中"）；音频方向同规则但 **τ_a=0.1**（对应左右能量比 (1+τ_a)/(1−τ_a)≈1.222，约 **0.87 dB**）。
  - **计分**：只统计"视觉上明确偏侧"的样本（视觉居中的样本被剔除）。视觉左/右时：音频同侧 **+1**、音频居中 **0**、音频反侧 **−1**。 clip 内对合法样本取均值 ×100，再在所有 clip 间等权平均。
  - **量纲**：**−100 到 +100 的分数**（等价于"同侧率 − 反侧率"×100 的百分点差），无物理单位；**0 ≈ 随机/无空间感**，正数同侧，负数表示声音系统性跑到画面反侧。
- **典型值（论文 Table 4，Spatial ↑ 列）**：LTX-2.3（base）**0.9826**；EchoWM 12.6476；HelixWorld+AudioX **−5.7392**；HelixWorld+ThinkSound 14.8467；HelixWorld+PrismAudio −9.5072；HelixWorld 双向 teacher 33.2428；causal student **41.7583**。
  → 任务里的 "0.98 vs −5.74" 就是**同一列**上的两个模型：base 视频模型接近 0（几乎无空间一致性），外挂 V2A（AudioX）甚至是负分（声音与画面反侧），而 HelixWorld 原生联合生成能到 33–42。**这不是 0–1 的相关系数**，不要按 "0.98=98% 准确" 解读。
- 失效模式：Grounding DINO 检测不到/选错目标时分数不可信；不做声源分离，多声源混合时 pan 是混合结果；τ 敏感（附录 D.6 专门做阈值敏感性）；只在"声音源可视觉定位"的样本上有效；分数对少量样本抖动大（0.98 这种接近零分可能只来自极少数 eligible 样本）。

### A4.2 AVW-4k / AV-CDiT 的 ILD Error（**dB，双耳电平差误差**）
- 出处：Audio-Visual World Models: Learning Physically Grounded Multisensory Dynamics（v1 题名 …Towards Multisensory Imagination in Sight and Sound），[arXiv:2512.00883](https://arxiv.org/abs/2512.00883)（2026-08 v4）；AVW-4k = 76 个室内环境、30 小时带动作标注与奖励的双耳音视频轨迹。模型 AV-CDiT。
- 空间指标：**Interaural Spatial Consistency = ILD Error**
  `ILD(x_L,x_R) = 20log10(RMS(x_L)) − 20log10(RMS(x_R))`（dB）
  `ILD Error = |ILD_pred − ILD_gt|`（dB，逐段计算）。
- **量纲**：**dB**，越低越好；典型值 AV-CDiT **2.471 dB**，DIAMOND+AudioLDM **22.894 dB**，AVDiT+action 3.003 dB。0 表示左右能量比完全正确。
- 同文还有两条"跨模态时间一致性"：**AV-Lag Error**（视觉运动能量序列 `v_t = mean(|I_t − I_{t−1}|)` 与音频包络序列做互相关，取峰 lag 的误差）与 **AV-Corr Error**（峰相关性的误差）；正文未给单位（完整公式在补充材料），Table 2 数值 1.2–1.7 与 0.19–0.29。报告的坑：用同一 GT 视觉参考来算生成音频与 GT 音频，避免"生成视频+生成音频一起偏"的退化一致。
- 注意：这是**有参考（有 GT 双耳音频）**的指标，与 HelixBench 的**无参考三区域分数**不可比。

### A4.3 AudioCanvas 的 GCC MSE / CRW MSE（**TDOA 分布误差**）与感知分
- 出处：PrismAudio，[arXiv:2511.18833](https://arxiv.org/abs/2511.18833)（v4）；AudioCanvas 由该文提出（300 个单事件类 + 501 个多事件样本，项目页 PrismAudio-Project.github.io）。MosaicAudio（EMNLP 2026，[aclanthology 2026.emnlp-main.1013](https://aclanthology.org/2026.emnlp-main.1013.pdf)）等 V2A 工作沿用其指标组。
- 空间指标定义（附录 F）：
  - 只取**非静音段**（阈值 **−16 dBFS**），按 **0.1 s** 间隔估计左右声道 TDOA 分布；
  - **GCC MSE**：用传统 GCC-PHAT 估计 TDOA，算生成音频与参考音频 TDOA 分布的 MSE；
  - **CRW MSE**：用深度网络 **StereoCRW**（Chen et al. 2022）估计 TDOA，同样算分布 MSE（即立体声空间定位误差）。
- **量纲**：MSE 形式的"TDOA 分布误差"，**论文未标明物理单位**（不是秒、不是度）；报告数值 CRW 约 **7.7–22.8**、GCC 约 3.7–4.2，**只能在同一评测脚本内比相对大小**。MosaicAudio 表格直接用 `CRW↓`（11.88 之类），并说它测 "stereo localization error"。
- AudioCanvas 的完整指标组合（V2A 通用五件套）：**CLAP**（语义）、**DeSync**（时间，秒）、**PQ/PC/CE/CU**（Audiobox-Aesthetics 四项感知分，PQ≈6.2–6.7 的相对刻度）、**CRW/GCC**（空间）、**FD**（VGGish 特征的 Fréchet 距离，≈1.0–1.8）±KL（PaSST）。有参考（与 GT 音频比）为主。

### A4.4 横向对比：四种"空间一致性"不是一回事
| 工作 | 指标 | 输入要求 | 参考 | 量纲 / 范围 | 典型值 | 主要失效模式 |
|---|---|---|---|---|---|---|
| HelixBench（HelixWorld） | Spatial three-region score | 生成视频 + **立体声**音频；caption 提供物体类别 | **无参考** | 分，−100…+100 | 0.98（base）/ −5.74（V2A 外挂）/ 41.76（原生） | 检测失败、混音多声源、τ 敏感、近零分不稳定 |
| AVW-4k（AV-CDiT） | ILD Error | 生成 + **GT 双耳**音频 | 有参考 | dB | 2.47 vs 22.89 | 只看左右电平差，忽略 ITD/前后；对整体响度校准敏感 |
| AudioCanvas（PrismAudio） | CRW MSE / GCC MSE | 生成 + **GT 立体声**音频 | 有参考 | TDOA 分布 MSE，单位未标明（7–23 报告尺度） | 7.72–22.82 | 只取非静音段；混合声源 TDOA 无唯一解；StereoCRW 域偏移 |
| VABench（CVPR 2026） | 空间声学测试用例（MLLM/主观评判） | 生成视频+音频 | 多为无参考 | 题项/主观分 | — | 题项设计主导结论，参见 §A6 |

**一句话**：HelixBench 量的是"声音在画面里那一侧吗"（无参考分类一致性，−100…100）；AVW-4k 量的是"左右耳电平差对不对"（有参考 dB 误差）；AudioCanvas 量的是"左右声道时差分布像不像 GT"（有参考 MSE）。三者数值互不可比，也不能互相换算。

## A5. V2A / Foley 评测：同步与质量指标怎么组合

2025–2026 的 V2A（video-to-audio / foley）论文已经形成一个**事实标准组合**，很少只用单一同步指标。下面按论文逐一核实（HTML 原文，非 PDF）。

### A5.1 四篇代表工作的实际指标
| 工作 | 分布/质量 | 语义 | 时间同步 | 感知/主观 | 备注 |
|---|---|---|---|---|---|
| **MMAudio**（[arXiv:2412.15322](https://arxiv.org/abs/2412.15322)） | FD_PaSST / FD_PANNs / FD_VGG、KL_PANNs / KL_PaSST、IS | IB-score、CLAP | **DeSync** | 人评 MOS | VGGSound 上 DeSync **0.442–0.483**（L/M/S 变体），IB 报 **29–33**（×100 尺度） |
| **FoleyCrafter**（[arXiv:2407.01494](https://arxiv.org/abs/2407.01494)） | MKL（mean KL）、FID | CLIP（Wav2CLIP） | **Onset ACC / Onset AP**（在 AVSync15 上对 GT onset 时间戳） | 用户研究 | 不用 DeSync；靠"生成音频的 onset 是否落在 GT onset 附近"评事件级同步 |
| **ThinkSound**（[arXiv:2506.21448](https://arxiv.org/abs/2506.21448)） | FD（OpenL3，扩展为立体声）、KL_PaSST / KL_PaNNs | CLAP | **DeSync** | 主观 MOS | 音频-文本对齐为主；DeSync 0.57–0.67 |
| **HunyuanVideo-Foley**（[arXiv:2508.16930](https://arxiv.org/abs/2508.16930)） | FD_PANNs / FD_PaSST、KL、IS | IB、CLAP | **DeSync** | **PQ/PC/CE/CU**（Audiobox-Aesthetics，无参考）+ MOS-Q / MOS-S / MOS-T | Kling-Audio-Eval：DeSync 0.54、IB 0.38、PQ 6.12；VGGSound-Test：DeSync 0.53 |
| **PrismAudio / AudioCanvas**（[arXiv:2511.18833](https://arxiv.org/abs/2511.18833)） | FD（VGGish）、KL（PaSST） | CLAP | **DeSync** | PQ/PC/CE/CU + MOS-Q/MOS-C | 额外 **空间** GCC MSE / CRW MSE（见 §A4.3） |

补充数据点（同一 Kling-Audio-Eval 表格，HunyuanVideo-Foley 论文 Table 1）：FoleyCrafter DeSync **1.23**、V-AURA 0.86、MMAudio 0.56、ThinkSound 0.67、HunyuanVideo-Foley **0.54**。这组数字是目前**最实用的 DeSync 参照区间**：条件化同步做得好的模型 ≈0.45–0.55 s，未做时间条件化的 ≈1.2 s。

### A5.2 指标组合的"四轴"惯例
- **分布匹配**（参考）：FD（PaSST/PANNs/VGGish/OpenL3）、KL（PaSST/PANNs）、FAD（VGGish）、IS。
- **语义对齐**：CLAP（音频-文本）、IB-score（视频-音频，ImageBind）。
- **时间同步**：DeSync（Synchformer，秒）是事实标准；需要 GT onset 时用 Onset ACC/AP；数据筛选阶段常用 AV-Align（HunyuanVideo-Foley 明确用 ImageBind 做语义、AV-Align 做时间过滤）。
- **感知质量**：Audiobox-Aesthetics 的 PQ/PC/CE/CU（无参考、预测 MOS，PQ 典型 5.7–6.4），加 20–30 人 MOS。
- **空间**（仅立体声/双耳）：GCC MSE、CRW MSE（AudioCanvas 系）或 ILD Error（AVW-4k 系）。

### A5.3 量纲陷阱（复现时最容易踩的坑）
1. **IB-score 两种尺度**：MMAudio 报 **29–33**（×100），HunyuanVideo-Foley/ThinkSound 报 **0.22–0.38**（0–1）。差 100 倍，跨论文直接比会错得离谱。
2. **FD 的 embedding 决定一切**：FD_PANNs（6–33）与 FD_PaSST（67–475）在同一张表里差一个量级，不能混用；FAD（VGGish）又是另一个尺度。
3. **KL 是 label-level**（PaSST/PANNs 分类器输出），不是波形距离；不同分类器不可比。
4. **CLAP 对非语音/音乐类 foley 偏弱**（训练分布以语音/音乐/一般声音为主），对"脚步声/水声"的区分力有限。
5. **DeSync 对"内容错"不敏感**：只保证时间对齐，不保证声画语义匹配；这正是 "Beyond Time Shifts"（[arXiv:2607.09091](https://arxiv.org/abs/2607.09091)）批评的核心：生成模型的失败常常是**结构性幻觉**（画面里没有的声源、声源错位），不是简单时间平移。
6. **指标可被"刷"**：PrismAudio 直接把 CLAP/DeSync/PQ/CRW 当 RL 奖励，论文自述在语义与同步上"甚至超过 ground truth"——说明这些指标存在 Goodhart 风险，作训练奖励时需 held-out 指标与人工复核。

### A5.4 常用指标组合（可直接抄）
- **V2A 最小集**：CLAP + IB-score + DeSync + FD_PANNs + KL_PaSST（+ PQ 若关心听感）。
- **立体声 V2A**：在上一行基础上加 GCC MSE + CRW MSE（或用 ILD Error 替代）。
- **JAVG（联合生成）**：DeSync + IB + CLAP + FD/FAD + JavisScore（语义同步）+ LSE-D/C（有人脸说话时）+ HelixBench spatial（有相机运动/双耳时）。
- **数据筛选/训练奖励**：AV-Align（时间过滤）+ ImageBind（语义过滤）+ PQ（质量过滤），但**不要**用最终报告指标当唯一 reward。

## A6. MLLM 当 AV 对齐 Judge：论文与可靠性证据

### A6.1 直接相关的论文
| 论文 | 做了什么 | 关键可靠性证据 |
|---|---|---|
| **Omni-Judge**（[arXiv:2602.01623](https://arxiv.org/abs/2602.01623)，2026-02） | 系统评估 omni-LLM（Qwen3-Omni 30B）能否当 T2AV judge，9 个维度，Sora 2 / Veo 3 输出，对人工评分算 Kendall τb / Spearman ρ / Pearson r | **A/V 同步维度很弱**：Sora 2 上 Omni-Judge τb/ρ = **0.110/0.121**（Pearson 0.201），低于 ImageBind 的 **0.161/0.209**（Pearson 0.239）；视频质量最好也只有 τb≈0.126（3 FPS）。但语义维度强：audio-text τb/ρ = **0.292/0.345**、AV-text 0.139/0.151，超过 CLAP/ImageBind/ViCLIP。作者归因于**输入帧率限制（3–5 FPS）与时间分辨率不足** |
| **AVGen-Bench**（[arXiv:2604.08540](https://arxiv.org/abs/2604.08540)，ICML 2026） | 11 类任务、10 个细粒度维度的 T2AV 基准；**专家模型 + MLLM** 混合评测；85 个共享任务、10 名专家标注 | 自动指标与专家判断：Text Rendering Pearson **0.9657**、Facial Consistency 0.8270、Speech Coherence 0.8300、Physical Plausibility 0.8290、Holistic Semantic 0.8402；**Pitch Accuracy 仅 0.5544**。同步用 SyncFormer（视觉运动 vs 声音起始的时间差）+ SyncNet（口型误差，帧） |
| **PRISM-Bench**（ACM MM 2026，[DOI:10.1145/3767308.3836100](https://dl.acm.org/doi/10.1145/3767308.3836100)） | 900 条人工核验样本、音频为中心的 T2AV 诊断基准；**增强版 MLLM-as-a-Judge**，盲测、与 GT 参考成对比较 | 以"盲测成对比较 + GT 参考"降低 MLLM 绝对打分的漂移；论文自述为 audio-centric 诊断 |
| **Beyond Time Shifts**（[arXiv:2607.09091](https://arxiv.org/abs/2607.09091)，2026-07） | 提出**无参考** omni-LLM 评测器：把成对人类偏好排序蒸馏成连续、全局一致的标量；构建 **SynthSync** 生成失败数据集（VGGSound/FoleyBench test split，约 1,767 条），用 ℝ-GRPO 训练；主张同步应评"因果-语义一致性"而非仅时间平移 | 对现有指标（SyncNet/DeSync）的批评有据：它们"预设结构正确、把同步简化为时间对齐"，在生成模型出现结构性幻觉/非对称跨模态关系时失效；论文报告在 SynthSync 上 SOTA，但**尚无第三方复现** |
| 附带：VABench（CVPR 2026，[论文页](https://openaccess.thecvf.com/content/CVPR2026/papers/Hua_VABench_A_Comprehensive_Benchmark_for_Audio-Video_Generation_CVPR_2026_paper.pdf)） | 含专门的空间声学测试用例；报告 Text-Audio Align / Audio-Visual Align 与主观维度 | 空间部分以题项设计为主，指标定义不透明，属于"评测维度"而非"标量指标" |

### A6.2 结论：有没有"AV judge 基准"？
- **有雏形，但没有公认标准**。目前可称"AV judge 基准"的只有三类：
  1. **judge 的元评估**：Omni-Judge（9 维 vs 人类相关性）——目前最接近"AV judge 可靠性基准"的工作；
  2. **judge 作为评测组件**：PRISM-Bench、AVGen-Bench、VABench——用 MLLM 打分，但验证的是"整条评测流水线"与人类的一致性，不是 judge 本身；
  3. **judge 训练数据**：SynthSync（成对排序）——用于训练无参考 judge，规模小（~1.8k 对）。
- **可靠性结论**：omni-LLM 对**语义/文本对齐**可靠（τ≈0.2–0.35，接近或超过 CLAP/IB），对**帧级 A/V 同步不可靠**（τ≈0.1，且随输入帧率变化）；**成对比较比绝对打分稳**（PRISM-Bench/AVGen-Bench 都采用 pairwise）；专家模型 + MLLM 混合 > 纯 MLLM。
- **实践建议**：把 MLLM 当"失败模式归因器/语义对齐 judge/成对偏好 judge"，**不要**用它替代 DeSync/LSE 的数值判断；报告时必须给出与人类的相关系数（Kendall/Spearman/Pearson）和输入帧率。

## 摘要（约 300 字）

本文核实 2026-12 前的音视频同步与空间一致性指标。口型级 LSE-D/LSE-C 是 SyncNet 嵌入的 L2 距离与谷深，仅正脸可检测时有效，Wav2Lip 级约 6.4/7.8，跨实现不可比。事件级事实标准是 Synchformer 的 DeSync（秒）：良品 0.44–0.55 s、未条件化约 1.2 s，但只测偏移不测内容。AV-Align 在生成视频上 AUROC 仅 0.5296、接近随机；JavisScore（ImageBind 滑窗取最低 40% 帧）AUROC 0.65，是更好的语义同步替代。"空间一致性"至少四种量纲：HelixBench 三区域分（−100…100，0.98 与 −5.74 同列，0 随机、负为反侧）、AVW-4k ILD（dB）、AudioCanvas GCC/CRW MSE（TDOA 分布、单位未标明）、VABench 题项，互不可比且都不做声源分离。V2A 已固化四轴组合：FD/KL/IS、CLAP/IB、DeSync、PQ/MOS，立体声加 GCC/CRW。MLLM 作 AV judge 语义维度可用（τ≈0.2–0.35），帧级同步不可靠（τ≈0.1），尚无公认 judge 基准。最小集：无参考 DeSync+IB/JavisScore+空间分+小样本 MOS；有参考再加 FD/KL、ILD 或 GCC/CRW、onset，并配人工校准与 held-out 指标。开源实现方面，LSE 有 syncnet_python/Wav2Lip，DeSync 有 av-benchmark/FastVideo，HelixBench 有 HF 数据集，而 JavisScore、AudioCanvas、AVW-4k 的独立代码均未找到，复现需自行按论文实现。报告须固定 checkpoint、帧率、响度归一化与 face crop 策略，且只在同一 benchmark 内比较绝对值。
