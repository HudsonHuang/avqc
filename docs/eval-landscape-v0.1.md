# AVQC 评测面：VAE / 音视频生成 / 音频多模态 清单与两层执行计划

> v0.2 · 2026-12-08 · 研究员
> 依据：`docs/methodology.md`（指标定义与失效条件）、`docs/proposal-v0.md`（定位与 MVP 边界）、`docs/magi2-sample-audit.md`（MAGI-2 样片审计，只读引用）。
> **2026-12-08 用户定调（本轮收窄）**：先跑**不花钱**的两条——VAE 重建、公开 Demo 产物；**API 调用层整体暂缓**，等用户准备 Prompt set。判定标准只有一条：**能不能拿到可评测的音频/音视频文件**；权重是否公开只作信息项，不作分类依据。

> 本文其余部分做调研与规划：**没有调 API、没有改 benchmark 代码。**

---

## 0 这套 benchmark 到底测什么（先对齐）

AVQC 不是「第 4 个综合榜单」。它测三件事：

1. **音频工程 QC**：LUFS / true peak / 削波 / 有效带宽 / 假立体声（ILD/ICC）/ 相位与单声道兼容 / DC / 断音 / 交流声 / 谱线——每条都带阈值依据与失效条件（methodology §1–§6）。
2. **音画同步**：onset × motion 的偏移毫秒数 + 置信度，可靠性门限不通过时只报低置信（§7）。
3. **测量效度**：合成失真注入 → 每个指标/judge 的检出率、误报率、MAE、与人评相关；**先证明尺子可信，再给模型打分**（proposal §2.2 楔子 1）。

所以本清单的意义：**哪些产物能被这套尺子评、评之前要做什么过滤、哪些只能拿 API 产物**。

---

## 1 MuseDB 核查：已确认 = MUSDB18-HQ

用户 2026-12-08 确认：**MuseDB 就是 MUSDB18-HQ**，不是内部数据集。VAE 重建评测的输入就用它。

| 项 | 规格（公开版） |
|---|---|
| 规模 | 150 首完整曲目（100 train / 50 test） |
| 轨道 | 每首 5 个 WAV：mixture + vocals / drums / bass / other 四轨 stems |
| 格式 | 未压缩 WAV，**44.1 kHz，立体声 2 声道** |
| 授权 | 学术/非商业研究（MUSDB 原条款） |
| 出处 | Zenodo record 3338373（Rafii et al. 2019） |

### 1.1 体积与下载方案（**已量体积，未下载**）

- 官方分发是**单个压缩包** `musdb18hq.zip`，精确体积 **22.66 GB（22,656,664,047 B）**；150 首 → 平均 ≈151 MB/首。
- **10 首子集 ≈ 1.5 GB**（每首 5 个 WAV：mixture + 4 stems）。
- Zenodo 记录 3338373 是**受控访问**（需提交学术用途申请、等人工批准）；本机当前也**访问不通**（`curl https://zenodo.org` → 000）。所以「下载前」有两道门：**访问批准 + 网络**。
- 官方是单 zip，「只下 10 首」不能直接点下载，两条路：
  - **路线 1（推荐，合规）**：拿到访问后用 HTTP Range 读 zip 中央目录，只取 10 首的成员（`remotezip`）：
    ```bash
    pip install remotezip
    # 文件名/路径以 Zenodo 记录页为准；下面按 musdb18-hq/ 前缀示例
    python - <<'PY'
    from remotezip import RemoteZip
    url = "https://zenodo.org/records/3338373/files/musdb18hq.zip"
    want = ["test/001", "test/002"]   # 10 首，选曲见下
    with RemoteZip(url) as z:
        members = [n for n in z.namelist() if any(w in n for w in want)]
        z.extractall("data/musdb10", members=members)
    PY
    ```
  - **路线 2（备用，先验格式再定）**：ModelScope `OmniData/MUSDB18`（本机可达，License 标 MUSDB18 Custom）；或 HF 镜像 `danjacobellis/musdb`（parquet 分片，**不是原始 WAV**，须先验 44.1k/立体声是否与官方一致）。
- 下载后按官方 md5/sha 校验，并记录版本与日期。

**10 首选曲**：MUSDB 官方**不带曲风标签**，无法按「风格」挑。先用 `test/001–010`（最常被引用的评测集），跑通后混入 train 抽样；试听后人工补风格标注。

### 1.2 重建评测的输入准备（不默认整曲）

| 步骤 | 规则 | 理由 |
|---|---|---|
| 采样率 | 保持 44.1 kHz；若目标 VAE 要求 32 kHz（如 H3 AudioVAE）→ **显式 soxr 重采样并记录**，不做隐式重采样 | methodology 开头即要求 native SR；跨模型比较要标出重采样 |
| 声道 | **保持立体声，不 downmix** | 用户口径「只评非单通道」 |
| 切段 | 每首取 **5 段 × 10 s**（覆盖 intro/verse/chorus/breakdown/outro），段间 50% 重叠 | 统一时长便于跨 VAE 比较；覆盖不同混音密度 |
| 长上下文 | 另做 1 次「整曲一次过」（对 6:20 级别的模型）作为补充，不与 10 s 段混算 | 长序列失败模式（漂移/累积误差）只在整曲上暴露 |
| 输入形态 | **stems 单独重建 + mixture 重建都跑** | 分离「分离误差」和「编解码误差」 |
| 电平 | 不改变输入电平、不做增益归一化；记录 peak/LUFS | 重建要相对参考，归一化会掩盖失真 |
| 重建指标 | 现有 T0 指标（带宽/立体声/响度/削波）+ 新增波形级重建指标（建议 SI-SDR、对数谱距离） | 后者 methodology 里还没有，**需要先补一页指标定义与失效条件** |

---

## 2 清单 A：编码器往返评测（非波形 + 波形，同一张表）

> **2026-12-08 用户修正**：非波形 encoder（tokenizer）和波形 encoder（VAE）**用同一套往返测量、同一套指标**，放在同一张表里——上半部分非波形，下半部分波形。
> **LSD / SI-SDR / 频谱类指标直接横比**，它们本质上测的是同一件事：编码-解码往返后离原始波形有多远。
> 个别只对某一类成立的量（例如 latent 空间的维度/码本统计）单独标注，不影响整类进表。

### 2.1 上半部分：非波形 encoder（离散 tokenizer）

| # | 模型 | 发布方 / 版本 | 规模 | 码本 / 帧率 | 24GB | 备注 |
|---|---|---|---|---|---|---|
| N1 | Step-Audio 2 audio tokenizer | 阶跃星辰 · 2025-07 | 523 MB ONNX | 语义 16.7 Hz/1024 + 声学 25 Hz/4096 | ✅（CPU 可跑） | 往返：audio→tokens→audio |
| N2 | Seed Audio 等闭源 tokenizer | 字节等 | 未公开 | 未公开 | — | 实现未公开，暂不可评 |

**往返指标（与下半部分同一套）**：`structure`、`snr`、`correlation`、`mel_distance`（= LSD 类）、T0 工程指标；tokenizer 额外报 token rate 与码本利用率（这一项只对离散类有意义，单列）。

### 2.2 下半部分：波形 encoder（连续 latent VAE）

| # | 模型 | 发布方 / 版本 | 参数量 | 显存估算 | IO 规格 | 24GB | 备注 |
|---|---|---|---|---|---|---|---|
| W1 | Stable Audio 3.0 Medium | Stability AI · 2026-05-20 | 1.4 B（整模型） | 8–12 GB（估） | 44.1 kHz 立体声、≤6:20 | ✅ | VAE 含在单文件里 |
| W2 | Stable Audio 3.0 Small / Small SFX | Stability AI · 2026-05-20 | 0.459 B | 3–5 GB（估） | 最长 2 min | ✅ | 轻量对照 |
| W3 | Stable Audio Open 1.0 VAE | Stability AI · 2024-07 | 未单独公布 | 1–3 GB（估） | 44.1 kHz 立体声、≤47 s | ✅ | **MAGI-2 用的就是它**，不重复计数 |
| W4 | MiniMax H3 AudioVAE | MiniMax · 2026-08-03 | **151.3 M（实测）** | **< 2 GB**（CPU 已验证） | 32 kHz 立体声、40 Hz latent | ✅ | 已跑通 10 首 |
| W5 | HunyuanVideo 1.5 音频分支 | 腾讯混元 · 2025-11 | 待核 | 待核 | 待核 | 待核 | 需确认是否独立 VAE |
| W6 | HunyuanVideo-Foley 音频编码 | 腾讯混元 · 2025-09 | 待核 | 待核 | 待核 | 待核 | 需确认 codec 形态 |
| W7 | LTX-2 / Ovi / MOVA 音频分支 | Lightricks / 社区 · 2026 | 待核 | 待核 | 待核 | 待核 | 逐个核 |

**往返指标**：与 2.1 同一套（`structure / snr / correlation / mel_distance / T0`）；连续类额外可报 latent 维度与帧率（只对连续类有意义，单列）。

### 2.3 边界

- 权重是否公开只作信息；能否评测看「能否拿到可评测文件或可调用实现」。
- MAGI-2 Preview 音频分支 = SAO 1.0 VAE（逐字节一致），**榜单不重复计数**。
- 两区之间的数字**直接放在一起看**；分区只是为了让读者知道 encoder 形态，不是「不可比」的挡箭牌。

### 2.4 跑通状态（2026-12-08）

| 编码器 | 状态 |
|---|---|
| W4 MiniMax H3 AudioVAE | ✅ 10 首跑完：SNR 8.07 dB / r 0.916 / mel 2.28 dB |
| W3 Stable Audio Open 1.0 VAE | ✅ 10 首跑完：SNR 5.95 dB / r 0.861 / mel 2.83 dB |
| N1 Step-Audio 2 tokenizer | ⚠️ **incomplete**：仓库只有 encoder ONNX（fbank→tokens），缺 tokens→波形的 flow+vocoder，往返做不了（不是 N/A） |
| W1/W2 Stable Audio 3.0 | ⏸ 待磁盘（9.2 GB 单文件） |
| W5–W7 | ⏸ 先核是否有独立音频 VAE |

明细见 `roundtrip-h3-vs-sao-2026-12-08.md`。

### 2.5 要点补记

- 用户点名的四个 VAE 里，三个能拿到实现（Stable Audio 3.0、Step-Audio 2、MiniMax H3）；HappyWan/Wan 的音频 VAE 无权重，只能按托管产物评。
- **MAGI-2 分两档**：Preview（114B，开源，音频分支=SAO VAE）、旗舰（480B，仅 API）。
- Stable Audio 3.0 的逐项采样率/声道仍待模型卡确认（44.1 kHz 立体声来自 SAO 1.0 文档）。

## 3 清单 B：音视频生成项目（带证据）

> **判定标准（2026-12-08 起）**：只看**能否拿到可评测的音频/音视频文件**。有公开 Demo/样例 → 进第一层；只有 API 且拿不到稳定产物 → **暂缓**（标 ⏸），等 Prompt set。下表「仅 API」「纯开源」两列保留作信息，不再当准入条件。

| 模型 | 公司 | 公开 Demo | 仅 API | 纯开源 | 证据 |
|---|---|---|---|---|---|
| **Seedance 2.5 / 2.5 Flash** | 字节 | ✅ 即梦（Dreamina）/ 豆包专业版 | ✅ 火山方舟 ARK（4K API 2026-10-23 开放） | ❌ | [发布报道 2026-07-31](https://www.chinaz.com/feed/0731/1768285.shtml) · [Comfy 文档](https://github.com/comfy-org/docs/blob/5c5c94688cab70c16ea054abad8bad244b003528/zh/tutorials/partner-nodes/bytedance/seedance-2-5.mdx) |
| Seedance 2.0 / 2.0 mini（上一代） | 字节 | ✅ Dreamina | ✅ 方舟 ARK | ❌ | [Dreamina 页](https://www.byteplus.com/en/activity/seedance2-0) |
| **Kling 4.0**（视频主力；3.0 Omni 仍在） | 快手 | ✅ kling.ai | ✅ 开放平台 | ❌ | [快手 IR：2026-10-15 上线](https://kuaishou.gcs-web.com/zh-hans/news-releases/news-release-details/kelingaixinyidaimoxingklin1g-40zhengshishangxian) · [上证报](https://m.cnstock.com/commonDetail/803453) |
| Kling 3.0 Omni（上一代，原生音频） | 快手 | ✅ kling.ai | ✅ 开放平台 | ❌ | [快手 IR 3.0](https://ir.kuaishou.com/zh-hant/news-releases/news-release-details/keling30xiliemoxingquanmianshangxian-0) |
| MiniMax H3 | MiniMax | ✅ 官方演示 | ✅ Open Platform | ✅ 权重开源 | [开源公告](https://www.minimax.io/news/minimax-h3-open-source) |
| Veo 3.1 | Google | ✅ Flow | ✅ Gemini API / Vertex | ❌ | [Google 博客](https://blog.google/innovation-and-ai/products/veo-updates-flow/) |
| **HappyWan（Wan 4.0）** | 阿里 ATH | ✅ 官网 / 千问 App / 千问办公 / LibTV / Flova | ✅ 百炼，**仅业务空间专属域名**；480P/720P/1080P = ¥0.3/0.6/1.2 每秒 | ❌ 未见开源计划 | [百炼 API 文档](https://help.aliyun.com/zh/model-studio/happywan-video-generation-api-reference) · [发布报道](https://m.163.com/dy/article/LDKJLPLO05199NHJ.html) |
| Wan 2.5（旧条目，已被 HappyWan 取代） | 阿里 | ✅ 通义万相网页 | ✅ Model Studio | ❌ 权重未发 | [阿里云文档](https://www.alibabacloud.com/help/ja/model-studio/wan2-5-t2v) |
| HunyuanVideo 1.5 | 腾讯 | ✅ 混元官网 | ✅ 腾讯云 | ✅ 开放权重 | [HunyuanVideo](https://huggingface.co/tencent) |
| HunyuanVideo-Foley | 腾讯 | ✅ 混元官网可试 | — | ✅ 开放权重 | [HF](https://huggingface.co/tencent/HunyuanVideo-Foley) |
| **MAGI-2 旗舰（480B）** | **Sand.ai** | ✅ Sand.ai / Higgsfield / SandBase 有试用 | ✅ SandBase（¥0.5/s，1080p） | ❌ 权重未发布 | [SandBase T2V](https://www.sandbase.ai/models/sandai/magi-2/text-to-video) · [Higgsfield](https://higgsfield.ai/blog/higgsfield-magi-2) |
| **MAGI-2 Preview（114B）** | **Sand.ai** | ✅ 同上 | ✅ | ✅ Apache-2.0 权重 | [Qiniu 对比文](https://news.qiniu.com/articles/magi-2-vs-seedance-2-5) |
| Sora 2 | OpenAI | ✅ 应用内 | ✅ | ❌ | — |
| **Gemini Live（gemini-4-live）** | Google | ❌ 无产物可下载 | ✅ 仅 Live API · **⏸ 暂缓** | ❌ | [Gemini 模型页](https://aistudio.google.com/docs/models/gemini-3.8-live) |

**分类结论**：
- **有公开 Demo/产物可抓**：Seedance 2.0、Kling 3.0/4.0、MiniMax H3、Veo 3.1、Wan 2.5、HunyuanVideo 1.5、HunyuanVideo-Foley、MAGI-2（旗舰与 Preview 都有demo；本仓已有 4 条样片审计）、Sora 2。
- **只能 API、拿不到稳定公开产物**：**Gemini Live**（实时音视频对话，输出不落地成可评测视频）；Wan 2.5 的 VAE 侧同样只能走 API。
- **纯开源**：MiniMax H3、HunyuanVideo 1.5、HunyuanVideo-Foley、**MAGI-2 Preview**、LTX-2、Ovi、MOVA、Wan 2.2（无原生音频）。

### 3.1 MAGI-2 ≠ 字节（重要澄清）

- 发布方是 **Sand.ai（北京三呆科技，曹越创立）**，与字节 Seedance / Seed Audio **不是同一家**，架构也不同（Sand.ai 走自回归，Seedance 走扩散）。
- 因此**不与 Seedance/Seed Audio 合并评估**，作为独立竞品单独进榜；第三方（Higgsfield / Artificial Analysis）的盲测对比只能作为背景，不能当我们的结论。
- 与已有审计的关系：`docs/magi2-sample-audit.md` 已对 **4 条 MAGI-2 demo** 做过 T0 + 同步分析（AAC 128 kbps、近双单声道、同步全部低置信）。这批分析可**直接复用**，不必重跑；后续扩到 20–30 条即可。

---

### 3.2 为什么 HappyWan 的 Demo 优先级最高

HappyWan 是**原生声画同步生成**（对白 / BGM / 音效与画面一起出），正好是 AVQC 最该评的那类产物——不是后配音、不是解耦 V+A。它的“全模态参考 + 45 s 直出”也覆盖了我们 prompt 设计里最难的几类（多角色对话、材质 foley、音乐表演）。

执行优先级：**HappyWan 公开 Demo 产物 > Seedance 2.5 / Kling 4.0 > 其它**。注意它 API 只在百炼业务空间域名下可用（`{WorkspaceId}.{region}.maas.aliyuncs.com`），不支持 DashScope 域名，且模型/URL/Key 必须同地域——这决定第二层的接入方式（见 Q16）。

---

## 4 清单 C：音频多模态生成模型（归层）

| 模型 | 公司 | 能力 | 权重 | 归层 | 证据 |
|---|---|---|---|---|---|
| Seed Audio 1.5 | 字节 | 文本/音频/视频参考→完整音轨，6 min，多轨分离，30+ 语种配音 | ❌（仅产品） | **第一层**（Dreamina 有公开产物） | [Seed 博客](https://seed.bytedance.com/en/blog/introducing-seed-audio-1-5-audio-creation-for-professional-production) |
| Step-Audio 2 / 2-mini | 阶跃 | 语音对话、语音生成（端到端） | ✅ Apache-2.0 | **第一层**（本地可跑，产物可评） | [StepFun 文档](https://platform.stepfun.com/docs/zh/guides/developer/audio-chat) · [HF](https://huggingface.co/stepfun-ai/Step-Audio-2-mini) |
| Qwen3-Omni-30B-A3B | 阿里 | 音频/视频理解 + 语音生成（非音乐/音效） | ✅ Apache-2.0 | **第一层**（本地） | [技术报告](https://ar5iv.labs.arxiv.org/html/2509.17765) |
| Gemini 4 Live | Google | 实时音视频对话，语音输出 | ❌ | **第二层**（API-only） | [Gemini 模型页](https://aistudio.google.com/docs/models/gemini-3.8-live) |
| MiniMax Speech 系列 | MiniMax | TTS/语音 | ❌ | 待核（是否需要） | — |

> 用户判断「这类用的 VAE 跟音视频模型相似」——从 Seed Audio 1.5 的公开描述（共享 conditioning 空间、压缩声学表征、6 min 长序列）看方向一致，但**具体 VAE 未公开**，不能直接当同一套评。

---

## 5 两层执行计划

### 5.1 第一层：公开 Demo / 公开产物

**数据从哪来**
- 官网页面的示例视频/音频（Kling、Veo Flow、通义万相、混元、Dreamina、Seed Audio、Sand.ai）
- 开源仓库的样例与 `assets/`（MiniMax H3 的 HF 仓库带 `t2va.mp4` 等参考输出）
- 官方博客里的演示媒体；**MAGI-2 已有 4 条样片**（本仓 `report-magi2/`，不入公开仓）

**采集流程（每条都要记：URL、抓取日期、页面版本、原始容器格式）**
1. 抓取原始文件（不要转码）→ `ffprobe` 记声道数/采样率/码率/容器
2. **去单通道（只删分发造成的）**：声道数 = 1 → 记 `dropped_mono_from_distribution` 并剔除；2 声道但 `ICC > 0.99 且 side < −60 dB` 若是平台转码造成，同样剔除；**模型自身输出就是近双单声道的，保留并记 `near_dual_mono_from_model`**，单列「立体声真实度」计分（用户 2026-12-08 决定）
3. 剩余片段跑 `avqc scan`（T0 全量 + T1 子集 + 同步）
4. 报告里标注 delivery 是否 lossy（methodology §2 的 lossy-delivery policy：AAC/MP3 的 12 kHz 天花板不算模型缺陷）

**过滤与 MAGI-2（已定，2026-12-08）**：MAGI-2 的 4 条审计样片里 3 条 ICC 0.988–0.999、side/mid −33～−27 dB，属「近双单声道」，但这是**模型输出**而不是分发链路造成 → **保留并计分**，记 `near_dual_mono_from_model`，进「立体声真实度」一栏。只有平台转码成单声道/双单声道的才记 `dropped_mono_from_distribution` 剔除。

**工作量**：每模型 10–20 条公开产物，单模型 1–2 小时（采集+跑分）；9–10 个模型约 2–3 个工作日。**不花钱**（除 MAGI-2 若需申请试用账号）。

**风险**：平台把产物转成 mono/128 kbps AAC → 带宽与立体声结论会失真，必须在报告里区分「模型缺陷」和「分发损失」。

### 5.2 第二层：API 调用 —— **暂缓（2026-12-08 用户定调）**

用户明确：API 那层晚点做，届时准备一个合适的 Prompt set 再统一测试。本层**不列账号、不列预算**，也不作为当前交付的一部分；清单里仍保留模型与 API 端点信息（`§3`），等 Prompt set 到位再启动。

启动时要准备的就三样：Prompt set、账号/Key、采样协议（proposal §3.3 的 60 条分层 prompts 可直接复用）。

### 5.3 三类产物怎么进两层

| 产物类 | 第一层（有产物） | 第二层（API） |
|---|---|---|
| ① VAE 重建 | 本地跑 A1–A3/A7/A9：MUSDB stem → encode/decode → 与原轨对比（T0 + 重建指标） | Wan 音频分支、MAGI-2 旗舰：**评不了重建**，只能评 API 产物 |
| ② 音视频生成产物 | 抓 Dreamina/Kling/Flow/万相/混元/Sand.ai 的公开样例（MAGI-2 已审 4 条） | 同协议补 API 采样（MAGI-2 旗舰、Gemini） |
| ③ 音频多模态 | Seed Audio 1.5 公开产物、Step-Audio 2/Qwen3-Omni 本地产物 | Gemini Live |

---

### 5.4 最小链路（下一步优先，先跑通一条）

目标：**H3 AudioVAE + 10 首 MUSDB → 重建 → AVQC 打分 → 一张表**。这条通了，其它 VAE 只是换编码器。

| 步 | 动作 | 产物 | 依赖 |
|---|---|---|---|
| S0 | 下 10 首 MUSDB（≈1.5 GB）+ H3 `audio_vae`（**577.4 MB**，单文件 `diffusion_pytorch_model.safetensors`） | `data/musdb10/`、`models/h3_audio_vae/` | Zenodo 访问批准 + 网络（见 Q15） |
| S1 | 44.1k 立体声 → 10 s 段（5 段/首，50% 重叠）；H3 需 32k 时显式 soxr 并记录 | 片段清单 JSONL | — |
| S2 | H3 AudioVAE encode→decode（按声道独立，40 Hz latent） | 重建 wav + latent 统计 | 577 MB 模型；CPU 可试，显存待测 |
| S3 | 原轨 vs 重建：T0 指标（LUFS/TP/带宽/ICC/相位/削波/断音） | `report.json` | 现有 `avqc`，无需改代码 |
| S4 | 补重建指标（SI-SDR / 对数谱距离）——**先补 methodology 一页** | 指标定义 + 数值 | 需新写 |
| S5 | 出表：10 首 × {mixture, 4 stems} × 指标 | markdown 表 | — |

工作量：S0–S3 约 1–1.5 天（不等人批的时间），S4 半天。

**状态（2026-12-08）**：H3 AudioVAE 已加载（151.3 M 参数），10 首 MUSDB 重建 + AVQC T0 已跑通，SI-SDR 均值 8.20 dB；结果见 `s0-s3-minimal-pipeline-2026-12-08.md`。S4（重建指标页）、S5（50 条扩展到 250 条）未做。

---

## 6 开放问题（要用户拍板 / 要账号 / 拿不到）

| # | 问题 | 类型 | 影响 | 建议 |
|---|---|---|---|---|
| Q1 | ~~MuseDB 是什么~~ → **已确认 MUSDB18-HQ** | 已关闭 | — | 按 44.1k/立体声/4 stems 设计 |
| Q2 | Wan/HappyWan 音频 VAE 无权重 → 不影响「可评」判定：可按托管产物评，只是做不了重建对比 | 信息项 | 少一个重建对比项 | 记录即可，不作为排除理由 |
| Q3 | Step-Audio 2 是 tokenizer 不是波形 VAE，纳入重建评测吗？ | 用户拍板 | 决定 A4 是否进 A 类 | 建议单列「tokenizer 往返」不混进 VAE |
| Q4 | H3 AudioVAE 单独提取使用是否在 Community License 允许范围 | 法务 | 能否本地重建 | 读 license 后再动 |
| Q5 | ~~账号/Key~~ → **全部暂缓**（API 层等 Prompt set） | 已暂缓 | — | 不处理 |
| Q6 | ~~第二层预算~~ → **暂缓** | 已暂缓 | — | 不处理 |
| Q7 | 人评 3–5 人 × 2h | 用户 | 指标校准的可信度 | MVP 先 1–2 人 pilot |
| Q8 | 各平台 ToS 是否允许下载产物再评测 | 合规 | 第一层能否公开数据 | 只内部用、不重分发 |
| Q9 | 「非单通道」判定阈值 | 用户确认 | 去单通道的边界 | 建议：1ch 直接排除；2ch 且 ICC>0.99/side<−60dB 排除 |
| Q10 | 时长/分辨率是否统一 | 用户 | 跨模型可比性 | 统一 5–10s、720p |
| **Q11** | **MAGI-2 旗舰权重「尽快开源」，等不等？** | 用户拍板 | 决定它在第一层还是第二层 | 现在按第二层（API）排；权重一放就补第一层 |
| **Q12** | ~~近双单声道：过滤还是保留~~ → **已定 2026-12-08**：只过滤分发造成的单声道（`dropped_mono_from_distribution`）；模型自身近双单声道保留并计分（`near_dual_mono_from_model`），单列「立体声真实度」 | 已关闭 | — | 已写进 §5.1 采集协议 |
| **Q13** | ~~MUSDB18-HQ 放哪~~ → **已定 2026-12-08**：先下 **10 首（≈1.5 GB）** 跑通流程；全量等磁盘腾出 | 已关闭 | — | 见 §1.1、§5.4 |
| **Q15** | ~~MUSDB 下载路径~~ → **已解决 2026-12-08**：走 ModelScope 镜像 `danjacobellis/musdb18HQ`（parquet 分片），抽出 10 首验证为 WAV 44.1k/立体声/5 源；**未用 Zenodo**。镜像非官方，MUSDB 仅限学术非商业，内部评测不重分发 | 已关闭 | — | 见 `s0-s3-minimal-pipeline-2026-12-08.md` |
| **Q16** | ~~HappyWan 业务空间/Key~~ → **暂缓**（API 层） | 已暂缓 | — | 等 Prompt set 时一并准备 |
| **Q17** | HappyWan 是否确有开源计划？（截至 2026-12-08 检索未见） | 用户确认 | 若将来放权重，它可从第二层升到第一层 | 现按 API-only 排；持续盯官方公告 |
| **Q14** | **重建指标（SI-SDR / 对数谱距离）要不要进 methodology？** | 用户/研究员 | VAE 重建的「保真度」目前没有指标页 | 先补定义与失效条件，再加进报告 |

---

## 7 证据链接汇总

- MiniMax H3 开源与 H3-AudioVAE 规格：<https://www.minimax.io/news/minimax-h3-open-source>
- Stable Audio 3.0（开放权重、6:20）：<https://stability.ai/news-updates/meet-stable-audio-3-the-model-family-built-for-artistic-experimentation-with-open-weight-models>
- Step-Audio 2-mini（Apache-2.0）：<https://huggingface.co/stepfun-ai/Step-Audio-2-mini>
- HunyuanVideo-Foley：<https://huggingface.co/tencent/HunyuanVideo-Foley>
- Wan 2.5（API-only）文档：<https://www.alibabacloud.com/help/ja/model-studio/wan2-5-t2v>
- Kling 3.0 系列上线：<https://ir.kuaishou.com/zh-hant/news-releases/news-release-details/keling30xiliemoxingquanmianshangxian-0>；API 能力表：<https://kling.ai/document-api/guides/capability-map/video.md>
- Seedance 2.0（Dreamina）：<https://www.byteplus.com/en/activity/seedance2-0>
- Veo 3.1：<https://blog.google/innovation-and-ai/products/veo-updates-flow/>
- Seed Audio 1.5：<https://seed.bytedance.com/en/blog/introducing-seed-audio-1-5-audio-creation-for-professional-production>
- Gemini Live：<https://aistudio.google.com/docs/models/gemini-3.8-live>
- Qwen3-Omni 技术报告：<https://ar5iv.labs.arxiv.org/html/2509.17765>
- MUSDB18-HQ：<https://zenodo.org/record/3338373>
- MAGI-2 规格与定价：<https://www.modellix.ai/blog/magi-2>；SandBase API：<https://www.sandbase.ai/models/sandai/magi-2/text-to-video>；Preview 开源状态：<https://news.qiniu.com/articles/magi-2-vs-seedance-2-5>
