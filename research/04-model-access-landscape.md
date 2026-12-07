# 头部音视频生成模型可及性调研（2026-12）

> 核实时间：2026-12-04（Asia/Shanghai）。口径：能通过「官方产品页 / 定价页 / 文档」或官方控制面（火山方舟 ARK CLI、阿里百炼 `bl`、CompShare CLI）拿到的数据才算数；网上搜不到官方口径的一律写「未找到」，不做推测补齐。价格币种按官方页面标价（人民币/美元分开列）。
>
> 取证方式：① 直连官方控制面（`arkcli models search` 实测方舟模型目录、`bl model list` 实测百炼模型市场与秒级单价、`compshare minimax create --help` 实测 H3 参数）；② 官方页面渲染取证（Higgsfield/seedance.tv/SandBase/火山文档/MiniMax 文档）；③ web_search 仅用于定位官方 URL（全程 5 次，未抓大 PDF）。

## 结论先行（TL;DR）

1. **4 家都能马上评**，没有一家是「只有 demo 没有 API」：Gemini Omni（绑卡即用，无免费额度）、MiniMax H3（国内/国际双平台充值即用）、Seedance 2.0（方舟开通需余额 ≥200 元）、MAGI-2（官方 sand.ai 需申请且暂不支持充值，但 Higgsfield API / SandBase 可立刻调，$0.08/秒）。
2. **预算**：4 家各 60 条 5–8s 有声视频，主档（MAGI 1080p / Seedance 720p / MiniMax 768P / Omni 720p）约 **¥1,000（$140）**；高档（Seedance 1080p / MiniMax 2K / Omni 1080p）约 **¥1,800（$250）**。
3. **贵不贵**：单价从低到高 ≈ **Gemini Omni $0.07/s ≈ MAGI-2 $0.08/s < MiniMax 768P ¥0.50/s < Wan 3.0 720P ¥0.60/s < Seedance 720p ¥0.99/s < Kling 3.0 带声 ≈$0.14/s < Seedance 1080p ¥2.48/s**。Seedance 1080p 一条 6.5s 要 ¥16，是 Omni 720p 的 5 倍；MAGI 只有 1080p，无法靠降分辨率省钱。
4. **卡在哪**：
   - **复现**：Seedance 2.0、MiniMax H3、MAGI-2、Gemini Omni 公开 API 均**无 seed 参数**，只能多次采样；Wan3.0 有 seed 但官方也不保证一致。
   - **时长**：Seedance 4–15s、MiniMax 4–15s（Max 版 5–15s）、MAGI 4–30s、Omni 3–15s（续写可到 30s）。
   - **参考音频**：MAGI ≤5 段（总 ≤15s）、Seedance 0–3 段、MiniMax ≤3 段、**Omni 不支持音频输入**。
   - **地区/合规**：MiniMax H3 开源权重许可排除**美/欧/英/韩**；Omni 的「编辑/续写上传视频」在 **EEA/瑞士/英国**不可用；Seedance 不允许上传含真人人脸参考素材。
   - **门槛**：Seedance 需余额 ≥200 元；MAGI 官方暂不支持充值；OpenAI 官网对自动化访问封禁（Sora 2 官方价未能取证）。
5. **建议主评组合**：MiniMax H3（2K + 同步立体声 + 参考音频，能力最全）+ Seedance 2.0（原生有声 + 方舟生态，做基线）+ MAGI-2（30s 长镜、$0.08/s 最低成本）+ Gemini Omni（对话式编辑/续写，测指令控制）；开源对照用 **Ovi**（24GB fp8 可跑）和 **JavisDiT++**（2.1B，最便宜的控制变量实验）。

## 总表（可及性 × 声音 × 价格）

| 模型 | 厂商 / 时间 | 原生带音频 | 时长 | 分辨率 | 参考音频 | seed | 公开 API 入口 | 主档价格 | 门槛 / 地区 | 评测就绪 |
|---|---|---|---|---|---|---|---|---|---|---|
| **MAGI-2** | Sand AI / 2026-11（480B MoE，28B 激活） | **是**（音画联合，Sound 开关） | **4–30s** | **仅 1080p** | **≤5 段**（另有 10 图/5 视频） | 无 | Sand.ai `magi-2`；Higgsfield API；SandBase 三卡 | **$0.08/s**（≈¥0.57/s）；Higgsfield 网页 ≈1.5× | 官方暂不支持充值；无官方地区限制说明 | ★★★★☆（贵在只能 1080p） |
| **Seedance 2.0** | 字节 / 方舟（260128） | **是**（`generate_audio` 默认 true，24fps） | **4–15s** | 480p/720p/1080p/4K（Fast/Mini 仅 480/720p） | **0–3 段** | **无** | 方舟 `POST /api/v3/contents/generations/tasks`，`doubao-seedance-2-0-260128` | 720p **¥0.99/s**；1080p ¥2.48/s；4K ¥5.05/s（5s 示例价） | 余额 ≥200 元/资源包；禁真人脸参考 | ★★★★★（生态最成熟） |
| **MiniMax H3** | MiniMax / H3 系列 | **是**（同步立体声，`generate_audio` 默认 true） | **4–15s**（Max 5–15s） | 768P/**2K**（Hs/Lite/Max 480P/768P） | **≤3 段**（总 ≤15s） | 无 | `api.minimax.cn` 或 `api.minimax.io`，`POST /v2/video_generation`，模型名 `MiniMax-H3(-Highspeed/-Lite/-Max)` | 768P **¥0.50/s**；2K ¥0.80/s（$0.08/$0.13） | 国内/国际双站；开源权重许可排除美欧英韩 | ★★★★★（规格最全） |
| **Gemini Omni** | Google / I/O 2026（1.2 Flash） | **是**（默认生成，prompt 可控音效/音乐） | **3–15s**（默认 10s；续写至 30s） | 360p/720p/1080p(放大)/4K(放大) | **不支持音频输入**（参考图 ≤6、参考视频 ≤3） | 无 | Gemini API **Interactions API**，`gemini-omni-1.2-flash`；Vertex AI 也有 | 720p **$0.07/s**（≈¥0.50/s）；1080p $0.104/s | 付费层 only（无免费额度）；EEA/CH/UK 编辑限制 | ★★★★★（最便宜+编辑强） |

---

## 1. MAGI-2（Sand AI，2026-11 发布）

**一句话：目前「最便宜、最长、带声」的一条路。480B MoE（每段约 28B 激活），4–30s 单镜 1080p，音画联合生成，官方价约 $0.08/秒；权重未开（只有 MAGI-2-preview 研究预览开源）。**

### 1.1 能力与规格

| 项 | 结论 | 依据 |
|---|---|---|
| 时长 | **4–30 秒**（整数秒，按秒计费） | [Higgsfield 官方发布页](https://higgsfield.ai/blog/higgsfield-magi-2)；[SandBase 官方目录说明](https://blog.sandbase.ai/zh-CN/magi-2-on-sandbase-1080p-2026/) |
| 分辨率 | **仅 1080p**（无 720p 档，想省钱只能缩短时长） | 同上 |
| 画幅 | 16:9 / 21:9 / 4:3 / 1:1 / 3:4 / 9:16 六种 | Higgsfield 发布页 |
| 是否带声 | **是，音画同一次生成**；有 Sound 开关，关掉即无声 | Higgsfield 发布页；seedance.tv MAGI-2 页 |
| 音频内容 | 人声/对白、音效、环境音、音乐（对白需写在引号内）；**官方未公布采样率/声道/码率等音频规格** | Higgsfield 发布页、seedance.tv |
| 参考输入 | 最多 **10 图 + 5 视频 + 5 音频**；或首帧+可选尾帧 | Higgsfield 发布页；SandBase（reference 卡同限额） |
| 架构 | 480B MoE，单段约 28B 激活；DiT 路线 | Higgsfield 发布页、seedance.tv |
| 并发 | 网页积分模式同时只跑 1 个 MAGI-2 任务（Enterprise 可提并发） | Higgsfield 发布页 |

### 1.2 在哪些平台能用

1. **Sand AI 官方（sand.ai）**：企业/开发者可申请接入；官方 API model id 记为 `magi-2`，1080p，$0.08/秒。注意：抓取时官方站 `sand.ai` 弹出「按住滑块验证」，未登录的自动化抓取拿不到正文，因此官方页面数字以 SandBase 对 sand.ai 定价页的复核记录为准（同一天复核：$0.08/s、1080p、暂不支持充值）。
2. **Higgsfield（首发合作方，网页 + API 都能用）**：Video → Create Video → Model → MAGI-2；网页与 API 分开计价（见 1.3）。
3. **seedance.tv**：有独立 MAGI-2 页面，支持文生/首尾帧，5s 23 积分、10s 45 积分、30s 135 积分，声音免费包含。**该站页面明确声明自己是独立网站，与 Sand AI / Higgsfield / ByteDance 无关**——它不是官方渠道，只是分销/聚合站，选它要接受第三方风险。
4. **SandBase**：三张卡 `sandai/magi-2/text-to-video`、`sandai/magi-2/image-to-video`、`sandai/magi-2/reference-to-video`，按 `(duration ?? 5) * 0.08` 计费，5s $0.40 / 10s $0.80 / 30s $2.40。
5. **LibTV**：有媒体报道个人创作者可通过 LibTV 体验（该条只有新闻源，未见官方页面，标「待核实」）。

### 1.3 价格 / 积分

| 渠道 | 单价 | 折算 5s / 10s / 30s | 备注 |
|---|---|---|---|
| Sand AI 官方 API | **$0.08/秒**（1080p） | $0.40 / $0.80 / $2.40 | 官方定价页当前「暂不支持充值」，需走申请/企业接入 |
| Higgsfield API | **$0.08/秒**（1080p，与官方同价） | — / $0.80 / $2.40 | 网页显示的是 API 价 |
| Higgsfield 网页积分 | 25 积分/10s；37.5/15s；75/30s | 10s ≈ $1.23（Plus $59=1200 积分，≈$0.049/积分） | 网页价约为 API 价的 1.5 倍 |
| seedance.tv | 23/45/135 积分（5/10/30s） | 需按其积分包换算（未核） | 独立站，非官方 |
| SandBase | $0.08/秒 | $0.40 / $0.80 / $2.40 | 三张卡分别文生/图生/参考生 |

### 1.4 地区限制 / API

- **地区限制：未找到官方说明**。sand.ai 站有滑块人机验证（中国区可访问但需过验证），Higgsfield/seedance.tv/SandBase 均为全球站点，未在官方页面看到国家/地区白名单或封锁声明。
- **API：有，且不只一家**。官方 `magi-2`（需申请）；Higgsfield API（$0.08/s，文档需登录后在 Higgsfield API 区查看）；SandBase 三卡 Run API（`POST /v1/run` 提交、`GET /v1/run/{id}` 轮询）；seedance.tv 也提供 API 入口（第三方）。
- **权重：旗舰未开源**。据报道公开权重入口只有 2026-08 的 **MAGI-2-preview**（约 114B 总参/约 6B 激活），本次未直接核到 repo；480B 旗舰的开源版本官方称「后续发布」。评测只能用托管 API，不能本地复现旗舰（该条标「待核实」）。

### 1.5 评测可用性判断

- 优点：带声、30s 长镜、1080p、$0.08/s 是所有候选里最便宜的带声 1080p；提示词支持对白+音效描述，适合测「语音-画面同步」「环境音贴合」。
- 卡点：① 仅 1080p，没有低分辨率便宜档，60 条预算不能靠降分辨率压；② 单任务串行（网页），批量评测要走 API/企业并发；③ 官方站有验证码，自动化脚本要处理；④ 音频规格不透明，测「采样率/立体声」类指标时无法从公开文档确认，只能实测文件。

---

## 2. Seedance 2.0（字节跳动 / 火山方舟 ARK）

**一句话：原生有声（`generate_audio` 默认 true）、4–15s、最高 4K、方舟公开异步 API，价格按 token 计（5s 720p 约 ¥4.97）；但没有 seed 参数，同一 prompt 不可复现，且国内站开通有门槛（余额≥200 元或资源包）。**

### 2.1 能力与规格（官方文档实测）

| 项 | 结论 | 依据 |
|---|---|---|
| 是否原生音视频 | **是**。请求参数 `generate_audio`（boolean，**默认 true**），生成「有声视频」；参考输入可带音频轨，音色/音乐旋律/对白可被继承 | [视频生成 API 参数表](https://ark.volcengine.com/region:cn-beijing/docs/create-video-generation-task-api)、[Seedance 2.0 系列教程](https://docs.volcengine.com/docs/ark/seedance-2-0?lang=zh) |
| 时长 | **4–15 秒**（三个版本一致） | Seedance 2.0 系列教程「输出时长」 |
| 分辨率 | Seedance 2.0：480p / 720p / 1080p / 4K(10bit)；Fast / Mini：仅 480p / 720p | 同上 |
| 画幅 | 21:9、16:9、4:3、1:1、3:4、9:16 | 同上 |
| 输出格式 | mp4（API 另有 output_format：mp4/mov），24fps（API 返回 `framespersecond=24`） | API 文档 |
| 输入模态 | 文本 / 图片 / 视频（可带音轨）/ 音频；**音频参考 0–3 个**；不支持「文本+音频」和「纯音频」输入 | Seedance 2.0 系列教程 |
| 能力集 | 视频生成、视频编辑、视频延长、全模态参考、首尾帧、返回尾帧 | 同上 |
| **seed 是否可控** | **不可控**。2026-12 的公开 API 参数表只有 model/content/omni_reference_task_typenew/resolution/ratio/duration/generate_audio/watermark/output_format/return_last_frame/draft/callback_url/execution_expires_after/priority/safety_identifier/tools，**没有 seed 字段**。批量评测不要依赖「同 seed 复现」 | 视频生成 API 参数表（实测抓取） |
| Model ID | `doubao-seedance-2-0-260128`、`doubao-seedance-2-0-fast-260128`、`doubao-seedance-2-0-mini-260615`（方舟目录另见 2.5：`doubao-seedance-2-5-260628`，30s 叙事、更新） | Seedance 2.0 教程；`arkcli models search seedance` |
| Endpoint | `POST https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks`（异步任务；`GET .../tasks/{id}` 取结果） | API 文档 |

### 2.2 价格（官方定价页，元/M token 口径）

**计费公式**：视频价格 = token 单价 × token 用量；token 用量 ≈ (输入视频时长+输出视频时长) × 输出宽 × 输出高 × 帧率 / 1024（以 API 返回 `usage.completion_tokens` 为准）；**仅成功生成的视频计费**，审失败不收费。

| 模型 | 480p/720p（元/M token） | 1080p | 4K | 5s 16:9 单条估算（480p / 720p / 1080p / 4K） | 折合元/秒 |
|---|---|---|---|---|---|
| Seedance 2.0 | 46（含输入视频 28） | 51（31） | 26（16） | ¥2.31 / ¥4.97 / ¥12.39 / ¥25.27 | 0.46 / 0.99 / **2.48** / 5.05 |
| Seedance 2.0 Fast | 37（22） | 不支持 | 不支持 | ¥1.86 / ¥4.00 / — / — | 0.37 / **0.80** / — / — |
| Seedance 2.0 Mini | 23（14） | 不支持 | 不支持 | ¥1.16 / ¥2.48 / — / — | **0.23 / 0.50** / — / — |
| （参考）Seedance 2.5 | 70（42） | 77（46） | 31（19） | ¥3.36 / ¥7.56 / ¥18.71 / ¥30.13 | 0.67 / 1.51 / 3.74 / 6.03 |

> 口径：在线推理、输入不含视频、16:9、5 秒。含输入视频的单价更低（28/31/16），但 token 用量把输入时长也算进去。官方另有「最低 token 用量」下限（含输入视频时）。价格页：[模型价格 - 火山方舟](https://docs.volcengine.com/docs/ark/model-pricing?lang=zh)

### 2.3 公开 API / 开通条件 / 地区

- **公开 API：有**，方舟 ARK（国内站，cn-beijing）异步任务接口，API Key 鉴权；SDK `arkruntime`。Base URL：`https://ark.cn-beijing.volces.com/api/v3`。
- **开通门槛**：需账户余额 ≥ 200 元，或已购买 Seedance 2.0 系列资源包；否则无法开通该系列模型。另有肖像合规限制：**Seedance 2.0/2.5 系列不支持直接上传含真人人脸的参考图/视频**（可用预置虚拟人像、本账号模型产物、授权素材）。
- **限流**：非 4K：企业 600 RPM / 并发 10，个人 180 RPM / 并发 3；4K：企业 15 RPM / 并发 1，个人 15 RPM / 并发 1。
- **地区**：文档只有国内站（火山引擎）入口；未见官方对个人开发者的海外区域说明（字节海外版为 BytePlus ModelArk，本次未核到 Seedance 2.0 的海外 model id，标「未找到」）。
- **评测可用性**：带声 + 4–15s 覆盖 5–8s 需求 + 720p 便宜（¥0.99/s），最适合做「有声基线」；但 **无 seed**，需要多采样；开通要充值 200 元起。

---

## 3. MiniMax H3 / Hailuo 3

**一句话：规格最全（4–15s、768P/2K、原生同步立体声、参考音频≤3 段、音频输入免费），国内/国际双平台 API 都能用，2K 约 ¥0.80/s（$0.13/s）；而且 H3-Base 权重开放（社区许可，美/欧/英/韩除外），是 4 个头部模型里唯一「云端 + 本地都能跑」的。**

### 3.1 能力与规格（官方文档）

| 项 | 结论 | 依据 |
|---|---|---|
| 是否原生音视频 | **是**。H3-Base「联合生成 768p 视频与**同步立体声**音频」；API 参数 `generate_audio` 默认 `true`，可关闭得无声版 | [MiniMax H3 视频生成指南](https://platform.minimaxi.com/docs/guides/video-generation.md)、[H3 本地部署指南](https://platform.minimaxi.com/docs/guides/local-deploy-h3.md) |
| 时长 | **4–15 秒**（整数秒）；H3 / H3-Highspeed / H3-Lite = 4–15s，**H3-Max = 5–15s（不支持 4s）** | [V2 API 参数表](https://platform.minimaxi.com/docs/api-reference/video-generation-v2-create.md) |
| 分辨率 | H3：**768P / 2K**；Highspeed / Lite / Max：480P / 768P（均不支持 2K）。另有「视频再生成」把 H3 768P 升到 2K（¥0.30/s） | 视频生成指南、定价页 |
| 画幅 | adaptive、21:9、16:9、4:3、1:1、3:4、9:16 | V2 API |
| 参考音频 | **≤ 3 段**，单段 2–15s，总时长 ≤ 15s；参考图 ≤ 9 张、参考视频 ≤ 3 段（单段 2–15s）、混合输入总上限 12 个文件；音频输入**免费** | 视频生成指南、V2 API |
| 输入格式 | 音频 WAV/MP3（单文件 ≤ 15MB）；视频 H.264/H.265（内嵌音轨 AAC/MP3，≤50MB）；图片 JPG/PNG/WEBP/HEIC 等（≤30MB）；API 请求体 ≤64MB | 视频生成指南 |
| 生成方式 | 文生视频、图生视频（首/尾帧）、**全能参考生成**（图/视频/音频参考） | 视频生成指南 |
| 音频规格 | 官方只写「同步立体声」，**未公布采样率/码率**（第三方称 32kHz，未获官方确认，实测需自测） | 本地部署指南；第三方说法标「未证实」 |
| seed | API 文档**无 seed 参数**（同 Seedance，不可复现采样） | V2 API 参数表（实测无 seed 字段） |
| 限流 / 查询 | 官方文档未给出 RPM/并发上限；任务结果 7 天内可查；参考输入总时长 ≤15s；prompt ≤7000 字符 | 视频生成指南、V2 API |

### 3.2 调用入口

- **国内**：`platform.minimaxi.com`（文档站）→ 控制台按量购买；API Base `https://api.minimax.cn`，`POST /v2/video_generation`（V2，异步 task_id 轮询）。
- **国际**：`platform.minimax.io`，同一 V2 接口，USD 计价（见 3.3）。
- **模型名**：`MiniMax-H3`、`MiniMax-H3-Highspeed`、`MiniMax-H3-Lite`、`MiniMax-H3-Max`，用 `model` 字段切换。
- **自托管**：HuggingFace `MiniMaxAI/MiniMax-H3`（H3-Base FL2VA / Ref2VA），ComfyUI 0.30.0+ 原生模板，或用 SGLang（v0.5.17+，异步 `/v1/videos`）/ vLLM-Omni 部署；**不含** H3-Context-IR 与 2K 再生成能力。
- **消费端**：海螺（Hailuo）为 MiniMax 的 C 端产品名；官方 API 文档只用 "MiniMax-H3"，未直接核到 "Hailuo 3" 的官方命名页，标「待核实」。
- **第三方托管（仅作交叉核对）**：优云智算 CompShare 的 `compshare minimax` 也代理 H3（模型名 `MiniMax-H3` / `minimax-h3-lite*`），其 CLI 参数显示时长 4–30s、最高 4K、支持 `reference-audio` 列表与 `--mute-audio`；**与 MiniMax 官方 4–15s / 2K 口径不一致**，可能是其自有封装，评测与计价一律以官方文档为准。

### 3.3 价格（官方定价页，按输出秒计）

| 模型 | 分辨率 | 人民币（元/输出秒） | 美元（$/输出秒） |
|---|---|---|---|
| MiniMax-H3 | **2K** | **¥0.80** | **$0.13** |
| MiniMax-H3 | 768P | ¥0.50 | $0.08 |
| MiniMax-H3-Highspeed | 768P / 480P | ¥0.40 / ¥0.26 | $0.06 / $0.04 |
| MiniMax-H3-Lite | 768P / 480P | ¥0.26 / ¥0.16 | $0.04 / $0.025 |
| MiniMax-H3-Max（扩展） | 768P / 480P | ¥0.50（输入视频 ¥0.97）/ ¥0.33（¥0.37） | $0.08（输入 $0.143）/ $0.05 |
| 视频再生成（768P→2K） | — | ¥0.30/秒 | — |
| H3-Context-IR（提示词增强） | — | ¥5.8/M 输入 token、¥23/M 输出 token | — |

- 图片输入每次任务前 5 张免费（H3-Max 前 2 张），超出 ¥0.20/张（Lite/Max ¥0.13 或 ¥0.50 不等）；**音频输入免费**；输入视频按输入时长×所选输出分辨率单价计费。
- 价格页：[MiniMax 定价概览（CN）](https://platform.minimaxi.com/docs/pricing/overview)、[Pricing Overview（国际）](https://platform.minimax.io/docs/pricing/overview)

### 3.4 地区限制

- **API**：国内站（minimaxi.com / api.minimax.cn）与国际站（minimax.io / api.minimax.io）两套，各自定价与合规主体；未在定价/文档页看到对开发者所在国家的白名单限制。
- **开源权重**：MiniMax H3 Community License 明确规定 **美国、欧盟、英国、韩国为 Excluded Territories**（截至 2026-08-26 许可版本），需另行授权——本地跑 H3 前必须先看许可。
- **本地硬件**：官方 SGLang 参考配置 8×NVIDIA B200；上游报告权重约 **108 GB**，单卡峰显存 BF16 ≈ **83.6 GB**、FP8 ≈ **51.9 GB**（B300 实测），ComfyUI 可走 INT8/NVFP4 量化（最低显存官方未公布）。个人本地复现门槛很高（≥1×80GB 卡起步，推荐 8 卡）。

### 3.5 评测可用性

- 最适合做「主评测模型」：原生立体声 + 4–15s + 2K + 参考音频（官方主打音色/音乐/对白继承）+ 参考视频（动作/镜头可控）；API 文档全，中文场景表现需实测（官方未单独承诺中文）。
- 成本：2K 有声 ¥0.80/s，5s 一条 ¥4；768P ¥0.50/s，5s ¥2.5。比 Seedance 2.0 1080p（¥2.48/s）便宜，是「高质量 + 中等成本」的平衡点。
- 卡点：无 seed；2K 输出只有 H3 旗舰；音频规格不透明（立体声已确认，采样率未公布）；国内/国际站账号与计费相互独立。

---

## 4. Gemini Omni（Google，I/O 2026 发布）

**一句话：Omni 不是「视频生成模型」，而是「任意模态输入→视频（+原生音频）输出」的交互式模型：单次 3–15s、720p 默认/最高 4K（1080p/4K 为放大）、原生音频默认生成、支持对话式多轮编辑/续写（可到 30s）、最多 6 张参考图；Gemini API 付费层 GA（无免费额度），$0.07/秒 720p 是目前 4 家里最便宜的，Vertex AI 也有。**

### 4.1 能力与规格（Gemini API 官方文档实测）

| 项 | 结论 | 依据 |
|---|---|---|
| 定位 | 多模态统一模型：文本/图片/视频输入 → 同步视频 + **原生音频**；先做视频输出，后续扩图像/音频输出 | [Gemini Omni Flash 文档](https://aistudio.google.com/docs/omni)、[Gemini API 模型页](https://ai.google.dev/gemini-api/docs/models) |
| 单次时长 | **3–15 秒**（整秒可设，默认 10s）；首尾帧插值 3–10s；**续写**每次 +3–10s，总长上限 **30s** | Omni 文档「Control video duration」「Extension」 |
| 分辨率 | **360p / 720p（默认）/ 1080p（放大）/ 4K（放大）**；`response_format.resolution` | Omni 文档 |
| 是否带音频 | **是，默认生成音频**，且可用 prompt 描述音效/音乐/对白时间点；**当前 API 不支持音频输入/参考音频**（参考视频里的音频会被忽略） | Omni 文档「Prompting the audio」「Limitations」 |
| 编辑能力 | 对话式多轮编辑（`previous_interaction_id` 记住上下文）、替换/增删物体、局部重绘、风格转换；可编辑**上传视频**（≤15s，Files API） | Omni 文档 |
| 参考能力 | 参考图最多 **6 张**；参考视频：11–15s 输出支持 1 段、3–10s 输出支持 3 段（每段 ≤3s） | Omni 文档 |
| 画幅/帧率 | 文档给的是 resolution + duration；24fps（示例说明「每 0.5 秒 = 12 帧」） | Omni 文档示例 |
| 水印 | **所有输出带 SynthID 隐形水印**（可程序检测） | Omni 文档 |
| Model ID | **`gemini-omni-1.2-flash`**（当前 GA）；`gemini-omni-1.1-flash` 为上一代，**2026-12-03 起所有请求自动路由到 1.2 并按 1.2 计费** | Gemini API 模型页、定价页 |
| 接口 | **Interactions API**（不是文本模型的 generateContent）；异步/多轮；支持 Files API 上传视频编辑 | Omni 文档 |

### 4.2 Gemini API / Vertex 可用性与价格

| 渠道 | 可用性 | 价格（Standard，USD） |
|---|---|---|
| **Gemini API（AI Studio）** | **付费层 GA，无免费额度**（Free Tier: Not available） | 输入 $1.50/M tokens（text/image/video）；输出文本 $9.00/M；**视频输出 $12.00/M tokens**；按 5,792 tokens/秒（720p）折算 **≈$0.07/秒**：约 **$0.35/5s、$0.56/8s、$0.70/10s、$1.04/15s**；360p ≈$0.023/s；1080p≈$0.104/s；4K≈$0.209/s |
| （上一代）1.1 Flash | 4 周过渡期后自动路由 1.2 | 视频输出 $17.50/M → ≈$0.10/秒 |
| **Vertex AI** | 模型页已列 **Gemini Omni 1.2 Flash**（无 preview 标注，按 GA 对待；1.1 标「预览版」）；model id 记 `gemini-omni-1.2-flash` | 以 Vertex 定价页为准，本次未核到独立秒价（未找到）；通常与 Gemini API 同价 |

- 价格页：[Gemini Developer API Pricing](https://ai.google.dev/gemini-api/docs/pricing)
- 计费点：输出视频 token 按「每秒 5,792 tokens（720p）」计；**分辨率越高 token 越多**；`complete()` 结束会话才停止计费（交互式会话按轮累计）。

### 4.3 地区限制

- **生成**：Gemini API 按可用区域提供；未见 Omni 单独的生成区域白名单。
- **编辑/续写上传视频**：官方明确 **EEA（欧洲经济区）、瑞士、英国不可用**；对「模型自己生成的视频」做编辑/续写在所有可用区域支持。
- 内容安全过滤按地区不同；所有输出 SynthID 水印。
- 未见「需申请白名单」类门槛（付费层即可用）。

### 4.4 评测可用性

- **最便宜的有声候选**：720p 约 $0.07/s，5–8s 一条只需 $0.35–0.56，60 条 4 家横向评测里 Omni 的预算占比最小。
- 强在「编辑/续写/对话式控制」和「参考图一致性」，适合测「指令遵循式音效编辑」「多轮改片」这类 Seedance/MAGI 不擅长的维度。
- 卡点：① 1080p/4K 是**放大**不是原生，画质评测要按放大看待；② 无音频输入参考，不能测「音色克隆/参考音频」；③ Interactions API 与常见 chat API 不同，接 SDK 要改；④ 无免费额度，评测前要绑卡。

---

## 5. 小表：Veo 3.x / Sora 2 / Kling / Wan 3.0 / LTX-2

> 目的：给「4 个头部模型」找对照基线。口径只看官方定价/文档页；拿不到官方现价的写「未找到/待核实」，不拿第三方聚合站价格冒充官方价。

| 模型（版本） | 原生带音频？ | 时长/分辨率 | 官方价格（大致） | 可及性 | 来源 |
|---|---|---|---|---|---|
| **Veo 3.1**（Google） | **是**，「视频+音频生成」，同步语音/音效 | 720p / 1080p / 4K | **带音频 720p/1080p：$0.40/条；4K：$0.60/条**；不带音频 $0.20/条（4K $0.40） | Gemini API 的 Veo 3.1 Preview 已于 **2026-10-22 关停**；现走 Gemini Enterprise Agent Platform（Vertex 生态）GA | [Google Agent Platform 生成式 AI 价格页](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing) |
| **Veo 3.1 Fast / Lite** | 是（视频+音频档） | 720p / 1080p /（Fast 有 4K） | Fast 带声：720p $0.10、1080p $0.12、4K $0.30/条；Lite 带声：720p $0.05、1080p $0.08/条 | 同上 | 同上 |
| **Sora 2 / Sora 2 Pro**（OpenAI） | **是**（Sora 2 系列生成同步对白+音效；公开资料口径，待官方页核） | 4/8/12s；720p / 1080p（公开资料口径） | **未找到官方现价**（openai.com / platform.openai.com 对自动化访问返回 Cloudflare 403）。历史公开口径约 $0.10/s（sora-2 720p）、$0.30–0.50/s（pro），**标「待核实」** | OpenAI 平台，需组织验证/绑卡 | openai.com（被拦截，未能取证） |
| **Kling 3.0 / 3.0 Omni**（快手可灵） | **是**，官方称「Synchronized audio-video generation」 | 720p / 1080p / 4K；3.0 Omni 支持多元素参考 | **按 Unit 计**：带原生音频 0.9 Units/s@720p、1.2@1080p、3.0@4K；无音频 0.6/0.8/3.0。套餐 Unit 价 ≈ **$0.152–0.154** → 带声 720p≈**$0.14/s**、1080p≈**$0.18/s** | Kling 开发者平台（kling.ai/dev），预付套餐制 | [Kling 官方定价/用量页](https://kling.ai/dev/pricing) |
| **Kling 4.0 / 4.0 Flash**（当前旗舰） | 定价表未标 audio 档；只列 **Custom Voice 音频加购 0.05 Unit/次** → 4.0 默认是否带声**未核清** | 原生 4K/10bit HDR、原生 30s 生成 | 无输入视频：**1.0 Units/s@720p、1.5@1080p、3.5@4K**；Flash：0.6 Units/s@720p | 同上 | 同上 |
| **Wan 3.0（万相 3.0，百炼 `bl video`）** | **是**：请求参数 `audio` 默认 `true`，输出含音轨；开关声音**同价** | **最长 30s**（默认 5s；有视频输入时输入+输出≤30s；`-1` 为智能时长）、30fps、默认 1080P（480P/720P 可选） | `wan3.0-video`：**¥0.3/0.6/1.2 每秒**（480P/720P/1080P）；`wan3.0-video-prime`：¥0.45/0.9/1.8 | 阿里云百炼，`bl video generate --model wan3.0-video`；**seed 可控**（-1 或 0–2^31-1，官方说明同 seed 也不保证完全一致） | [百炼 Wan3.0 API 文档](https://docs.bailian.console.aliyun.com/zh/model-studio/wan3-video-generation-api-reference) + `bl model list` 实测 |
| **Wan2.6-T2V（百炼）** | **是**：输出 Video+Audio，参数 `audio` 默认 true | 2–15s（`duration`）、720P / 1080P | 720P：¥0.6/秒（Batch Chat 口径）、1080P：¥1/秒；`seed` 支持 | 百炼 `bl video generate --model wan2.6-t2v` | `bl model list --model wan2.6-t2v` 实测 |
| **LTX-2（Lightricks）** | **是**：官方称「首个 DiT 音视频基础模型」，同步音视频 | 720p / 1080p / 1440p / 4K（按 SKU） | **按秒**：ltx-2-3-fast $0.03/s@720p、$0.06/s@1080p；ltx-2-3-pro $0.04/$0.08；新档 ltx-2-5-fast $0.09/$0.13、ltx-2-5-pro $0.12/$0.17；audio-to-video（音频驱动）单独 SKU（pro 720p $0.06/s、1080p $0.10/s） | ltx.io 官方 API + 开源权重（见第 6 节） | [LTX 官方定价文档](https://docs.ltx.io/pricing) |

**一句话结论**：这 5 家**全部原生带音频**（Sora 2 的音频能力属公开常识但官方价未能取证）；价格上 LTX-2 最便宜（$0.03/s 起）、Veo 3.1 按条计价（$0.40/条带声；若单条按 8s 计，折合约 $0.05/s）、Kling 3.0 带声 ≈$0.14–0.18/s、Wan 3.0 720P ¥0.6/s（≈$0.085/s）最接近国内成本结构，Sora 2 待核。

---

## 6. 开源可本地跑：谁是「视频+同步音频」联合生成

**关键区分**：只有「一次前向同时出视频和同步音频」才算联合生成（joint AV generation），可以直接测音画同步；video→audio（V2A/Foley）是「先有视频再配音」，同步性是事后对齐，不能等同于原生联合生成；audio→video（S2V/音频驱动）是「给定音频生成对口型/动作」，方向相反。

### 6.1 真正「视频+同步音频」联合生成（可本地跑）

| 模型 | 规模/规格 | 权重 / 显存 | License | Repo / 权重 |
|---|---|---|---|---|
| **Ovi**（Character.AI） | 5B 音频分支；T2AV/I2AV；**5s/10s，960×960（或 720×720），24fps**；Apache-2.0 | 主 checkpoint 走下载脚本；**fp8 量化约需 24GB 显存**；另有 5s 720p / 5s 960p / 10s 960p 三档权重 | **Apache-2.0** | [github.com/character-ai/Ovi](https://github.com/character-ai/Ovi) |
| **JavisDiT++**（JavisVerse，ICLR 2026） | **2.1B**（底座 Wan2.1-T2V-1.3B）；**240P–480P、2–5s**；TA-RoPE 音画 token 对齐 + AV-DPO | 权重 HF `JavisVerse/JavisDiT-v1.0-jav`（另需 Wan2.1-1.3B VAE 与 audioldm2）；显存未官方公布（2.1B 级别，单卡 24GB 可试） | Repo **Apache-2.0**（权重许可以 HF 卡为准） | [github.com/JavisVerse/JavisDiT](https://github.com/JavisVerse/JavisDiT) |
| **LTX-2 / LTX-2.5**（Lightricks） | 官方称「**首个 DiT 音视频基础模型**」：同步音频+视频、多性能档、HDR/EXR；含 T2V、I2V、**A2Vid（音频→视频）**、Retake/Extend 等 pipeline | 代码仓 Apache-2.0；模型权重单独许可（LTX-2.3 → LTX-2 Community License；LTX-2.5 → LTX-2.x Community License）；需下载 video VAE + **audio VAE** + text projection；显存未给最低值（官方提示 DFR/高质量档更吃显存） | 代码 Apache-2.0；**权重非 Apache**（LTX-2 Community License） | [github.com/Lightricks/LTX-2](https://github.com/Lightricks/LTX-2)、权重 [HF Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) |
| **MiniMax H3-Base**（MiniMax） | **768P + 同步立体声**联合生成；开放 FL2VA、Ref2VA；4–15s（与云 API 同规格） | 权重约 **108GB**；单卡峰显存 BF16≈83.6GB / FP8≈51.9GB；官方 SGLang 参考配置 **8×B200**；ComfyUI 有 INT8/NVFP4 量化 | **MiniMax H3 Community License**（美/欧/英/韩为 Excluded Territories） | [HF MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)、[部署指南](https://platform.minimaxi.com/docs/guides/local-deploy-h3.md) |
| **UniAVGen**（MCG-NJU，CVPR 2026） | 非对称跨模态交互的统一音视频生成（arXiv 2511.03334） | **代码/权重未开放**：仓库 `MCG-NJU/UniAVGen` README 404，只有项目页 | 未标注 | [项目页 mcg-nju.github.io/UniAVGen](https://mcg-nju.github.io/UniAVGen/)（仓库存在但无内容，标「未开放」） |
| **MAGI-2-preview**（Sand AI） | 据报道 2026-08 研究预览权重（约 114B 总参/6B 激活）；480B 旗舰未开源 | 本次未直接核到官方 repo/权重入口（官方站有验证码、HF 直连被拦） | 待核实 | 官方发布页 sand.ai（标「待核实」） |

### 6.2 只能算「后配音 / 音频驱动」的基线（不要当联合生成）

| 模型 | 类型 | 规格/权重 | License | Repo |
|---|---|---|---|---|
| **MMAudio**（CVPR 2025） | video→audio（V2A，给视频配 Foley/音效） | 有 small/large 两档权重（16k/44k 采样口径，large 约 1.1B）；显存未官方公布 | **MIT** | [github.com/hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio) |
| **HunyuanVideo-Foley**（腾讯） | video→audio（Foley 音效生成） | 权重 HF `tencent/HunyuanVideo-Foley`；模型规模/显存本次未核（HF 直连被拦） | **Tencent Hunyuan Community License**（仓库 license 为 NOASSERTION，以 HF LICENSE 为准） | [github.com/Tencent-Hunyuan/HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) |
| **ThinkSound**（阿里/NeurIPS 2025） | video→audio（CoT 分步推理生成/编辑音效） | 仓库已迁至 `QwenAudio/ThinkSound`；权重以 repo 指向的 HF 入口为准（本次未核文件） | **仓库未标注 license**（原 `FunAudioLLM/ThinkSound` 无 license 文件）→ 商用前必须确认 | [github.com/QwenAudio/ThinkSound](https://github.com/QwenAudio/ThinkSound)（原 FunAudioLLM 路径已迁移） |
| **Wan2.2-S2V-14B**（阿里） | **audio→video**（语音驱动数字人，给定音频生成对口型视频；不是生成音频） | 14B；480P/720P；权重 HF `Wan-AI/Wan2.2-S2V-14B` | Apache-2.0（Wan2.2 仓库） | [github.com/Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) |
| **Wan2.2-Foley** | **未找到官方同名模型** | GitHub 仓库搜索无同名 repo；Wan 官方 2.2 音频方向是 S2V（音频驱动）而非「Foley 音效联合生成」。若该名字来自社区/内部命名，需补 repo 才能评估 | — | **未找到（待核实）** |

**结论**：本地可复现的「视频+同步音频」联合生成只有 4 条现实路径——**Ovi（最轻，24GB fp8 级）**、**JavisDiT++（2.1B，低分辨率短片段，做控制变量实验最便宜）**、**LTX-2（能力最全、有官方 API 与权重，但权重不是 Apache）**、**MiniMax H3-Base（质量最接近云端旗舰，但要 8×B200/50GB+ 级显存且许可排除美欧英韩）**。MMAudio/HunyuanVideo-Foley/ThinkSound 只能做「配音基线」，不能用来证明模型原生音画同步能力；Wan2.2-S2V 方向相反。

---

## 7. 成本估算：4 模型 × 60 条 5–8s 有声视频

### 7.1 假设

- 每家 **60 条**，时长按 5–8s 区间取 **均值 6.5s**（并给出 5s / 8s 上下界）。
- 全部**开音频**；画质取「评测主档」：MAGI-2 只有 1080p；Seedance 2.0 = 720p；MiniMax H3 = 768P；Gemini Omni = 720p。另给「高档」：Seedance 1080p、MiniMax 2K、Omni 1080p（MAGI 无更高档）。
- 汇率假设 **1 USD ≈ 7.1 CNY**（仅用于合计，实际以付款日为准；不做税费/VAT 计算）。
- 生成参数：整数秒、16:9、有声、无参考视频；失败条不计费（Seedance 只对成功视频计费）。

### 7.2 计算式（单家 60 条）

| 模型 | 单价（主档） | 计算式 | 5s | 6.5s | 8s |
|---|---|---|---|---|---|
| MAGI-2 | $0.08/秒（1080p，唯一档） | 60 × 时长 × 0.08 | $24.0 | **$31.2** | $38.4 |
| Seedance 2.0 | ¥0.99/秒（720p） | 60 × 时长 × 0.99 | ¥297.0 | **¥386.1** | ¥475.2 |
| MiniMax H3 | ¥0.50/秒（768P） | 60 × 时长 × 0.50 | ¥150.0 | **¥195.0** | ¥240.0 |
| Gemini Omni | $0.07/秒（720p） | 60 × 时长 × 0.07 | $21.0 | **$27.3** | $33.6 |

**主档合计（6.5s，240 条）**：外币 $31.2 + $27.3 = **$58.5 ≈ ¥415**；人民币 ¥386.1 + ¥195 = **¥581.1**；**总计 ≈ ¥996（约 $140）**。

| 档位 | 5s 四家合计 | 6.5s 四家合计 | 8s 四家合计 |
|---|---|---|---|
| **主档**（上面的组合） | ≈¥766（$45 + ¥447） | **≈¥996（$58.5 + ¥581）** | ≈¥1226（$72 + ¥715） |
| **高档**（Seedance 1080p、MiniMax 2K、Omni 1080p；MAGI 不变） | ≈¥1376（$55.2 + ¥984） | **≈¥1789（$71.8 + ¥1279）** | ≈¥2202（$88.3 + ¥1574） |
| 更低成本替代 | — | Seedance Fast 720p ¥0.80/s + MiniMax 480P ¥0.26/s + Omni 360p $0.023/s + MAGI 6.5s → 60×6.5×(0.80+0.26)=¥413.4；60×6.5×0.023=$9.0 + MAGI $31.2 = $40.2≈¥285 → **≈¥699（$98）** | — |

### 7.3 说明

- 单条成本（6.5s 主档）：MAGI-2 **$0.52**；Seedance 2.0 **¥6.44**；MiniMax H3 **¥3.25**；Gemini Omni **$0.46（≈¥3.24）**。MAGI/Omni 单价最低，Seedance 1080p 最高（¥16.1/条）。
- **Seedance 的 token 计价**：上表是官方「5s 16:9、输入不含视频」示例价的线性外推（每秒单价不变）；实际 8s 的 token 用量按官方公式 `(输入时长+输出时长)×宽×高×fps/1024` 增长，且 1080p/4K 有「最低 token 用量」下限，**可能高于线性外推**，下单前用官方价格计算器复核。
- **MiniMax**：输入图片前 5 张免费、音频输入免费；若用参考图/参考视频，成本另加（视频输入按输入时长同单价计）。
- **Gemini Omni**：无免费额度；高分辨率（1080p/4K）是放大，token 用量上升（1080p $0.104/s、4K $0.209/s），若评测只看 720p 则成本最低。
- **MAGI-2**：官方 sand.ai 目前**暂不支持充值**（需申请/企业接入），Higgsfield API $0.08/s 可立即走；Higgsfield 网页积分口径约贵 1.5 倍（$1.23/10s）。
- **未计入**：重试/废片（按 10–20% 预留）、参考图/视频输入、税费、API 最低充值门槛（Seedance 需余额≥200 元）。
- **可压缩空间**：Seedance 官方有「离线推理 flex」档（约在线价 5 折，本次未核具体视频价）；MiniMax/Gemini 无批量折扣公开口径；MAGI 无折扣。

**结论**：240 条 5–8s 有声视频，**主档约 ¥1,000（$140），高档约 ¥1,800（$250）**；若只做 720p/768P 横向对比，预算 **¥1,000 以内可完成四家各 60 条**，其中 Seedance 占约 39%、MiniMax 20%、MAGI(USD) 22%、Omni 19%。

---

## 8. 采样建议

### 8.1 每条模型 60 条怎么分

按「**10 个音频场景 × 6 次**」设计，场景要覆盖「音画同步」的可判定维度：

| # | 场景 | 测什么 | 示例 prompt 要素 |
|---|---|---|---|
| 1 | 中文单人独白 | 唇形/语音同步、可懂度 | 人物近景说话，引号写台词 |
| 2 | 双人对话/抢话 | 说话人切换与口型 | 两人交替说话，标明谁先说 |
| 3 | 环境音 | 底噪/空间感/画外声 | 雨夜街道、海浪、森林鸟鸣 |
| 4 | 动作拟音（Foley） | 音效与动作帧对齐 | 脚步、开门、玻璃碎、打字 |
| 5 | 音乐（乐器/节奏） | 音乐性与卡点 | 钢琴独奏、鼓点、节拍与剪辑点 |
| 6 | 歌唱/哼唱 | 语音-音乐混合 | 角色哼歌、清唱一句 |
| 7 | 纯氛围无人声 | 是否乱加对白（幻听） | 空镜、风景、机器运转 |
| 8 | 情绪语音 | 语气/音量/韵律 | 笑、哭、喊叫、耳语 |
| 9 | 旁白/画外音 | 声源方位与画面关系 | 纪录片旁白、广播声 |
| 10 | 反直觉陷阱 | 是否「看画面瞎配音」 | 画面安静但 prompt 要求爆炸声（或反之） |

- 每条 prompt 内显式给「Audio: …」描述（Ovi/Seedance/MiniMax/MAGI/Omni 都吃文本音频描述；**Omni 不支持音频输入参考**，只能 prompt 描述）。
- 每个场景 6 次 = 3 个 prompt 变体 × 2 次重复（无 seed 的模型靠重复看方差；有 seed 的模型固定 seed 跑 2 次验证一致性）。

### 8.2 参数口径（跨模型可比）

| 参数 | 建议 | 理由 |
|---|---|---|
| 时长 | **5s 为主（每家都支持）+ 8s 子集（约 1/3）** | Seedance 4–15、MiniMax 4–15、MAGI 4–30、Omni 3–15；5s 是四家公共可用最短档，成本最低 |
| 分辨率 | 主档 **720p / 768P**；每模型另做 **8–10 条 1080p/2K golden subset** | 成本差 2–3 倍；画质结论只看 golden subset |
| 有声 | 全部 `audio=on`（Seedance `generate_audio`、MiniMax `generate_audio`、MAGI Sound toggle、Omni 默认） | 评测目标是有声视频 |
| 参考输入 | 首轮**全部不用**参考图/视频/音频 | 控制变量；参考能力单开实验 |
| seed | 无 seed 的模型：每条 prompt 跑 2–3 次；有 seed 的（Wan3.0/Kling）固定 seed 另做一致性实验 | Seedance 2.0/MiniMax H3/MAGI-2/Gemini Omni 公开 API 均无 seed 参数 |
| 画幅 | 统一 16:9 | 四家都支持 |

### 8.3 执行与记录

1. **先打样**：每家先跑 2 条（5s、720p、有声）验证「提交→轮询→下载→ffprobe」链路和实际扣费，再放量。
2. **并发**：Seedance 个人账号并发 3（4K 仅 1）；MAGI 网页串行（走 Higgsfield API 或 SandBase 提并发）；MiniMax/Omni 未核限流，先按 2 并发保守跑。
3. **落盘元数据**：request id、model id、duration、resolution、audio 开关、seed（若有）、生成时间、**实扣费用**、失败原因。
4. **音视频流检测**：每份成片跑 `ffprobe` 记录容器/编码/帧率/**音频采样率/声道/码率/时长**——官方未公布音频规格的模型（MAGI-2、Seedance、Omni）只能靠实测，别把「有音轨」当成「原生立体声」。
5. **去标识**：统一重命名、关闭平台可见水印（Gemini 的 SynthID 不可见、无需处理；其他平台 `watermark=false`），再进盲评。
6. **预留重试预算**：按 10–20% 预留（审核失败、超时、音画不同步的废片）。
7. **时间线**：四家可并行提交；单条端到端约 1–5 分钟，240 条约 2–4 小时可跑完（不含排队）。

---

## 9. 风险与不确定项

1. **版本与价格月更**：Seedance 已迭代到 2.5（30s），Veo 3.1 Preview 已于 2026-10-22 关停，Gemini Omni 1.1 于 2026-12-03 起自动路由 1.2；本报告价格以 2026-12-04 官方页为准，**有效期建议按 30 天看待**。
2. **官方取证受限（已在文中标注）**：OpenAI 官网对自动化访问返回 Cloudflare 403（Sora 2 价格未取得官方现价）；sand.ai 有滑块验证（官方页数字以 SandBase 同日复核记录为准）；HuggingFace API 从本机直连被拦（LTX-2/MiniMax H3/JavisDiT 的权重文件大小未能逐个复核）。
3. **不可复现**：Seedance 2.0、MiniMax H3、MAGI-2、Gemini Omni 的公开 API **均无 seed 参数**；Wan3.0 虽有 seed，官方也说明「同 seed 不保证完全一致」。单条 sample 不能判定模型优劣，必须多次采样看分布。
4. **音频规格不透明**：官方未公布采样率/声道/码率的模型（MAGI-2、Seedance 2.0、Gemini Omni）不能从文档断言「立体声/48kHz」；只有 MiniMax 明确写「同步立体声」。评测前用 `ffprobe` 实测，报告里区分「模型生成」与「容器参数」。
5. **地区与合规**：MiniMax H3 开源权重许可把**美/欧/英/韩**列为 Excluded Territories；Gemini Omni 的「编辑/续写上传视频」在 **EEA、瑞士、英国**不可用；Seedance 2.0/2.5 **不允许直接上传含真人人脸的参考图/视频**（需虚拟人像/授权素材）；Kling/Wan 各有内容审核规则。
6. **计费陷阱**：Seedance 1080p 有「最低 token 用量」下限（含输入视频时可能比线性估算贵）；MiniMax 输入视频按「输入时长 × 输出分辨率单价」计费；Gemini Omni 交互会话不 `complete()` 会持续计费；MAGI-2 官方 sand.ai **暂不支持充值**（企业接入/合作平台）。
7. **第三方平台风险**：seedance.tv 明确声明与 Sand AI/Higgsfield/ByteDance 无关，属聚合站；Higgsfield 网页积分价约为其 API 价 1.5 倍。评测/商用优先官方或官方首发合作方。
8. **并发与限流**：Seedance 个人 3 并发（4K 1）；MAGI 网页 1 任务串行；MiniMax/Gemini 具体 RPM 未在本次取证范围，放量前先小批压测，避免被限流拖长周期。
9. **水印与内容审核**：Gemini Omni 全量 SynthID 隐形水印（不可去除）；其他平台注意 `watermark` 参数默认值；审核策略差异会带来「同 prompt 有的平台直接拒」的偏差，分析时要记录失败率。
10. **分辨率口径差异**：Omni 的 1080p/4K 是**放大**；MAGI-2 只有 1080p；Seedance 2.0 的 4K 是原生 10bit；MiniMax 2K 为主力档。做画质横评时必须声明「原生 vs 放大」，否则结论会偏。
11. **汇率与税**：成本估算按 1 USD≈7.1 CNY 粗算，未含 VAT/发票/跨境支付手续费；人民币/美元两套平台（MiniMax、Kling）要分别充值。

---

## 摘要（约 300 字）

截至 2026-12-04，四个头部音视频模型都已有公开 API、都原生带音频，做评测没有「拿不到」的硬卡点。MAGI-2 最便宜、最长（4–30s、1080p、$0.08/s），但只有 1080p 且官方暂不支持充值，可走 Higgsfield/SandBase；Seedance 2.0 最成熟（4–15s、最高 4K、`generate_audio` 默认开、¥0.99/s@720p），但无 seed、开通需 200 元余额；MiniMax H3 规格最全（4–15s、768P/2K、同步立体声、参考音频≤3 段、¥0.50/s@768P），国内国际双站，且 H3-Base 开源权重可本地跑（许可排除美欧英韩）；Gemini Omni 最便宜（$0.07/s@720p）且强在对话式编辑与续写，但无音频输入、1080p/4K 为放大。四家 240 条 5–8s 有声视频主档预算约 ¥1,000、高档约 ¥1,800。最大不确定性是复现性（四家均无 seed，只能多次采样）与音频规格不透明（须 ffprobe 实测），叠加版本月更，价格结论建议按 30 天有效期使用。开源侧真正「视频+同步音频」联合生成只有 Ovi、JavisDiT++、LTX-2、MiniMax H3-Base 四条现实路径；MMAudio、HunyuanVideo-Foley、ThinkSound 属后配音 V2A，Wan2.2-Foley 未找到官方模型。
