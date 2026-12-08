# AVQC · Agent 接管入口（README2）

> 最后更新：**2026-12-08**。本文件是 `av-bench/` 工作区的单一接管入口；`README.md` 是产品说明书，这一份只讲**现在到哪了、东西在哪、下一步是什么**。上一级工作区的求职主线见 [`../README.md`](../README.md)。

## 0. 这是什么

`av-bench/` = **AVQC**：音视频生成的「音频质量 + 音视频联动」测量库 + benchmark。定位是评测基础设施（可解释、带校准、CPU 可跑），不是又一个视觉排行榜。背景、竞争点、MVP 计划见 [`docs/proposal-v0.md`](docs/proposal-v0.md)。

**一句话状态：工具 v0.1 完成（213 单测）；4 条 MAGI-2 样片已审计；benchmark 协议已写；模型榜单未开跑（等账号/人评）。**

## 1. 当前状态

| 模块 | 状态 | 入口 |
|---|---|---|
| 测量库 `avqc` | v0.1：响度/TP、带宽、立体声、相位、断音、频谱纹理、同步（带置信度） | [`avqc/`](avqc/) · [`README.md`](README.md) |
| 测试 | **213 passed**（合成信号验证数学正确性） | [`tests/`](tests/) |
| 合成校准集 | 7 类已知缺陷 clip + `labels.json`，全部命中 | [`scripts/make_demo_media.py`](scripts/make_demo_media.py) |
| MAGI-2 审计 | 4 条样片：规格/频谱/指标/协议修改 | [`docs/magi2-sample-audit.md`](docs/magi2-sample-audit.md) |
| VAE 往返横评 | H3 AudioVAE vs SAO 1.0，统一 32 kHz 口径，n=10 | [`docs/roundtrip-h3-vs-sao-2026-12-08.md`](docs/roundtrip-h3-vs-sao-2026-12-08.md) |
| Latent 几何交接 | H3 / SAO / **SA3** 三家：L2 范数 / PR / κ(Σ) / 特征谱 / top-k 方差 + 各向同性采样参照，带与研究员实现的 cross_check | [`docs/latent-stats-2026-12-08.json`](docs/latent-stats-2026-12-08.json) · [说明](docs/latent-stats-2026-12-08.md) |
| 立体声/相位（分频段） | ILD / IPD / 中侧 SNR / ITD，按 duplex 分组；低相干带 IPD 显式 n/a；`stereo_decorrelated` 抓塌陷（H3 9/10、SAO 0/10、SA3 1/10）；pair 路径出 `score_audio_pair` | [`docs/stereo-itd-ild-2026-12-08.md`](docs/stereo-itd-ild-2026-12-08.md) |
| 混元 DAC-VAE 往返 | 48k 档第 5 家：单声道 VAE（io=1）、实测 128d×50 Hz（hop 960）、交付为双单声道；逐声道诊断触发脱钩 8/10 | [`docs/hunyuan-foley-vae-2026-12-08.md`](docs/hunyuan-foley-vae-2026-12-08.md) |
| 带宽相对化（v0.3） | pair 路径改 `bandwidth_pair`（相对参考 + 严重度下限）；恒等性与「不比参考宽松」40/40 通过 | methodology §7.8 · [`docs/full-metrics-2026-12-08.md`](docs/full-metrics-2026-12-08.md) |
| 立体声两模式 | 脱钩 vs 收窄：gap 被内容混淆（−0.736），side 能量比无混淆（0.040）；候选阈值 −1 dB，**未加 flag**，报 Chief 决策 | [`docs/stereo-narrowing-analysis-2026-12-08.md`](docs/stereo-narrowing-analysis-2026-12-08.md) |
| Encodec 48k 往返 | 48 kHz 档冒烟 + 非生成 codec 基线；联合编码、flag 不触发（对照组）；side SNR 降 5.7 dB 是另一种缺陷 | [`docs/encodec48k-2026-12-08.md`](docs/encodec48k-2026-12-08.md) |
| VAE 候选核查 | 零下载：MAGI-2 音频 VAE = SAO 1.0；Wan/Step 不可行；混元 DAC-VAE 可做（1.49 GB）；探针只读 header | [`docs/vae-candidates-2026-12-08.md`](docs/vae-candidates-2026-12-08.md) |
| 完整指标（重建音频） | H3@32k / SAO@44.1k / SA3@44.1k 分开口径，score_audio + 响度/带宽/立体声/相位/伪影；SA3 codec 从合并 checkpoint 抽出 | [`docs/full-metrics-2026-12-08.md`](docs/full-metrics-2026-12-08.md) |
| Demo 产物评测 | 9 条公开 demo，产品级 n/max/min/median | [`docs/demo-eval-2026-12-08.md`](docs/demo-eval-2026-12-08.md) |
| 前序工作核实 | 4 份带 URL 材料 | [`research/`](research/) |
| Benchmark 协议 | 60 prompts × 6 系统 × 4 层指标 + 5 天计划 | [`docs/proposal-v0.md`](docs/proposal-v0.md) |
| 指标定义/失效条件 | 每个指标的定义、阈值、失效场景 | [`docs/methodology.md`](docs/methodology.md) |
| Agent skill | 草稿，未发布 | [`skill/SKILL.md`](skill/SKILL.md) |
| 模型榜单 | **未开始** | — |

最近一轮结论（细节见审计报告）：

- 4 条 MAGI-2 demo 都是 **AAC 128 kbps / 44.1 kHz / stereo**，15.1–16.2 kHz 硬崖 = **容器天花板，不是模型带宽**（带宽维度必须 codec-aware）。
- 立体声**近双单声道 2/4**（ICC 0.988–0.999，side/mid −16~−33 dB）。
- 音画同步 **4/4 低置信度**：onset×运动法不适用于音乐/环境声；offset 必须带 confidence。
- 16.9 s 那条的高频「垫底」经人耳确认是**风格性 HF bed（偏塑料），不是杂音**；归为 `texture_class: modulated_hf_bed` 信息项，不进 flags、不计分。
- screening score 94 / 100 / 100 / 94（分诊分数，不是 MOS/Ranking 依据）。

## 2. 3 分钟验证

```bash
cd av-bench
.venv/bin/python -m pytest -q                      # 213 passed
.venv/bin/python scripts/make_demo_media.py --out examples/sample
.venv/bin/avqc scan --input examples/sample --out report
.venv/bin/avqc scan --input examples/magi2 --out report-magi2
open report-magi2/index.html
```

环境：`.venv` 已建好（system Python 3.9；numpy/scipy/torch 2.8/matplotlib）；默认**原生采样率**、不重采样；`--backend torch --device mps|cuda` 可加速大 batch；`.venv` 与生成物均已 gitignore。

## 3. Section 地图

| 路径 | 做什么 |
|---|---|
| [`avqc/`](avqc/) | 可安装测量库：`io`/`backend`/`metrics/`/`pipeline`/`report`/`cli` |
| [`avqc/metrics/`](avqc/metrics/) | 六个指标模块（每个文件顶部写了定义与失效条件） |
| [`tests/`](tests/) | 单测；改指标必须先跑这个 |
| [`docs/`](docs/) | 方案（proposal）、方法论、审计报告、图（[`docs/figs/`](docs/figs/)） |
| [`research/`](research/) | VABench/PRISM/AV-Phys、音频指标、同步/空间、模型可及性四份核实材料 |
| [`scripts/`](scripts/) | demo 生成、取证图、频谱对比（dev-only） |
| [`skill/`](skill/) | agent skill：安装后给 agent 一套 token-free 的声学测量 |
| [`examples/sample/`](examples/sample/) | 合成测试 clip（可重建） |
| [`examples/magi2/`](examples/magi2/) | 4 条 MAGI-2 demo（仅本地审计，不随仓库分发） |
| `report*/`、`reports/` | 生成的 JSON/HTML/CSV 与取证图（gitignore） |

## 4. 待办 / 需要人拍板

1. **账号与预算**：Seedance（ARK SSO 过期需 `arkcli auth login volc-sso` + 余额 ≥¥200）、MAGI-2（SandBase/Higgsfield）、MiniMax H3（`COMPSHARE_MINIMAX_API_KEY` 未设）、Gemini Omni（Key 未设）。
2. **人评**：3–5 位音频/音乐背景评审 × 2 h 盲评（用户说「等我找人」）。
3. **60 prompts**：6 类 × 10 + 12 anti/negative，schema 已在 proposal，尚未写。
4. **DeSync / SyncNet** 接入 T1（未做）。
5. **skill 发布**（未做）。
6. **5 天时间盒**是否执行（D5 发 v0.1 → 第 6 天投递），未确认。

## 5. 红线与已知坑

- 不碰前雇主资产（代码/数据/权重/内部指标）；生成媒体不重分发（`examples/magi2/` 只本地用）。
- AAC 128k 的 15–16 kHz 硬崖不是模型缺陷；带宽必须先读 codec/bitrate。
- 同步 offset 必须带 confidence；低置信度只报 `sync_low_confidence`。
- `spectral_banding` 是 texture descriptor，不是 defect；「塑料感/自然度」走人评或 MLLM。
- git：根工作区有多处未提交求职材料，`av-bench/` 整体 untracked；**不要 `git add -A`**，提交只限定 `av-bench/`。
- 任何不可逆动作（花钱调 API、公开仓库、删文件、改 git 历史）先问用户。

## 6. 接管清单

1. 读完本页 → 2. 跑 §2 命令 → 3. 读 [`docs/proposal-v0.md`](docs/proposal-v0.md)（背景/竞争点/MVP）→ 4. 读 [`docs/methodology.md`](docs/methodology.md) 与 [`docs/magi2-sample-audit.md`](docs/magi2-sample-audit.md)（知道哪些指标会骗人）→ 5. 从 §4 挑一件能推进的事，先向用户确认再动手。
