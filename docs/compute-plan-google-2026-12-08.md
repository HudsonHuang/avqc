# 算力方案：Google 账号能给什么，VAE 能在哪跑

> 2026-12-08 · 研究员 · 对应 `eval-landscape-v0.1.md` §2 的 24GB 可行性判定
> 只做查证与规划：**没有开 Colab 会话、没有下权重、没有调 API。**

---

## 0 三条结论

1. **Google One（AI Premium）本身不含 GPU**。它现在叫 **Google AI Pro**，卖的是 Gemini + 每月 **200 个 Colab 计算单元**（第三方实测口径），**不是一张卡**。用户说的「一张 24GB 的卡」如果存在，只能是 **Colab 的 L4（24GB）**，靠计算单元换，**不保证拿到**。
2. **只有 Colab Pro+ 和 Google AI Ultra 有「关掉浏览器继续跑」**（后台执行，最多 24h）。Pro 和 AI Pro 一旦关页面，运行会停——这是长作业最大的坑。
3. **24GB 够评所有纯音频 VAE**（H3 151M、SAO VAE、Step tokenizer、SA3 Medium 都能进 L4），**但不够跑 MAGI-2 Preview 全模型**（参考实现要 8×H100；单卡低内存移植版也要 32GB 卡、22GiB 峰值）。所以「能不能拿到权重」不影响 VAE 重建这条路。

---

## 1 Google 侧到底有什么（2026-12 口径）

| 档位 | 价格（US） | 计算单元/月 | 能选的 GPU | 会话/后台 |
|---|---|---|---|---|
| 免费 | $0 | 无定额（不公布） | T4 16GB（有配额时） | 单次最长 12h；关页面即停 |
| **Colab Pro** | $9.99 | 100 | T4 16GB、**L4 24GB**、A100 40GB | 无官方时长；关页面即停；GPU 不保证 |
| **Colab Pro+** | $49.99 | 600 | A100 80GB、H100、G4（RTX PRO 6000 96GB） | **后台执行最长 24h**；优先分配 |
| **Google AI Pro**（原 Google One AI Premium） | $19.99 | **200** | 与 Colab 档位相同（T4/L4/A100） | **无后台执行**；单元加到同一余额 |
| Google AI Ultra | 更高 | 1,000 / 2,000 | 含 **Premium GPU** | **有后台执行** |
| Colab Enterprise | GCP 按小时 | 不用单元 | 任意 | 可调度，但按 GCP 价 |

单位换算（第三方实测，2026 年 3/7 月）：100 单元 ≈ T4 80–90h、**L4 约 60h**、A100-40 约 18h、A100-80 约 13–15h；H100/G4 仅 Pro+。

> 结论落到用户账号上：**「Google One Plus + 一张 24GB 卡」= AI Pro 的 200 单元 + 偶发可用的 Colab L4 24GB**。够跑本轮的 VAE 评测，但要接受「没后台执行、GPU 不保证、单元用完回免费档」三条限制。

## 2 能在哪跑什么（VAE 逐个对照）

估算口径：权重按 fp32/bf16 折算，显存峰值按「权重 + 激活余量 ×2」粗估；**标「估」的都还没在 GPU 上实测**。

| VAE | 参数量 | 权重体积 | 显存估算 | IO 规格 | T4 16GB | **L4 24GB** | A100 40/80GB |
|---|---|---|---|---|---|---|---|
| MiniMax H3 AudioVAE | **151.3 M**（实测） | 605 MB fp32 | **< 2 GB**（CPU 已验证） | 32 kHz 立体声、40 Hz latent、逐声道 | ✅ | ✅ | ✅ |
| Stable Audio 3.0 Medium | 1.4 B（全家） | 9.22 GB（单文件含 VAE+DiT） | 8–12 GB（估，整模型推理） | 44.1 kHz 立体声、最长 6:20 | ⚠️ 紧 | ✅ | ✅ |
| Stable Audio Open 1.0 VAE（= MAGI-2 用的那个） | 未单独公布 | 含在 4.85 GB 全量里 | 1–3 GB（估） | 44.1 kHz 立体声、≤47 s | ✅ | ✅ | ✅ |
| Step-Audio 2 audio tokenizer | ~0.5 GB ONNX | 523 MB | < 2 GB（CPU 可跑） | 语义 16.7 Hz/1024 + 声学 25 Hz/4096，双码本 | ✅ | ✅ | ✅ |
| MAGI-2 Preview 音频分支 | = SAO VAE | 同上 | 1–3 GB | 44.1 kHz 立体声 | ✅ | ✅ | ✅ |
| MAGI-2 Preview **全模型** | 114 B（激活 6 B） | 307 GB 仓库 | 参考 8×H100；低内存移植 22 GiB@32GB | 10 s、896×512/1920×1088 | ❌ | ❌ | 40GB：低内存版勉强；80GB：可行 |
| MAGI-2 旗舰 | 480 B | ~1 TB | 12×H100 级 | 4–30 s、1080p | ❌ | ❌ | ❌ |

**读法**：本轮要评的「VAE 重建」只需要 **VAE 组件**，最重的 SA3 Medium 整模型也只要 8–12GB 估算——所以 **L4 24GB 完全够**。真正跑不动的是 MAGI-2 全模型，而它本来就走「托管产物」而不是本地重建。

## 3 跑法：Drive 挂载 → 数据/权重 → 推理 → 取结果

### 3.1 开跑前（5 分钟）

```python
# 1) 确认拿到什么卡（GPU 不保证，先看再跑）
!nvidia-smi --query-gpu=name,memory.total --format=csv

# 2) 挂 Drive
from google.colab import drive
drive.mount('/content/drive')

# 3) 目录约定（权重只放一次，之后复用）
# /content/drive/MyDrive/avqc/
#   ├── models/h3_audio_vae/      # 605MB，一次性
#   ├── data/musdb10/             # 50 个 WAV
#   ├── data/demos/               # 9 条 Demo
#   └── out/                      # 每条结果 JSON + 重建 wav
```

### 3.2 跑推理（断点续跑是硬要求）

```python
import json, os, glob
OUT = "/content/drive/MyDrive/avqc/out"
done = {json.load(open(p))["clip"] for p in glob.glob(OUT + "/*.json")}   # 已有的跳过
for clip in todo:
    if clip["id"] in done: continue
    result = reconstruct(clip)                 # 你的编解码函数
    json.dump(result, open(f"{OUT}/{clip['id']}.json", "w"))
    # 重建音频写 /content（快），最后统一拷回 Drive（慢、占容量）
```

要点：
- **数据先拷到 `/content`**：Drive 是网络盘，读大 wav 会拖慢；`/content` 是本地 SSD。
- **结果先写 `/content`，每 N 条 flush 一次到 Drive**，避免超时丢全部。
- 权重放 Drive、软链到 `/content`：`ln -s /content/drive/MyDrive/avqc/models /content/models`。

### 3.2b Colab CLI 的会话生命周期（2026-12-08 实测命令）

| 动作 | 命令 | 是否自动释放 GPU |
|---|---|---|
| 跑一个脚本 | `colab run --gpu L4 train.py` | ✅ **默认跑完就释放 VM**（失败也释放） |
| 保留会话供后续 attach | `colab run --gpu L4 --keep -s myrun train.py` | ❌ 会留在 `colab sessions`，必须手动 stop |
| 手动开会话 | `colab new --gpu L4 -s myrun` | ❌ 需手动结束 |
| 列会话 | `colab sessions` | — |
| 停单个/全部 | `colab stop --session myrun` / `colab stop --all` | ✅ 立即释放 |

- **硬规则（用户要求）**：每次跑完先 `colab sessions` 检查；列表非空就 `colab stop --all`，再确认一次为空才算结束。
- `colab run --gpu` 支持 `T4 / L4 / G4 / H100 / A100`；不给 `--gpu` 就是 CPU 运行时。
- **OAuth 是一次性的**：`colab status` 会打印授权链接；用户点完把 code 贴回来，CLI 写入本地 token（`~/.colab*`），之后不再需要。

### 3.3 五个坑（都来自实际限制）

| 坑 | 表现 | 对策 |
|---|---|---|
| **关页面就停**（Pro/AI Pro 无后台执行） | 跑到一半运行终止 | 跑批前估算总时长；长作业分批；或升级 Pro+/Ultra |
| 会话上限 | 免费 12h；付费不公开（≤24h） | 每批 ≤2h，留足余量；断点续跑 |
| **单元用完即断** | 运行中直接停，未保存的丢 | 每批结束保存；监控 balance |
| GPU 不保证 | 有时只有 T4/CPU | 代码要能在 CPU 回退（H3 VAE CPU 已验证 25–29s/10s 音频） |
| Drive 容量 | 免费 15GB，AI Pro 通常 2TB | 大 wav 别长期放 Drive；结果只存 JSON + 少量重建样例 |

### 3.4 本轮建议的最小排程（L4，纯 VAE）

| 任务 | 时长（L4 估算） | 说明 |
|---|---|---|
| H3 AudioVAE × 10 首 × 5 源 | <10 分钟 | 权重 605MB，加载一次 |
| 同一套跑 SAO VAE（MAGI-2 用的那个） | <15 分钟 | 44.1k 立体声，10 s 片段 |
| Step-Audio 2 tokenizer 往返 | <10 分钟 | ONNX，CPU 都能跑 |
| 合计 | **< 1 小时** | 只消耗几个单元，Pro/AI Pro 都够 |

## 4 还没确认的（要用户回一句）

1. 账号到底是 **Google AI Pro（200 单元）** 还是 Colab Pro/Pro+？——决定有没有后台执行。
2. 账号所在地区 Colab 是否可用（付费 Colab 覆盖 67 个国家）。
3. Drive 实际容量（免费 15GB / AI Pro 通常 2TB）。

## 5 来源

- Colab 档位、单元换算、后台执行：<https://fastero.com/blog/google-colab-pro>（第三方实测，2026-11 更新）
- Google 官方公告（2026-09-22，Colab 并入 Google AI 计划）：<https://developers.googleblog.com/en/colab-is-now-part-of-your-google-ai-plan/>
- MAGI-2 Preview 仓库（`stable-audio-open-1.0` 目录、10 s 片段、8×H100 参考）：<https://huggingface.co/sand-ai/MAGI-2-preview>
- 「MAGI-2 的音频 VAE 与 Comfy-Org 的 SAO 重打包**逐字节一致**」：<https://huggingface.co/appmana/MAGI-2-preview-int8>
- 单卡低内存移植（32GB 卡、22 GiB 峰值）：<https://github.com/Colnb83/MAGI-2-preview-lowmem>
