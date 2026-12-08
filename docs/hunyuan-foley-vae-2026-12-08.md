# 混元 HunyuanVideo-Foley DAC-VAE：48 kHz 往返（第 5 家）

> 2026-12-09 · 评测工 · 数据 `data/recon_hunyuan48k/`（交付口径）与 `data/recon_hunyuan48k_pc/`（逐声道诊断）· 报告 `data/recon_hunyuan48k/report.json`
> 第一家真实生成式**视频**模型的音频 VAE。性质：连续 VAE（非 RVQ），**单声道**。

---

## 1 结论先行

- **帧率实测 50.00 Hz**（latent `[128, 500]` / 10 s），config 的 `audio_frame_rate: 50` 是对的；constants 的 75 和「hop=512 → 93.75」两个说法都错——实际 hop = **960**（`encoder_rates [2,3,4,5,8]` 的乘积）。
- **io_channels = 1（单声道）**，从权重取证：encoder 首层 `[128, 1, 7]`、decoder 末层 `[1, 64, 7]`。官方交付路径用 ffmpeg `pan=stereo|c0=c0|c1=c0` 把单声道**复制成双声道**。
- 因此它的立体声缺陷是**第三种模式：没有立体声（双单声道）**，不是 H3 的脱钩、也不是 Encodec 的收窄。若强行逐声道使用（诊断口径），则会掉进**脱钩**（8/10 触发 `stereo_decorrelated`），与 H3 同机制。

## 2 规格与取证

| 项 | 值 | 证据 |
|---|---|---|
| 权重 | `vae_128d_48k.pth`，1,486,465,965 B，md5 `b3a74a1c…` | ModelScope `Tencent-Hunyuan/HunyuanVideo-Foley` |
| 结构 | DAC-VAE，`continuous=True`，371.59 M 参数 | `.pth` metadata kwargs + 加载计数 |
| 采样率 | 48 kHz | metadata `sample_rate: 48000` |
| 声道 | **1 in / 1 out（mono）** | `encoder.block.0.weight_v [128,1,7]`、`decoder.model.7.weight_v [1,64,7]` |
| latent | **128 维 × 50 Hz**（实测） | 10 s → `[128, 500]`，500/10 = 50.00 Hz |
| hop | **960** | `encoder_rates [2,3,4,5,8]` 乘积；48000/960 = 50 Hz |
| 解码延迟 | metadata 15780 样本；整段解码实测 lag **0** | 对称 padding 常量，整段 decode 不需要补偿 |
| License | Tencent Hunyuan Community（EU/UK/KR 不适用） | 仓库 README |

**加载方法**（`.pth` 是普通 dict，不是 safetensors）：官方 `dac_vae` 代码 + `audiotools` 最小 shim；`torch.load(weights_only=True)` → `DAC(**metadata.kwargs)` → `load_state_dict(strict=True)`。完整步骤写在 `scripts/recon_hunyuan48k.py` 的 docstring 里（含为何需要 shim、如何复现）。

**帧率三说法对账**：

| 来源 | 说法 | 实测/核对 |
|---|---|---|
| `config.yaml` | `audio_frame_rate: 50` | ✅ 与实测 50.00 Hz 一致 |
| `constants.py` | `AUDIO_FRAME_RATE = 75` | ❌ 偏大 50% |
| 早前推测 | hop 512 → 93.75 Hz | ❌ hop 不是 512，实际是 960（93.75 是 48000/512 的误推） |

**帧率-维度取舍**：本家 latent 密度 **50 × 128 = 6,400 值/秒**，是四家生成式 VAE 里最高的（H3 40×32=1,280；SAO 21.5×64≈1,378；SA3 10.8×256≈2,757）；Encodec 48k 是 150×128=19,200、DAC 44.1k 是 86.1×1024≈88,200（后两者为 codec）。**它用高帧率 + 中维度，而不是低帧率 + 大维度**，这一点与其他三家不同，单独记录。

## 3 刺激自检

- 与 `data/recon_sao/<track>/ref.wav`（10–20 s、44.1 kHz）逐样本比对：重叠 440,320 样本，**maxabs = 0.0**；脚本 assert 卡死，不同源直接拒跑。
- 44.1k 源 → 48k 档：`resample_poly(x, 160, 147)`（Kaiser sinc β=5.0），441,000 → 480,000 样本/声道；48k 是**重采样分析档**，不是原生素材。
- 两条路径共用同一 ref（原始立体声 48k）。

## 4 两条重建路径

| 路径 | 做法 | 性质 |
|---|---|---|
| **delivered** | 立体声 → (L+R)/2 单声道 → encode/decode → 结果复制到 L/R | 对齐官方交付（`pan=stereo|c0=c0|c1=c0`），**模型实际能提供的就是无立体声** |
| per_channel | L、R 各自独立 encode/decode 再拼回立体声 | 诊断上界，**不是交付路径**；用来回答「如果强行逐声道用会怎样」 |

## 5 指标（10 首，48 kHz 档）

| 指标 | Hunyuan delivered | Hunyuan per_channel（诊断） | Encodec 48k（参考） |
|---|---|---|---|
| score_audio（单文件） | 89（72–89） | 97（90–97） | 96（80–97） |
| **score_audio_pair** | **82（72–82）** | **75（65–85）** | **85（80–90）** |
| mel-L1 中位 dB | 3.80 | **2.97** | 3.04 |
| SNR 中位 dB | 8.27 | 16.65 | 11.21 |
| side SNR 中位 dB | **0.00（退化：rec 无 side）** | **11.79** | 7.00 |
| mid−side gap dB | 17.13 | 4.52 | 5.73 |
| 4–8k 相干比中位 | 1.237（双单声道伪值） | **0.810** | 1.226 |
| IPD MAE 4–8k（有效首） | 5.1°（7） | 7.3°（6） | 4.8°（7） |
| side 能量比 dB | n/a（side 恒为 0） | **+0.05** | −0.94 |
| ITD Δ µs | 0（max 41.67） | 0 | 0（max 41.67） |
| 立体声退化 flags | **`dual_mono` 10/10** | `stereo_decorrelated` **8/10**、`near_dual_mono` 1/10 | `near_dual_mono` 2/10 |
| 带宽/其他 | `bandwidth_slightly_limited` 8、`bandwidth_limited` 1、`spectral_stripe` 1 | 类似 | 同口径 |

（绝对分按档比较：48k 档不与 32k/44.1k 横比；score_audio_pair 内已用相对带宽判据，参考的绝对带宽判定作为下限。）

## 6 立体声缺陷类型判定

| 缺陷模式 | 判据 | 本家结果 |
|---|---|---|
| 脱钩（H3 型） | 相干比 < 0.85，side 能量基本不变 | **delivered 0/10**（没有立体声可言）；**per_channel 8/10，相干比 0.810、side 能量 +0.05 dB**——脱钩，但这是非交付路径 |
| 收窄（Encodec 型） | 相干比 ≈1、side 能量明显下降 | delivered：side 恒为 0（比收窄更极端，是「无立体声」）；Encodec −0.94 dB |
| 无立体声（本家交付） | `dual_mono` / `near_dual_mono`，side 能量 = 0 | **10/10 `dual_mono`** |

**48k 档内小横评（Hunyuan vs Encodec）**：
- 只比**音质**：Hunyuan 的诊断口径（逐声道）mel-L1 2.97 dB 略好于 Encodec 3.04 dB，但这不是它的交付口径；交付口径 3.80 dB 更差，因为双单声道把原始立体声内容按 −3 dB 左右重分配。
- 比**立体声**：Encodec 保住了立体声（只是变窄，side 能量 −0.94 dB、相干比 1.226），Hunyuan **交付里没有立体声**（side = 0、相干比无意义）。两家的失败模式不同，不能用一个「立体声差」概括。
- 若把 Hunyuan 逐声道用：脱钩（8/10），与 H3 同机制——说明「逐声道编码 ⇒ 中高频脱钩」这个机制在第二个编码器上重现，但本家的真实交付不走这条路。

## 7 磁盘与来源

- 权重 1,486,465,965 B / md5 `b3a74a1c8634e1c3d65144726d0a487e`，**跑完已删**；来源与加载方法落 `models/checkpoints.json`。
- 重建数据：`data/recon_hunyuan48k/` 37 MB、`data/recon_hunyuan48k_pc/` 37 MB（各 10 首 ref/rec + run.json）。
- 全程磁盘最低约 33 GiB；没有清别人的文件，没下别的模型。

## 8 复现

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/recon_hunyuan48k.py --check-only   # 只做刺激自检
.venv/bin/python scripts/recon_hunyuan48k.py                # 两条路径往返 + wav + run.json
.venv/bin/python scripts/hunyuan48k_report.py               # 指标 + Encodec 48k 对照 + report.json
.venv/bin/python -m pytest tests/test_hunyuan48k_pipeline.py -q
```

依赖：官方 `dac_vae` 代码在 `vendor/hunyuan/`（jsdelivr 拉取，已 gitignore），`audiotools` 用最小 shim，`argbind` 需 `pip install argbind`。

## 9 限制

- VAE 本身是单声道；「立体声」指标只能在「交付复制双声道」与「逐声道诊断」两种口径下解释，不能当作模型对立体声内容的真实重建能力。
- 重建 SNR/mel 都是 10 s 片段、10 首 MUSDB，无听感评价。
- 帧率结论只对 `vae_128d_48k.pth` 成立（metadata 里的 kwargs 已核对）；换 checkpoint 需重新实测。
- 48k 档绝对分不与 32k/44.1k 横比；与 Encodec 的同档比较中，Hunyuan 是单声道、Encodec 是立体声，mel-L1 已注明口径。
