# Latent 几何统计：H3 AudioVAE vs SAO 1.0 VAE

> 2026-12-08 · 评测工 · 交接物 `docs/latent-stats-2026-12-08.json`（schema 2）
> 目的：给研究员判断 latent 走「球面/等模长」还是「各向异性高斯」。**这里只有数字，判断归研究员。**

---

## 1 主表（每个 VAE 一行）

| VAE | n_vectors | dim | norm mean±std（cv） | PR | PR/dim | κ(Σ) | 有效秩 | top1 / top8 / top16 方差占比 |
|---|---|---|---|---|---|---|---|---|
| MiniMax H3 AudioVAE | 8000 | 32 | 5.1675±0.6183（0.1197） | **23.692** | 74.0% | **39.40** | 27.00 | 7.7% / 46.9% / 73.0% |
| SAO 1.0 VAE | 2150 | 64 | 7.9144±0.9484（0.1198） | **38.617** | 60.3% | **23.77** | 52.20 | 9.9% / 30.7% / 46.5% |

> ⚠️ **dim 和帧率不同，PR 绝对值不能跨模型直接比**：H3 是 32 通道 @ 40 Hz、左右声道**分别**编码（单声道 VAE）；SAO 是 64 通道 @ 21.5 Hz、**立体声**一次编码。能横比的是 **PR/dim** 和 **top-k 方差占比**，而且它们比较的是两个不同的 latent 空间，只能算描述，不是排名。

采样：MUSDB18-HQ 10 首子集，每首 10 s（20% 起点），mixture。H3 = 10 曲 × 2 声道 × 400 帧；SAO = 10 曲 × 215 帧。

## 2 与研究员参考实现的一致性（必须能对上）

参考实现：`/Users/juju/Documents/olivia/h3_latent_spectrum.py`、`sao_latent_spectrum.py`（同一套 PR / κ / 谱熵 / top-k 定义，协方差 ddof=1）。JSON 里每个 VAE 带 `cross_check` 字段自动对比。

**H3：逐项相对误差 = 0**（PR 23.692346117285176、κ 39.39530706734534、有效秩 27.002229025717373、top16 0.7300808551938387 完全一致）——口径一致已确认。

**SAO：`close`，最大相对误差 0.512%**：

| 量 | 本次 | 研究员 | 相对差 |
|---|---|---|---|
| PR | 38.6168 | 38.5886 | +0.073% |
| κ(Σ) | 23.7704 | 23.6493 | +0.512% |
| 有效秩 | 52.1997 | 52.1934 | +0.012% |
| 范数均值 | 7.9144 | 7.9161 | −0.022% |

**范数均值也差了 2.2e-4**，说明差出现在 latent 本身，不是统计公式（公式已被 H3 的零误差证明）。最可能的原因：两次运行的 checkpoint 版本或编码精度不同——研究员那次没有记录 checkpoint md5，无法追溯。本次用的 checkpoint：`ca91bde8a07f0a12e5c379246a2a5b24`，4,853,889,016 B。要严格复现，两边都得先核 md5 再跑。

## 3 读表要小心的地方

1. **per-clip 的 κ 会偏高、范数 CV 不稳**：单片段帧数有限（H3 400 帧、SAO 215 帧），协方差估计噪声会抬高最大特征值、压低尾部。分布级结论引 pooled（整个 JSON 的 `pr`/`kappa` 是 pooled），`per_clip_spread` 只看跨片段离散度。
2. **范数 CV 单独不能判球面**：高斯本身在高维也会集中范数。要判「球面」得看观测范数 CV 与同协方差高斯预期的比值（`avqc.metrics.latent` 里的 `sphericity`；schema 1 那份 JSON 算过，H3 pooled 为 0.824）。
3. **SAO 是立体声 VAE，H3 是单声道逐声道**：两者 latent 的维度含义不同，跨模型的「各向异性程度」不可直接下结论。
4. **SA3 标 unavailable**：huggingface.co 本机不通；ModelScope 上只有 `stabilityai/stable-audio-3-medium` 单个 9.2 GB 合并 checkpoint（DiT + SAME codec），没有独立 codec 文件、本地也没有加载代码；为取 codec 去下 9.2 GB 属于硬凑，按规则不下。
5. **Step-Audio 2 tokenizer 标 unavailable**：纯 encoder，输出离散 token，没有连续 latent 轨迹可测（见 roundtrip doc §3）。

## 4 复现与自检

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/latent_stats.py             # 编码（有缓存则跳过）+ 生成 JSON
.venv/bin/python scripts/latent_stats.py --stats-only # 只用缓存 npy，不加载任何模型
.venv/bin/python scripts/verify_latent_stats.py      # 自检
```

自检结果（2026-12-08）：

```
vae                   n  dim       pr     kappa     rank    check
h3_audiovae        8000   32   23.692    39.395   27.002    exact
sao_1_0_vae        2150   64   38.617    23.770   52.200    close
PASS: 2 measured VAE(s), 2 unavailable, schema 2
```

缓存：`data/latents_h3/`（20 个 npy，1.0 MB）、`data/latents_sao/`（10 个 npy，560 KB），只存 latent，不含音频。SAO checkpoint（4.85 GB）跑完已删，重下命令与校验值见 `docs/roundtrip-h3-vs-sao-2026-12-08.md` §6。
