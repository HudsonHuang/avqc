# Latent 几何统计：H3 AudioVAE / SAO 1.0 VAE / SA3 SAME codec

> 2026-12-08 · 评测工 · 交接物 `docs/latent-stats-2026-12-08.json`（schema 2）
> 目的：给研究员判断 latent 走「球面/等模长」还是「各向异性高斯」。**这里只有数字，判断归研究员。**

---

## 1 主表（每个 VAE 一行）

| VAE | n_vectors | dim | 帧率 | norm mean±std（cv） | PR | PR/dim | κ(Σ) | 有效秩 | top1 / top8 / top16 方差占比 |
|---|---|---|---|---|---|---|---|---|---|
| MiniMax H3 AudioVAE | 8000 | 32 | 40 Hz | 5.1675±0.6183（0.1197） | **23.692** | 74.0% | **39.40** | 27.00 | 7.74% / 46.90% / 73.01% |
| SAO 1.0 VAE | 2150 | 64 | 21.53 Hz | 7.9144±0.9484（0.1198） | **38.617** | 60.3% | **23.77** | 52.20 | 9.88% / 30.73% / 46.54% |
| SA3 SAME codec | 1080 | 256 | 10.77 Hz | 13.226±2.638（0.1994） | **64.371** | 25.1% | **545.03** | 121.27 | 7.15% / 24.70% / 38.33% |

采样：MUSDB18-HQ 10 首子集，每首 10 s（20% 起点），一帧一向量、全部帧 pooled。
H3 = 2×400 帧/首（左右声道分别编码），SAO = 215 帧/首（立体声 VAE），SA3 = 108 帧/首（立体声 codec）。

> ⚠️ **dim 和帧率不同，PR/κ 绝对值不能跨模型直接比**：能横比的只有 **PR/dim**、**top-k 占比**，而且比较的是三个不同的 latent 空间，只能算描述，不是排名。

## 2 采样噪声参照（跨模型比较必须看）

同样的协方差，样本越少、维度越高，估计出的 PR 越低、κ 越高。用各向同性高斯按各自 (n, dim) 模拟 50 次，得到「纯噪声下的地板值」：

| VAE | n / dim | PR 观测 | PR 各向同性参照 | κ 观测 | κ 各向同性参照 |
|---|---|---|---|---|---|
| H3 | 8000 / 32 | 23.69（74.0%） | 31.9 | 39.40 | 1.3 |
| SAO | 2150 / 64 | 38.62（60.3%） | 62.1 | 23.77 | 2.0 |
| SA3 | 1080 / 256 | 64.37（25.1%） | 206.7 | 545.03 | 8.1 |

三家观测值都**明显低于/高于**各自噪声地板，所以「非各向同性」这个方向不受样本量影响；但**横向比各向异性程度时，SA3 的 n/dim 只有 4.2（H3 是 250、SAO 是 33.6），κ 的估计不确定性最大**，不能拿 545 直接和 23.8 比大小。JSON 里每个 VAE 带 `isotropic_null` 字段。

## 3 与研究员参考实现的一致性

参考：`/Users/juju/Documents/olivia/h3_latent_spectrum.py`、`sao_latent_spectrum.py`（同一套 PR / κ / 谱熵 / top-k 定义，ddof=1）。JSON 里 `cross_check` 自动对比。

- **H3：逐项相对误差 = 0**（PR 23.692346117285176、κ 39.39530706734534、有效秩 27.002229025717373、top16 0.7300808551938387）——口径一致已确认。
- **SAO：`close`，最大相对差 0.512%（κ）**。PR +0.073%、有效秩 +0.012%、范数均值 −0.022%。范数均值也差 2.2e-4，说明差在 latent 本身（checkpoint 版本/编码精度），不是公式；研究员那次没记 checkpoint md5，无法追溯。本次 `ca91bde8a07f0a12e5c379246a2a5b24`。
- **SA3：`no_reference`**，没有独立实现可对账。codec 结构校验：472/472 张量与官方 config 构建的模型完全对齐（852.1 M 参数），10 s 编解码 SNR 8.95 dB。

## 4 读表要小心的地方

1. **单条 SA3 的 κ 无意义**：每条只有 108 帧、维度 256，协方差秩亏（frames < dim），per-clip κ 被剔除（`clips_with_frames_le_dim: 10`），只能看 pooled。H3/SAO 的 per-clip κ 同样偏高于 pooled，分布级结论一律引 pooled。
2. **范数 CV 单独不能判球面**：高斯本身在高维也会集中范数。要判「球面」得看观测范数 CV 与同协方差高斯预期的比值（`avqc.metrics.latent` 的 `sphericity`，schema 1 里 H3 pooled 为 0.824）。
3. **三家 latent 的语义不同**：H3 是单声道逐声道编码，SAO/SA3 是立体声 codec，dim 32/64/256、帧率 40/21.5/10.8 Hz。任何跨模型结论都要先过这一关。
4. **SA3 是从合并 checkpoint 里抽出来的**：只下 3.409 GB codec 段（不是 9.2 GB 整包），代码来自 jsdelivr 的官方仓库 `stable_audio_3`（GitHub 直连本机不通）。抽取脚本 `scripts/sa3_extract_codec.py`，权重用完已删。
5. **Step-Audio 2 tokenizer 仍 unavailable**：纯 encoder，输出离散 token，没有连续 latent 轨迹（见 roundtrip doc §3）。

## 5 复现与自检

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/sa3_extract_codec.py extract   # 只下 3.4 GB codec 段（需 ModelScope 可达）
.venv/bin/python scripts/latent_stats.py --stats-only    # 有缓存 npy 时不加载任何模型
.venv/bin/python scripts/verify_latent_stats.py          # 自检
```

自检结果（2026-12-08）：

```
vae                   n  dim       pr     kappa     rank    check
h3_audiovae        8000   32   23.692    39.395   27.002    exact
sao_1_0_vae        2150   64   38.617    23.770   52.200    close
sa3_same           1080  256   64.371   545.028  121.270 no_reference
PASS: 3 measured VAE(s), 1 unavailable, schema 2
```

缓存：`data/latents_h3/`（20 个 npy，1.0 MB）、`data/latents_sao/`（10 个，560 KB）、`data/latents_sa3/`（10 个，1.1 MB）。权重都已删除，md5/来源在 `models/checkpoints.json`。
