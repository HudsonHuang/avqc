# 立体声缺陷的两种模式：脱钩 vs 收窄（判据评估，暂不加 flag）

> 2026-12-08 · 评测工 · 数据 `data/fullmetrics/side_gap_analysis.json` · 脚本 `scripts/side_gap_analysis.py`
> 结论先说：**side-SNR gap 被素材立体声含量混淆，不能直接用**；无混淆的候选量是 **side 能量比（rec/ref）**。按照要求，本轮**没有加第二个 flag**，把候选和判别结果报给 Chief 决定。

---

## 1 两种缺陷不是一回事

| 模式 | 表现 | 谁抓 |
|---|---|---|
| **脱钩** | 左右声道各走各的，中高频相干性塌陷；side 能量还在，但左右关系没了 | `stereo_decorrelated`（H3 9/10） |
| **收窄** | 左右关系还在，但差分量（side）被压小，立体声变窄 | 现有 flag 不抓；候选：side 能量比 |

Encodec 48k 是联合编码：相干比 1.14/1.23（没脱钩），但 side SNR 比 mid 低 5.73 dB、`near_dual_mono` 2/10——典型的收窄，不是脱钩。

## 2 side-SNR gap 的混淆（不能直接用的原因）

gap = mid SNR − side SNR。它同时受「codec 损伤 side」和「素材本身 side 含量少」影响——后者的 side 信号本来就小，噪声底一压 gap 就大，跟 codec 好坏无关。

40 条（4 数据集 × 10 首）实测：

- **corr(gap, side 含量) = −0.736** —— gap 越大，越可能是因为这首歌本来 side 就少；
- 用 mid SNR 归一化（gap/mid SNR）后：**corr = −0.673**，混淆没解决；
- 所以 gap 及其简单归一化都不能当判据。

## 3 无混淆的候选量：side 能量比（rec/ref）

`side_energy_ratio_db = 10·log10( P_side(rec) / P_side(ref) )`——直接量「差分量被压小了多少」，本身就是相对参考的量。

- **corr(side 能量比, side 含量) = 0.040** → 与素材立体声含量无关（对照 gap 的 −0.736）；
- 四家分布（10 首中位 / 范围）：

| 数据集 | side 含量中位 dB | gap 中位 dB | side 能量比中位 dB | side 能量比范围 | < −1 dB 首数 | side 相关中位 |
|---|---|---|---|---|---|---|
| H3 | −8.50 | 3.97 | **+0.52** | −0.04 – +3.76 | 0/10 | 0.848 |
| SAO | −8.50 | 1.68 | **+0.34** | +0.08 – +0.48 | 0/10 | 0.809 |
| SA3 | −8.49 | 4.89 | **−0.06** | −0.92 – +0.16 | 0/10 | 0.895 |
| Encodec 48k | −8.49 | 5.73 | **−0.94** | −3.35 – −0.30 | **5/10** | 0.892 |

读法：
- 三家生成 VAE 的 side 能量比都在 0 附近或为正（脱钩不减少 side 能量，H3 甚至因噪声略增），**Encodec 全部为负**（−0.30 到 −3.35），方向正确；
- 若以 **< −1 dB** 作候选阈值：Encodec **5/10** 触发，H3/SAO/SA3 **0/30**；阈值 −1 dB 与 SA3 最接近的值（−0.92）只差 0.08 dB，**余量很薄**；
- side 相关（side_ref 与 side_rec 的波形相关）能把两种模式分开：Encodec 收窄但相关仍高（0.892），H3 脱钩相关更低（0.848，min 0.437）；但 SAO 也低（0.809），不能单独用。

## 4 建议（决策权在 Chief）

**不建议现在加第二个 flag。** 理由：

1. 判别方向对，但只在 **40 条 / 1 个收窄样本（Encodec）** 上验证，Encodec 只 5/10 触发，阈值 −1 dB 与 SA3 的 −0.92 只差 0.08 dB，属「初步标定」，不是可发布判据；
2. `near_dual_mono`（绝对值）已经部分覆盖收窄，只是它抓「近双单声道」这种极端；
3. 加成 flag 会改变 pair 评分分布，且没有听感校准——和 15 分权重一样属于未校准量。

**如果要加，建议形态**（供拍板）：

- 名字：`stereo_narrowed`；
- 判据：`side_energy_ratio_db < −1.0` 且 side 相关 ≥ 0.6（排除脱钩）；
- 权重起点：6 分（`near_dual_mono` 同级），明确标注未听感校准；
- 触发数当主信号、分数当次要参考（同 `stereo_decorrelated` 的规则）；
- 加之前先扩到 ≥3 个收窄样本（例如 Hunyuan VAE 与 DAC/Encodec 不同码率），阈值重标定后再定。

## 5 复现

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/side_gap_analysis.py
```

## 6 限制

- 4 个数据集共用同一批 10 首 MUSDB 片段，素材层面相关性高；side 含量的跨集差异很小（−8.50 到 −8.49），所以「confound 在集间不显著」不等于「跨素材也稳定」；
- 只有 Encodec 一个收窄样本；SAO/SA3 的低 side 相关会让「相关 ≥0.6」这一条在真实数据上有误报风险；
- 无听感评价。
