# EnCodec 48 kHz：单声道 vs 低码率 2×2 分解

> 生成：`python scripts/analyze_encodec48k_dualmode.py`；数字来自 `data/summary/encodec48k_dualmode.json`，本文件不得手改。
> 同一模型（`facebook/encodec_48khz`，joint stereo）、同一段 MUSDB 10–20 s、同一 48 kHz 分析采样率，只改**输入是否携带立体声**与**码率**。

## 1 两种参考口径（不能混）

- **vs downmix**：参考 = `(L+R)/2` 复制双声道。只含 codec 损失，把「单声道格式本身必然丢掉的东西」先扣掉。
- **vs stereo**：参考 = 原始立体声。是交付损失，和 EnCodec 32k mono 交付行同口径。
- **vs 自己编码的参考**：stereo cell 用原始立体声、dual-mono cell 用 downmix。这是**重建保真度**，同一模型不同 cell 之间唯一可比的量；拿 stereo 解码去对 downmix 参考会把模型凭空多出来的 side 当成误差，不能这么比。

单声道格式的上界（未处理 downmix vs 原立体声，无 codec）：SNR **9.03 (6.28–26.77) dB**、mel **1.71 (0.56–3.07) dB**。单声道交付最多只能到这条线，任何 codec 都只会再往下加自己的误差。

## 2 2×2 结果

| cell | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo（交付） | mel vs stereo（交付） | 解码 width | 解码 exact dual_mono |
|---|---|---|---|---|---|---|
| stereo_24k | 11.21 (9.30–17.49) | 3.04 (2.82–3.58) | 11.21 (9.30–17.49) | 3.04 (2.82–3.58) | -8.87 (-28.30–-6.26) | 0/10 |
| dualmode_24k | 12.95 (10.71–19.06) | 2.75 (2.40–3.08) | 7.54 (5.70–17.15) | 3.44 (2.85–4.34) | -31.74 (-34.92–-29.54) | 0/10 |
| stereo_3k | 4.94 (4.33–10.95) | 4.40 (3.93–4.71) | 4.94 (4.33–10.95) | 4.40 (3.93–4.71) | -11.68 (-31.50–-8.49) | 0/10 |
| dualmode_3k | 6.38 (4.68–11.08) | 4.15 (3.61–4.37) | 4.81 (3.90–10.96) | 4.66 (4.22–5.10) | -28.48 (-32.31–-26.65) | 0/10 |

EnCodec 32k mono 交付（已有行，vs stereo）：SNR **3.94 (2.41–8.70) dB**、mel **4.39 (3.33–7.81) dB**。

## 3 判读（只报数，不下模型好坏结论）

以「解码 vs 它自己编码进去的那段参考」为重建保真度（同口径，可跨 cell 比）：

- **立体声内容的代价**：24 kbps 下 stereo 11.21 dB vs dual-mono 12.95 dB（差 -1.75 dB）；3 kbps 下 4.94 vs 6.38 dB（-1.45 dB）。同一模型、同一码率，去掉立体声内容只值 1.7–1.4 dB。
- **码率的代价**：stereo 24k→3k 从 11.21 掉到 4.94 dB（-6.3 dB）；dual-mono 从 12.95 掉到 6.38 dB（-6.6 dB）。**码率是主要变量**，量级比立体声内容大 3–4 倍。
- **单声道交付的代价**：同一个解码器，dual-mono 输入相对原立体声（交付口径）7.54 dB，而 stereo 输入 11.21 dB——差 -3.7 dB，这才是「不带立体声」在交付上的总代价。单声道格式上界是 9.03 dB。
- **与 EnCodec 32k mono 交付行的关系**：32k 交付 vs stereo 3.94 dB。它和上面的 48k dual-mono 交付 7.54 dB / 3k 4.81 dB 仍是**不同模型、不同码率**，不能相减做因果归因；能说的是：32k 交付低于 48k 模型喂 downmix 的 24k 交付，也低于格式上界 9.03 dB。
- **模型不会输出精确 dual-mono**：即使输入是双单声道，24 kbps 解码的 side 宽度仍是 -31.74 dB（near-dual，非 exact dual），3 kbps 是 -28.48 dB；10 首里 exact dual_mono 0/10（24k）。这与「交付时人工复制双声道」不是一回事。

## 4 逐首明细

### stereo_24k

| 曲目 | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo | side SNR vs stereo | width |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | 10.66 | 3.09 | 10.66 | 4.76 | -15.88 |
| Alexander Ross - Goodbye Bolero | 10.97 | 3.01 | 10.97 | 8.26 | -9.87 |
| Alexander Ross - Velvet Curtain | 11.31 | 2.92 | 11.31 | 10.34 | -7.86 |
| Atlantis Bound - It Was My Fault For Waiting | 11.22 | 2.88 | 11.22 | 7.92 | -7.05 |
| Auctioneer - Our Future Faces | 10.50 | 2.82 | 10.50 | 1.52 | -25.58 |
| Celestial Shore - Die For Us | 11.19 | 3.15 | 11.19 | 8.27 | -6.26 |
| Faces On Film - Waiting For Ga | 11.91 | 3.06 | 11.91 | 3.53 | -22.31 |
| Helado Negro - Mitad Del Mundo | 13.99 | 3.58 | 13.99 | 9.22 | -7.12 |
| Hop Along - Sister Cities | 9.30 | 3.10 | 9.30 | 6.07 | -6.36 |
| Invisible Familiars - Disturbing Wildlife | 17.49 | 2.96 | 17.49 | 3.92 | -28.30 |

### dualmode_24k

| 曲目 | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo | side SNR vs stereo | width |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | 11.51 | 2.85 | 9.86 | -0.08 | -30.77 |
| Alexander Ross - Goodbye Bolero | 12.02 | 2.77 | 7.95 | -0.04 | -30.63 |
| Alexander Ross - Velvet Curtain | 12.12 | 2.59 | 6.90 | -0.03 | -29.54 |
| Atlantis Bound - It Was My Fault For Waiting | 14.30 | 2.40 | 6.69 | -0.01 | -31.71 |
| Auctioneer - Our Future Faces | 10.71 | 2.70 | 10.45 | -0.58 | -30.45 |
| Celestial Shore - Die For Us | 14.18 | 2.72 | 6.07 | -0.01 | -31.77 |
| Faces On Film - Waiting For Ga | 12.34 | 2.97 | 11.50 | -0.38 | -31.82 |
| Helado Negro - Mitad Del Mundo | 19.06 | 3.08 | 7.13 | 0.00 | -34.92 |
| Hop Along - Sister Cities | 13.56 | 2.46 | 5.70 | -0.01 | -32.00 |
| Invisible Familiars - Disturbing Wildlife | 17.68 | 2.85 | 17.15 | -0.89 | -34.47 |

### stereo_3k

| 曲目 | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo | side SNR vs stereo | width |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | 5.33 | 4.53 | 5.33 | 0.13 | -23.35 |
| Alexander Ross - Goodbye Bolero | 5.26 | 4.37 | 5.26 | 2.36 | -12.68 |
| Alexander Ross - Velvet Curtain | 4.59 | 4.45 | 4.59 | 2.98 | -10.68 |
| Atlantis Bound - It Was My Fault For Waiting | 5.12 | 3.93 | 5.12 | 1.84 | -9.82 |
| Auctioneer - Our Future Faces | 4.64 | 4.18 | 4.64 | -0.79 | -27.03 |
| Celestial Shore - Die For Us | 4.59 | 4.46 | 4.59 | 1.90 | -9.70 |
| Faces On Film - Waiting For Ga | 4.75 | 4.42 | 4.75 | -0.18 | -23.85 |
| Helado Negro - Mitad Del Mundo | 7.27 | 4.71 | 7.27 | 3.43 | -8.49 |
| Hop Along - Sister Cities | 4.33 | 4.26 | 4.33 | 2.11 | -8.79 |
| Invisible Familiars - Disturbing Wildlife | 10.95 | 4.34 | 10.95 | -0.84 | -31.50 |

### dualmode_3k

| 曲目 | SNR vs 自己编码的参考 | mel vs 自己编码的参考 | SNR vs stereo | side SNR vs stereo | width |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | 5.83 | 4.35 | 5.41 | -0.16 | -28.90 |
| Alexander Ross - Goodbye Bolero | 6.12 | 4.20 | 4.91 | -0.07 | -28.06 |
| Alexander Ross - Velvet Curtain | 5.29 | 4.09 | 3.90 | -0.02 | -27.17 |
| Atlantis Bound - It Was My Fault For Waiting | 7.50 | 3.61 | 4.82 | -0.02 | -29.09 |
| Auctioneer - Our Future Faces | 4.68 | 4.09 | 4.63 | -1.02 | -27.68 |
| Celestial Shore - Die For Us | 6.69 | 4.10 | 4.15 | -0.03 | -27.43 |
| Faces On Film - Waiting For Ga | 4.93 | 4.32 | 4.80 | -0.78 | -26.65 |
| Helado Negro - Mitad Del Mundo | 10.41 | 4.37 | 5.88 | -0.01 | -29.16 |
| Hop Along - Sister Cities | 6.65 | 3.75 | 3.96 | -0.02 | -29.53 |
| Invisible Familiars - Disturbing Wildlife | 11.08 | 4.24 | 10.97 | -1.06 | -32.31 |

