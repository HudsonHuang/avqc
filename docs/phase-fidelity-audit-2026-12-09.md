# 相位保真复议（v0.6 门限，全部产品口径）

> 生成：`python scripts/summary_table.py`（本节写入独立文件，与体检卡同源同一次运行）。数字来自 `data/summary/summary_table.json`，**不得手改**。

## 1 为什么回头审

WavTokenizer 40 Hz 的教训：它的**逐样本相关 −0.02，但包络相关 0.41、幅度谱相关 0.63**——内容在、相位不在。对它硬算 SNR / side SNR / 相干比 / IPD 会得出「脱钩 9/10」这种完全误导的结论。这条判据（v0.6）是后加的，**之前的产品没有按它审过**。如果尺子在某些对象上根本不适用，那前面依赖这些指标的所有结论都要重新读一遍。

## 2 判据与实现

实现已进包：`avqc.metrics.measure_phase_fidelity(ref, rec, sr)`，带 5 条测试（`tests/test_phase_fidelity.py`）。三步：

1. 用单声道下混的互相关对齐（残留延迟会在逐样本相关上伪装成相位损坏）；
2. 逐声道算三项相关：**逐样本** Pearson（相位保真）、**包络**（帧 RMS，1024/256 帧格，参考低于峰值 −60 dB 的帧剔除）、**幅度谱**（64 带 log-mel 帧栈的扁平 Pearson）；
3. 判定：逐样本 ≤ **0.20** 且 max(包络, 幅度谱) ≥ **0.30** ⇒ `phase_unreliable`（波形类指标 N/A）；两者都近零 ⇒ `content_lost`（解码损坏，另一个问题）。

门限不是调参调出来的：实际分布是**双峰**的——保留相位的产品逐样本相关 0.78–1.00，不保留的只有 0.04，中间没有样本。

## 3 全产品复议表（n=10 首/产品，中位 (min–max)）

| 产品 | 档 | 性质 | n | 逐样本相关 | 包络相关 | 幅度谱相关 | 逐首判定 | 波形指标 |
|---|---|---|---|---|---|---|---|---|
| H3 AudioVAE | 32k | generative VAE | 10 | 0.94 (0.89–0.98) | 1.00 (0.99–1.00) | 0.98 (0.96–0.99) | preserved×10 | 波形指标可用 |
| WavTokenizer 40 Hz（mono 交付） | 24k | tokenizer baseline (mono delivery) | 10 | 0.04 (0.03–0.07) | 0.62 (0.11–0.82) | 0.83 (0.62–0.94) | phase_unreliable×10 | **N/A（相位不保真）** |
| WavTokenizer 40 Hz（逐声道，诊断） | 24k | tokenizer baseline (diagnostic) | 10 | 0.03 (0.02–0.07) | 0.59 (0.31–0.83) | 0.85 (0.76–0.93) | phase_unreliable×10 | **N/A（相位不保真）** |
| EnCodec 32 kHz（mono 交付） | 32k | codec baseline (mono delivery) | 10 | 0.78 (0.71–0.93) | 0.94 (0.81–0.97) | 0.94 (0.93–0.97) | preserved×10 | 波形指标可用 |
| EnCodec 32 kHz（逐声道，诊断） | 32k | codec baseline (diagnostic) | 10 | 0.83 (0.77–0.93) | 0.95 (0.92–0.98) | 0.95 (0.93–0.97) | preserved×10 | 波形指标可用 |
| SAO 1.0 VAE | 44.1k | generative VAE | 10 | 0.84 (0.82–0.96) | 0.98 (0.94–0.99) | 0.97 (0.95–0.98) | preserved×10 | 波形指标可用 |
| SA3 SAME codec | 44.1k | generative VAE | 10 | 0.96 (0.91–0.99) | 1.00 (0.98–1.00) | 0.97 (0.96–0.98) | preserved×10 | 波形指标可用 |
| DAC 44.1 kHz | 44.1k | codec baseline | 10 | 0.96 (0.92–0.98) | 0.99 (0.98–0.99) | 0.98 (0.97–0.99) | preserved×10 | 波形指标可用 |
| Encodec 48 kHz | 48k | codec baseline | 10 | 0.96 (0.94–0.99) | 0.99 (0.98–1.00) | 0.95 (0.94–0.97) | preserved×10 | 波形指标可用 |
| Opus 128 kbps | 48k | engineering codec (reference baseline) | 10 | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.96 (0.94–0.99) | preserved×10 | 波形指标可用 |
| AAC-LC 128 kbps | 44.1k | engineering codec | 10 | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.93 (0.88–0.97) | preserved×10 | 波形指标可用 |
| MP3 128 kbps | 44.1k | engineering codec | 10 | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.92 (0.87–0.96) | preserved×10 | 波形指标可用 |
| HunyuanVideo-Foley DAC-VAE（交付口径） | 48k | generative VAE | 10 | 0.92 (0.87–1.00) | 0.98 (0.86–1.00) | 0.94 (0.92–0.97) | preserved×10 | 波形指标可用 |
| Hunyuan DAC-VAE（逐声道，诊断） | 48k | generative VAE (diagnostic) | 10 | 0.99 (0.97–1.00) | 1.00 (1.00–1.00) | 0.94 (0.92–0.98) | preserved×10 | 波形指标可用 |

## 4 改判清单（就地划掉，不悄悄改数字）

- 维持 N/A：WavTokenizer 40 Hz（mono 交付）（10/10 首）、WavTokenizer 40 Hz（逐声道，诊断）（10/10 首）。
- **没有新增改判。** 其余产品口径的逐样本相关中位全部高于门限，此前报过的波形指标继续有效；WavTokenizer 维持 N/A。

**上一版 WavTokenizer 的 0.41 / 0.63 与本次读数不同，原因说清**：那是临时脚本（整段下混、未先对齐、未做静音门）；包内实现先对齐、逐声道、−60 dB 静音门，读数更高（见上表）。两套读法都远高于内容门限、又都远低于波形门限，结论相同。从此只保留包内一套实现——脚本里不再有第二套相关计算。

## 5 逐首三项相关（复核用）

### H3 AudioVAE

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.898 | +0.996 | +0.957 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.943 | +0.996 | +0.972 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.954 | +0.997 | +0.980 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.932 | +0.997 | +0.973 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.886 | +0.994 | +0.962 | preserved | 0 |
| Celestial Shore - Die For Us | +0.939 | +0.994 | +0.980 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.919 | +0.994 | +0.989 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.978 | +0.999 | +0.985 | preserved | 0 |
| Hop Along - Sister Cities | +0.899 | +0.988 | +0.981 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.979 | +0.998 | +0.981 | preserved | 0 |

### WavTokenizer 40 Hz（mono 交付）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.045 | +0.484 | +0.824 | phase_unreliable | 179 |
| Alexander Ross - Goodbye Bolero | +0.032 | +0.565 | +0.797 | phase_unreliable | 593 |
| Alexander Ross - Velvet Curtain | +0.049 | +0.823 | +0.896 | phase_unreliable | 432 |
| Atlantis Bound - It Was My Fault For Waiting | +0.037 | +0.106 | +0.624 | phase_unreliable | 1635 |
| Auctioneer - Our Future Faces | +0.043 | +0.770 | +0.794 | phase_unreliable | 107 |
| Celestial Shore - Die For Us | +0.027 | +0.678 | +0.887 | phase_unreliable | -861 |
| Faces On Film - Waiting For Ga | +0.031 | +0.713 | +0.943 | phase_unreliable | 1150 |
| Helado Negro - Mitad Del Mundo | +0.070 | +0.792 | +0.911 | phase_unreliable | 874 |
| Hop Along - Sister Cities | +0.047 | +0.411 | +0.834 | phase_unreliable | 912 |
| Invisible Familiars - Disturbing Wildlife | +0.067 | +0.378 | +0.752 | phase_unreliable | 1919 |

### WavTokenizer 40 Hz（逐声道，诊断）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.026 | +0.513 | +0.826 | phase_unreliable | 176 |
| Alexander Ross - Goodbye Bolero | +0.025 | +0.485 | +0.763 | phase_unreliable | 936 |
| Alexander Ross - Velvet Curtain | +0.036 | +0.824 | +0.898 | phase_unreliable | 460 |
| Atlantis Bound - It Was My Fault For Waiting | +0.019 | +0.588 | +0.870 | phase_unreliable | -173 |
| Auctioneer - Our Future Faces | +0.042 | +0.780 | +0.798 | phase_unreliable | 109 |
| Celestial Shore - Die For Us | +0.015 | +0.308 | +0.831 | phase_unreliable | -3487 |
| Faces On Film - Waiting For Ga | +0.031 | +0.611 | +0.928 | phase_unreliable | 3142 |
| Helado Negro - Mitad Del Mundo | +0.056 | +0.833 | +0.917 | phase_unreliable | -660 |
| Hop Along - Sister Cities | +0.027 | +0.593 | +0.891 | phase_unreliable | -335 |
| Invisible Familiars - Disturbing Wildlife | +0.067 | +0.381 | +0.755 | phase_unreliable | 1920 |

### EnCodec 32 kHz（mono 交付）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.809 | +0.963 | +0.925 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.779 | +0.936 | +0.938 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.706 | +0.914 | +0.928 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.783 | +0.939 | +0.939 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.777 | +0.936 | +0.934 | preserved | 0 |
| Celestial Shore - Die For Us | +0.771 | +0.879 | +0.952 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.812 | +0.938 | +0.971 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.831 | +0.965 | +0.944 | preserved | 0 |
| Hop Along - Sister Cities | +0.752 | +0.808 | +0.956 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.932 | +0.969 | +0.951 | preserved | 0 |

### EnCodec 32 kHz（逐声道，诊断）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.821 | +0.967 | +0.929 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.825 | +0.948 | +0.943 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.774 | +0.945 | +0.940 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.860 | +0.951 | +0.952 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.782 | +0.942 | +0.935 | preserved | 0 |
| Celestial Shore - Die For Us | +0.861 | +0.949 | +0.964 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.813 | +0.944 | +0.973 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.911 | +0.979 | +0.953 | preserved | 0 |
| Hop Along - Sister Cities | +0.838 | +0.923 | +0.969 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.934 | +0.972 | +0.951 | preserved | 0 |

### SAO 1.0 VAE

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.819 | +0.981 | +0.946 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.838 | +0.973 | +0.957 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.860 | +0.985 | +0.962 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.837 | +0.972 | +0.959 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.830 | +0.981 | +0.959 | preserved | 0 |
| Celestial Shore - Die For Us | +0.847 | +0.949 | +0.969 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.859 | +0.980 | +0.985 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.938 | +0.992 | +0.976 | preserved | 0 |
| Hop Along - Sister Cities | +0.819 | +0.943 | +0.974 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.965 | +0.995 | +0.973 | preserved | 0 |

### SA3 SAME codec

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.935 | +0.997 | +0.959 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.962 | +0.997 | +0.969 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.971 | +0.998 | +0.970 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.948 | +0.997 | +0.968 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.945 | +0.996 | +0.967 | preserved | 0 |
| Celestial Shore - Die For Us | +0.961 | +0.993 | +0.975 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.973 | +0.997 | +0.985 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.993 | +0.999 | +0.981 | preserved | 0 |
| Hop Along - Sister Cities | +0.909 | +0.985 | +0.976 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.993 | +0.999 | +0.972 | preserved | 0 |

### DAC 44.1 kHz

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.935 | +0.989 | +0.972 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.955 | +0.987 | +0.980 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.955 | +0.988 | +0.982 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.958 | +0.989 | +0.979 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.924 | +0.984 | +0.975 | preserved | 0 |
| Celestial Shore - Die For Us | +0.967 | +0.990 | +0.984 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.952 | +0.982 | +0.990 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.984 | +0.994 | +0.986 | preserved | 0 |
| Hop Along - Sister Cities | +0.941 | +0.979 | +0.986 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.983 | +0.992 | +0.983 | preserved | 0 |

### Encodec 48 kHz

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.956 | +0.996 | +0.935 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.959 | +0.995 | +0.958 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.962 | +0.996 | +0.973 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.962 | +0.995 | +0.951 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.955 | +0.994 | +0.947 | preserved | 0 |
| Celestial Shore - Die For Us | +0.962 | +0.990 | +0.957 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.968 | +0.993 | +0.951 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.980 | +0.997 | +0.946 | preserved | 0 |
| Hop Along - Sister Cities | +0.940 | +0.982 | +0.952 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.991 | +0.999 | +0.947 | preserved | 0 |

### Opus 128 kbps

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.994 | +0.999 | +0.945 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.996 | +0.999 | +0.973 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.998 | +1.000 | +0.991 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.995 | +0.999 | +0.964 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.997 | +0.998 | +0.960 | preserved | 0 |
| Celestial Shore - Die For Us | +0.997 | +0.999 | +0.968 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.998 | +0.999 | +0.963 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.999 | +1.000 | +0.962 | preserved | 0 |
| Hop Along - Sister Cities | +0.996 | +0.998 | +0.963 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.999 | +0.999 | +0.960 | preserved | 0 |

### AAC-LC 128 kbps

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.995 | +0.999 | +0.879 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.996 | +0.999 | +0.929 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.998 | +1.000 | +0.972 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.994 | +0.999 | +0.884 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.998 | +0.999 | +0.922 | preserved | 0 |
| Celestial Shore - Die For Us | +0.998 | +1.000 | +0.933 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.999 | +1.000 | +0.932 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.999 | +1.000 | +0.930 | preserved | 0 |
| Hop Along - Sister Cities | +0.995 | +0.997 | +0.926 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +1.000 | +1.000 | +0.918 | preserved | 0 |

### MP3 128 kbps

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.997 | +1.000 | +0.867 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.998 | +1.000 | +0.918 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.999 | +1.000 | +0.964 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.998 | +1.000 | +0.876 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.999 | +1.000 | +0.915 | preserved | 0 |
| Celestial Shore - Die For Us | +0.999 | +1.000 | +0.918 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.999 | +1.000 | +0.916 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +1.000 | +1.000 | +0.911 | preserved | 0 |
| Hop Along - Sister Cities | +0.996 | +0.999 | +0.920 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +1.000 | +1.000 | +0.903 | preserved | 0 |

### HunyuanVideo-Foley DAC-VAE（交付口径）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.961 | +0.993 | +0.919 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.932 | +0.979 | +0.948 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.917 | +0.966 | +0.969 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.896 | +0.971 | +0.928 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.971 | +0.998 | +0.938 | preserved | 0 |
| Celestial Shore - Die For Us | +0.879 | +0.905 | +0.940 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.986 | +0.995 | +0.937 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +0.905 | +0.979 | +0.919 | preserved | 0 |
| Hop Along - Sister Cities | +0.867 | +0.861 | +0.937 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.996 | +0.999 | +0.928 | preserved | 0 |

### Hunyuan DAC-VAE（逐声道，诊断）

| 曲目 | 逐样本 | 包络 | 幅度谱 | 判定 | 对齐 lag（样本） |
|---|---|---|---|---|---|
| ANiMAL - Rockshow | +0.975 | +1.000 | +0.922 | preserved | 0 |
| Alexander Ross - Goodbye Bolero | +0.983 | +1.000 | +0.952 | preserved | 0 |
| Alexander Ross - Velvet Curtain | +0.989 | +1.000 | +0.976 | preserved | 0 |
| Atlantis Bound - It Was My Fault For Waiting | +0.989 | +1.000 | +0.936 | preserved | 0 |
| Auctioneer - Our Future Faces | +0.975 | +1.000 | +0.937 | preserved | 0 |
| Celestial Shore - Die For Us | +0.995 | +1.000 | +0.951 | preserved | 0 |
| Faces On Film - Waiting For Ga | +0.991 | +1.000 | +0.931 | preserved | 0 |
| Helado Negro - Mitad Del Mundo | +1.000 | +1.000 | +0.927 | preserved | 0 |
| Hop Along - Sister Cities | +0.985 | +1.000 | +0.949 | preserved | 0 |
| Invisible Familiars - Disturbing Wildlife | +0.996 | +1.000 | +0.926 | preserved | 0 |

## 6 一键重跑

```bash
cd /Users/juju/Documents/Jobs/av-bench
.venv/bin/python scripts/summary_table.py            # 重算并重写本文件 + 体检卡 + JSON
.venv/bin/python -m pytest -q tests/test_phase_fidelity.py
```

