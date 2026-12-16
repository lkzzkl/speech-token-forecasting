# Speech Token Forecasting · 语音离散编码预测

[中文](#中文) · [English](#english) · [Results / 实验结果](#results) · [Reproduction / 复现指南](REPRODUCE.md)

## 中文

给定一秒真实语音，能否用小型 Transformer 预测接下来的 200 毫秒？本项目在相同的 WSJ0 片段上比较 EnCodec 和 FACodec 两种离散表示。每个预测块都使用前一秒真实上下文，连续十块拼成两秒音频用于评分。这个设计衡量短期预测能力，不能直接推断模型连续生成两秒的表现。

在 223 条测试语音上，两种编码器的 Transformer 在 STOI 和宽带 PESQ 上均低于重复最后一帧的基线。FACodec 的 Transformer 在 DNSMOS OVRL 上略高于基线（2.0994 对 2.0909），但该差值本身不足以证明听感改善。表中的 Oracle 使用真实目标编码重建音频，用于观察编解码损失。

**快速验证**　在仓库根目录运行下方命令，仅需 Python 3.12 标准库。脚本校验测试协议和评分文件的 SHA-256，核对各组样本，并重算六组均值。训练和重新评分需要自行准备语料与权重，详见[复现指南](REPRODUCE.md)。

## English

Can a small Transformer predict the next 200 ms of speech from one second of recorded context? This experiment compares EnCodec and FACodec tokens on matched WSJ0 clips. Each block starts with fresh ground-truth context. Ten adjacent predictions form a two-second scoring window, so the results measure short-horizon forecasting rather than uninterrupted two-second generation.

Across 223 utterances, repeating the last frame beat the Transformer on STOI and wideband PESQ with both codecs. For FACodec, the Transformer scored slightly higher on DNSMOS OVRL (2.0994 vs 2.0909). That small difference alone does not establish an audible improvement. Oracle reconstruction uses the true target tokens to help isolate codec loss.

**Quick check** — Run this command from the repository root with Python 3.12. It uses only the standard library to check protocol and score hashes, verify the shared cohort and recompute the six means. For training and rescoring, supply your own licensed audio and weights as described in the [reproduction guide](REPRODUCE.md).

```sh
python verify_results.py
```

Expected output / 预期输出  `Verified 6 mean rows and 1338 utterance scores.`

## Results

Mean over 223 utterances per row, higher is better. 每行是相同 223 条语音的均值，三项指标均为越高越好。

| Codec / 编码器 | Method / 方法 | STOI | PESQ-WB | DNSMOS OVRL |
|---|---|---:|---:|---:|
| EnCodec | Transformer | 0.1848 | 1.0578 | 1.5262 |
| EnCodec | Repeat last / 重复末帧 | 0.1855 | 1.0697 | 1.8282 |
| EnCodec | Oracle / 真实编码重建 | 0.8957 | 2.5034 | 2.2064 |
| FACodec | Transformer | 0.1578 | 1.0527 | 2.0994 |
| FACodec | Repeat last / 重复末帧 | 0.1942 | 1.0915 | 2.0909 |
| FACodec | Oracle / 真实编码重建 | 0.8842 | 2.2670 | 2.6107 |

[Full precision / 原始精度](stage5-results/main_results.csv) · [Paired differences / 配对差值](stage5-results/paired_differences.csv) · [Test protocol / 测试协议](stage4-final/test-protocol.json)

## Repository guide / 目录导航

| Files | English | 中文 |
|---|---|---|
| `stage2_*.py` | Prepare manifests and check codecs | 生成数据清单并检查编解码器 |
| `stage3_*.py` | Define the Transformer and run a small trial | 模型定义与小规模试跑 |
| `stage4_*.py` | Train, render audio and score predictions | 训练、生成音频与评分 |
| `stage4-final/` | Saved plans, protocol and scores | 实验计划、测试协议与评分记录 |
| `stage5_analyze.py`, `stage5-results/` | Analysis code and exported tables | 分析脚本与结果表格 |

The bundled codec sources retain their original licenses. 随附的编解码器源码保留原始许可。 [EnCodec](encodec-main/encodec-main/LICENSE) · [Amphion](Amphion/LICENSE)
