# Tiny PoetryGPT

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-blue)](https://docs.pytest.org/)

</div>

一个 **870 万参数**的 nanoGPT 风格 decoder-only Transformer，从头训练生成中文古典诗歌（七言绝句）。整条管线——数据准备、预训练、SFT 微调——在**一台 MacBook 上 76 分钟**即可完成。

> [English](README.md) | [文档索引](doc/00_INDEX.md) | [贡献指南](CONTRIBUTING.md) | [行为准则](CODE_OF_CONDUCT.md) | [安全政策](SECURITY.md)

## 项目定位

Tiny PoetryGPT 是一个**最小可检查的语言模型训练管线**。从原始文本到结构化生成，每一步都短到可以在一台笔记本上跑完、看清楚、反复修改。

项目服务于**学习和实验**，而非生产环境。如果你想理解一个字符级 GPT 如何从零学会写格律诗，这就是为你准备的项目。

## 核心结果

在 82,814 首唐宋七言绝句上训练 8.7M 参数模型的实际输出：

| Step | 输出（prompt: "题目：春雨"） |
|------|------|
| 0 | `皦闚侂绘滂坦旧脰滂滂…` |
| 500 | `小里不笑高，三年无人归看。` |
| 2000 | `三城柳树不知家，百丈烟泉万里门。` |
| 5000 | `雨起春衣又复新，故人摇落满江城。…` |
| 9750 | `风雨吹垂日日寒，日来无语自凄凄。…`（best val loss: 1.98） |

## 快速开始

```bash
git clone git@github.com:tensor-orbit/TinyPoetryGPT.git
cd TinyPoetryGPT
make init
source .venv/bin/activate

# CPU 冒烟测试——验证整条链路可跑通
make train-smoke
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt \
  --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风
```

## 管线总览

```
下载原始数据  →  过滤与分词  →  预训练  →  评估  →  SFT 微调
make download-     make data-     make       make     make train-sft
open-chinese       qijue          train      evaluate
```

| 阶段 | 命令 | 输入 | 产出 | 验证标准 |
|------|------|------|------|----------|
| 下载数据 | `make download-open-chinese` | — | `data/raw/open_chinese/` | 分卷文件数 = 预期值 |
| 构建数据集 | `make data-qijue` | 原始 JSON 分卷 | `data/processed/char_qijue/` | 词表 = 7,908 字；训练 token ≈ 707 万 |
| 预训练 | `make train` | 分词后的数据集 | `outputs/runs/<run>/` | val loss 从 9.0 降到 1.98；采样出完整七绝 |
| 评估 | `make evaluate` | Checkpoint | 评估报告 | 格式正确率、重复率、近邻相似度 |
| SFT 微调 | `make train-sft` | 预训练 checkpoint | `outputs/runs/<sft-run>/` | response loss ↓；弱主题/科技词覆盖率 ↑ |

## 训练配置

| 配置 | 命令 | 参数量 | 耗时 | 设备 |
|------|------|--------|------|------|
| 冒烟测试 | `make train-smoke` | ~0.4M | < 2 分钟 | CPU |
| MPS medium | `make train` | ~5M | ~30 分钟 | MacBook MPS |
| MPS large | `make train-mps-large` | ~8.7M | ~76 分钟 | MacBook MPS |
| Colab large | `make train-colab-large` | ~29M | ~2-3 小时 | T4 GPU |

### 完整训练流程

```bash
# 下载数据 open-chinese/poetry-collection (MIT license)
# OPEN_CHINESE_END=20 快速试跑；END=370 下载完整数据集
make download-open-chinese OPEN_CHINESE_END=20 OPEN_CHINESE_WORKERS=8

# 审计数据分布
make inspect-open-chinese

# 过滤：37 万首 → 8.3 万首唐宋七绝
make data-qijue

# 训练
make train-mps-large

# 结构约束采样
make sample-qijue

# 对比 MacBook 与 Colab 训练结果
make train-colab-large
make compare-runs
```

## Response-Only SFT

预训练只教模型猜下一个字——prompt 不是可靠的控���信号。SFT 使用 **response-only loss**：模型将 prompt 作为上下文，梯度信号全部来自正文部分。

```
input:  <|poem|> ... 题目：春雨 正文：春风...
target: -1 -1 -1 ...          春 风 ...
```

```bash
# 最小 SFT 冒烟测试
make train-sft-smoke

# 完整 SFT 管线
make data-sft-qijue
make train-sft
```

仓库保留了配套博客对应的六轮 SFT 实验配置，可逐轮复现：

| 轮次 | 配置文件 | 策略 | 关键动作 |
|------|----------|------|----------|
| 1 | `sft_round1_oversample.yaml` | 弱主题过采样 | 唱和/赠送/怀古/寺庙 ×3 |
| 2 | `sft_round2_continue.yaml` | 继续 SFT | 降 LR，同数据继续 |
| 3 | `sft_round3_targeted.yaml` | 锚点强化 | 经典赤壁/乌衣巷诗 ×5-10 |
| 6 | `sft_round6_tech_final.yaml` | 跨域注入 | 90 首科技诗，47% 样本权重 |

## 项目结构

```
configs/          YAML 实验配置（预训练 + SFT 各轮）
data/             内置样例 + (gitignored) 原始与处理后数据集
doc/              设计文档、数据规范、SFT 管线指南、调试日志
notebooks/        Colab 训练 notebook
src/
  model/          GPT 配置与 decoder-only Transformer
  scripts/        数据构建、评估、绘图、对比脚本
  training/       训练辅助工具（dataset, checkpoint, device）
tests/            单元测试
outputs/          (gitignored) 训练产出
```

## 配套文章

本仓库是五篇技术博客的代码与实验数据配套。所有核心数据——loss 曲线、采样对比、过拟合图表、SFT 轮次记录——均来自本仓库的实际训练 run：

1. 从乱码到诗意——字符级预训练 10,000 步全记录
2. 训练日志里的黑话——梯度累积、loss 信号、checkpoint 策略
3. 数据决定模型的性格——37 万首到 8.3 万首的过滤决策树
4. 用 SFT 补齐短板——逐样本诊断、过采样与锚点强化
5. 跨域注入——六轮实验，从彻底失败到 8/8 命中科技词

## 开发检查

```bash
PYTHONPYCACHEPREFIX=tmp/pycache .venv/bin/python -m compileall src tests
.venv/bin/ruff check .
.venv/bin/pytest
```

## 数据与许可证

- `data/examples/` — 仓库内置小样例
- [`open-chinese/poetry-collection`](https://github.com/open-chinese/poetry-collection) — MIT licensed 唐宋诗词语料
- 科技主题诗 — 作者编写，SFT 专用

本项目使用 [MIT 许可证](./LICENSE)。

## 设计边界

- 字符级 tokenizer（无 BPE）
- 单设备训练（无分布式）
- 教学定位，非生产级诗歌生成器
- 小模型可能出现重复、跑题、格式错误或记忆训练样本
- Prompt 对当前规模的模型不是可靠的控制手段
- Checkpoint、`.bin` 文件、训练输出不纳入版本控制

## 引用

```bibtex
@misc{tiny-poetry-gpt,
  author = {Tensor Orbit},
  title = {Tiny PoetryGPT},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/tensor-orbit/TinyPoetryGPT}
}
```
