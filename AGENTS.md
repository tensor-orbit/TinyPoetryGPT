# AGENTS.md — Tiny PoetryGPT

## 项目使命

Tiny PoetryGPT 是一个最小、可读、可复现的中文诗歌语言模型训练项目，核心模型基于 nanoGPT 风格的 decoder-only Transformer。

这个项目不是为了追求最大性能，而是为了把语言模型训练流程讲清楚、跑通、看得见。代码优先考虑清晰、可复现和便于检查。

## 当前核心叙事

当前项目不再定位为通用诗歌生成器，也不再把 Web UI 当作主线。现在的教学主线是：

1. 把语言模型训练缩小成 MacBook / Colab 都能运行的实验。
2. 用字符级 GPT 训练中文古诗小模型。
3. 使用 `open-chinese/poetry-collection` 构建唐/宋七言绝句专用数据集。
4. 在相同数据、相同参数量、相同 seed、相同 optimizer steps 下，对比 MacBook MPS 和 Colab CUDA 的训练效率与质量。
5. 使用结构约束采样生成科技主题绝句，重点主题包括 Transformer、注意力、GPU、token、梯度、矩阵等。
6. 后续再通过少量高质量 SFT 数据，从“学会古诗形式”扩展到“能写科技主题诗”，而不是假设已经存在大量科技诗语料。

文章方向暂定为 5 篇实操系列：

1. 我把大模型训练缩小到 MacBook 上
2. 训练日志里的黑话：Batch、Step、Epoch 到底在忙什么
3. 数据决定模型的性格：为什么七言绝句比大杂烩更听话
4. Prompt 不是遥控器：为什么模型不一定听懂 Transformer
5. 训练一个会写科技绝句的小模型

用户已经写过一篇先导文章，用“寻找超级函数”解释大模型训练原理。后续内容应更偏重实操、实验现象和真实训练结果。

## 仓库结构

Python 源码统一放在 `src/` 下：

```text
src/
  train_pretrain.py
  sample.py
  sample_regulated.py
  model/
  training/
  scripts/
```

文档统一使用扁平结构，全部放在 `doc/` 下。不要重新创建 `doc/design/` 或 `doc/guides/`。

```text
doc/
  00_INDEX.md
  01_PRODUCT_REQUIREMENTS.md
  02_SYSTEM_ARCHITECTURE.md
  03_DATASET_SPEC.md
  04_MODEL_AND_TRAINING_DESIGN.md
  05_TUTORIAL_AND_TRAINING_REDESIGN.md
  06_TEST_AND_ACCEPTANCE.md
  07_COLAB_TRAINING_GUIDE.md
  08_SFT_DEBUG_LOG.md
  09_SFT_PIPELINE.md
```

生成产物和大文件不应提交：

- `data/raw/`
- `data/processed/`
- `outputs/`
- checkpoint 文件
- `.bin` 数据集
- 训练 run 输出

已经有真实内容或会由脚本生成内容的目录，不要重新添加 `.gitkeep`。

## 主要命令

初始化环境：

```bash
make init
source .venv/bin/activate
```

CPU smoke test：

```bash
make train-smoke
```

七言绝句主训练路线：

```bash
make download-open-chinese
make inspect-open-chinese
make data-qijue
make train
make sample
make evaluate
```

MacBook / Colab 对比路线：

```bash
make train-mps-large
make train-colab-large
make compare-runs
```

关键显式入口：

```bash
python src/train_pretrain.py --config configs/smoke_test.yaml
python src/sample_regulated.py --ckpt outputs/runs/qijue_mps_medium/ckpt_final.pt --style 七言绝句 --topic 春雨
python src/scripts/compare_training_runs.py --run MPS-Large=outputs/runs/qijue_mps_large --run Colab-Large=outputs/runs/qijue_colab_large
```

## 当前配置文件

配置文件保持精简：

- `configs/smoke_test.yaml`：CPU smoke test。
- `configs/pretrain_mps_medium.yaml`：默认 MPS 中量级七绝训练配置。
- `configs/pretrain_mps_large.yaml`：MPS 大规格七绝训练配置，约 2 小时级别。
- `configs/pretrain_colab_large.yaml`：Colab CUDA 大规格七绝训练配置。

除非有明确理由，不要重新引入旧的 quick、plus、mac/cuda 对齐小配置、混合古诗、classical CPU 或泛 Colab 配置。

## 数据路线

只使用授权清晰的数据：

- 仓库内提交的小型样例：`data/examples/`
- 完整古诗数据：`open-chinese/poetry-collection`
- 后续科技诗 / SFT 数据：用户自写或授权清晰的小样本

当前主数据集是从 `open-chinese/poetry-collection` 构建的唐/宋七言绝句数据集。

项目需要讲清楚：

- 古诗预训练主要学习诗歌形式和语言质感。
- 科技主题控制需要 prompt 格式、起句约束，以及后续 SFT。
- 小模型不会因为 prompt 里写了 Transformer，就稳定“理解 Transformer”。

## 代码风格

- 使用 Python 3.10+。
- 使用 PyTorch。
- 代码保持显式、可读。
- 公共函数需要 docstring。
- 模型代码中的关键 tensor 需要 shape 注释。
- 避免炫技式抽象。
- 避免隐藏全局状态。
- 避免硬编码绝对路径。
- 配置优先使用 dataclass。
- 实验配置使用 YAML。
- 解释训练概念时，注释尽量使用中文。

## 实现边界

当前 MVP 保留：

- char-level tokenizer
- open-chinese 数据下载和过滤
- decoder-only GPT
- 单设备训练
- checkpoint 保存和恢复
- CLI 采样
- 近体诗结构约束采样
- metrics 记录
- loss 绘图
- 生成质量评估
- MacBook MPS / Colab CUDA 对比
- 后续 Colab notebook

暂不实现，除非用户明确要求：

- 分布式训练
- RLHF / DPO
- 多节点执行
- 生产 API 服务
- BPE tokenizer
- Hugging Face Trainer 重写
- 复杂实验追踪系统
- Web UI / Gradio 产品界面

Web UI 已经从主线中移除。除非用户明确要求恢复可选 UI，否则不要重新加入 Gradio。

## 测试要求

代码变更完成前，按相关性运行：

```bash
PYTHONPYCACHEPREFIX=tmp/pycache .venv/bin/python -m compileall src tests
.venv/bin/ruff check .
.venv/bin/pytest
```

训练相关改动还需要运行：

```bash
PYTHONPYCACHEPREFIX=tmp/pycache make train-smoke
```

默认 `Makefile` 已经把 `PYTHONPYCACHEPREFIX` 指向仓库根目录下的 `tmp/pycache`。
手动运行 Python 命令时，也优先使用 `PYTHONPYCACHEPREFIX=tmp/pycache`，避免缓存文件散落在源码目录里。

## 输出要求

实现功能后，最终回复应总结：

1. 修改了哪些文件
2. 运行了哪些测试
3. 新增了哪些命令
4. 已知限制
5. 下一步建议

最终回复保持简洁；涉及复现时给出准确命令和路径。
