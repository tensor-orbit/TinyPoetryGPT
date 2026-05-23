# 系统架构设计：Tiny PoetryGPT

## 1. 总体架构

```text
raw data
  -> dataset builder
  -> train.bin / val.bin / meta.json
  -> GPT model
  -> training loop
  -> checkpoints + metrics + samples
  -> CLI sampling / evaluation / reports / device comparison
```

## 2. 当前目录结构

```text
tiny-poetry-gpt/
  README.md
  requirements.txt
  pyproject.toml
  Makefile
  .gitignore

  src/
    train_pretrain.py
    sample.py
    sample_regulated.py
    model/
      __init__.py
      config.py
      gpt.py
    training/
      checkpoint.py
      dataset.py
      device.py
    scripts/
      build_char_dataset.py
      build_poetry_collection_dataset.py
      download_open_chinese_poetry.py
      inspect_dataset.py
      inspect_poetry_collection.py
      compare_checkpoints.py
      compare_training_runs.py
      evaluate_generation.py
      generation_quality.py
      plot_loss.py
      make_demo_report.py

  configs/
    smoke_test.yaml
    pretrain_char_qijue.yaml
    pretrain_char_qijue_quick.yaml
    pretrain_char_qijue_mps.yaml
    pretrain_char_qijue_cuda.yaml

  data/
    examples/
    raw/
    processed/

  tests/
  outputs/
  doc/
```

`data/raw/`、`data/processed/` 和 `outputs/` 是运行产物目录，默认不提交。

## 3. 模块职责

### 3.1 `src/scripts/build_char_dataset.py`

读取 `.txt` / `.jsonl` 样例语料，清洗、去重、构建字符级 vocabulary，并写出
`train.bin`、`val.bin`、`meta.json` 和 `dataset_report.json`。

### 3.2 `src/scripts/build_poetry_collection_dataset.py`

读取 `open-chinese/poetry-collection` 分卷 JSON，筛选指定体裁和朝代，当前主线
使用唐/宋七言绝句数据集。

### 3.3 `src/model/gpt.py`

实现 nanoGPT 风格 decoder-only Transformer，支持 forward loss、参数量估算和
自回归 `generate()`。

### 3.4 `src/train_pretrain.py`

训练入口。负责加载 YAML 配置、读取数据、初始化模型、训练循环、验证 loss、
checkpoint、训练中采样、metrics 和报告生成。

### 3.5 `src/sample.py`

自由采样入口。适合观察字符级模型的原始续写能力。

### 3.6 `src/sample_regulated.py`

结构约束采样入口。当前用于把模型输出裁剪成五绝、七绝、五律或七律格式。

### 3.7 `src/scripts/evaluate_generation.py`

对生成结果做格式、结束标记、关键词命中、重复和近邻记忆风险检查。

### 3.8 `src/scripts/compare_training_runs.py`

汇总多个训练 run 的参数量、tokens/sec、耗时、best val loss 和可选生成质量，
用于 MacBook MPS 与 Colab CUDA 对比。

## 4. 运行链路

### 4.1 CPU smoke test

```bash
make train-smoke
```

### 4.2 七言绝句主线

```bash
make download-open-chinese
make data-qijue
make train
make sample
make evaluate
```

### 4.3 MacBook / Colab 对比

```bash
make train-mac
make train-colab
make compare-runs
```

## 5. 设计原则

1. 教学优先，代码不要过度封装。
2. Python 源码统一放在 `src/` 下。
3. 文档统一放在扁平的 `doc/` 目录下。
4. 每个脚本都有清晰命令行入口。
5. 数据、checkpoint 和训练输出不提交。
6. MacBook 和 Colab 使用同一套数据与模型配置做对比。
