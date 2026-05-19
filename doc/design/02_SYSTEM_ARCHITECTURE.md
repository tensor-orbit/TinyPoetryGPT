# 系统架构设计：Tiny PoetryGPT

## 1. 总体架构

```text
raw data
  ↓
dataset builder
  ↓
train.bin / val.bin / meta.json
  ↓
GPT model
  ↓
training loop
  ↓
checkpoints + logs + samples
  ↓
CLI sampling / Gradio UI / evaluation artifacts
```

## 2. 推荐目录结构

```text
tiny-poetry-gpt/
  README.md
  requirements.txt
  pyproject.toml
  Makefile
  .gitignore
  train_pretrain.py
  sample.py

  configs/
    smoke_test.yaml
    pretrain_char_tiny.yaml
    poetry_char_colab.yaml

  data/
    examples/
      tech_poems_sample.jsonl
      classical_poems_sample.txt
    raw/
      classical_poems.txt
    processed/
      train.bin
      val.bin
      meta.json

  model/
    __init__.py
    gpt.py
    config.py

  scripts/
    build_char_dataset.py
    inspect_dataset.py
    compare_checkpoints.py
    plot_loss.py
    make_demo_report.py

  app/
    gradio_app.py

  tests/
    conftest.py
    test_dataset_builder.py
    test_model_forward.py
    test_sampling.py
    test_config.py

  outputs/
    runs/
      mac_tiny/
      colab_small/

  doc/
    design/
    guides/
```

## 3. 模块职责

### 3.1 `scripts/build_char_dataset.py`

职责：

- 读取原始诗歌数据
- 清洗文本
- 统一格式
- 构建字符级 vocabulary
- 编码为 token ids
- 划分 train / val
- 保存 `train.bin`、`val.bin`、`meta.json`

输入：

- `.txt`
- `.jsonl`

输出：

- `data/processed/train.bin`
- `data/processed/val.bin`
- `data/processed/meta.json`

### 3.2 `model/gpt.py`

职责：

- 定义 GPTConfig
- 定义 CausalSelfAttention
- 定义 MLP
- 定义 Block
- 定义 GPT
- 支持 forward loss
- 支持 generate

要求：

- 代码清晰，适合教学
- 不做过度抽象
- 保留关键注释
- shape 注释清楚

### 3.3 `train_pretrain.py`

职责：

- 加载配置
- 加载数据
- 初始化模型
- 训练循环
- eval loop
- checkpoint 保存
- sample 生成
- 日志保存

必须支持：

- `device=auto/cuda/mps/cpu`
- `resume_from`
- `eval_interval_optimizer_steps`
- `sample_interval_optimizer_steps`
- `checkpoint_interval_optimizer_steps`
- `max_optimizer_steps`

### 3.4 `sample.py`

职责：

- 加载 checkpoint
- 读取生成输入
- 生成诗歌
- 支持 temperature / top_k
- 支持保存输出

### 3.5 `app/gradio_app.py`

职责：

- 提供 Web UI
- 选择 checkpoint
- 输入主题、风格、情绪、关键词
- 调整 temperature、top_k、max_new_tokens
- 显示生成结果

### 3.6 `scripts/compare_checkpoints.py`

职责：

- 输入同一段生成输入
- 对多个 checkpoint 生成文本
- 输出 markdown 对比表
- 用于比较训练进展

## 4. 配置系统

推荐用 YAML：

```yaml
run_name: mac_tiny
seed: 1337

data:
  processed_dir: data/processed
  block_size: 256

model:
  n_layer: 4
  n_head: 4
  n_embd: 256
  dropout: 0.1

train:
  token_block_batch_size: 32
  gradient_accumulation_steps: 4
  max_optimizer_steps: 10000
  learning_rate: 0.0003
  weight_decay: 0.1
  beta1: 0.9
  beta2: 0.95
  grad_clip: 1.0
  eval_interval_optimizer_steps: 500
  eval_batches: 100
  checkpoint_interval_optimizer_steps: 1000
  sample_interval_optimizer_steps: 500

sample:
  temperature: 0.8
  top_k: 50
  max_new_tokens: 200

runtime:
  device: auto
  dtype: float32
  compile: false
```

## 5. 运行链路

### 5.1 构建数据

```bash
python scripts/build_char_dataset.py \
  --raw-dir data/raw \
  --out-dir data/processed \
  --val-ratio 0.05
```

### 5.2 训练

```bash
python train_pretrain.py --config configs/pretrain_char_tiny.yaml
```

### 5.3 采样

```bash
python sample.py \
  --ckpt outputs/runs/mac_tiny/ckpt_final.pt \
  --prompt "主题：Transformer\n风格：七言绝句\n情绪：星空感\n正文："
```

### 5.4 Web UI

```bash
python app/gradio_app.py --ckpt-dir outputs/runs/mac_tiny
```

## 6. 设计原则

1. 教学优先，代码不要过度封装
2. 每个模块可单独运行
3. 每个脚本有 `--help`
4. 所有路径可配置
5. 训练失败要给出可读错误
6. MacBook 和 Colab 尽量使用同一套代码
7. 所有中间产物都便于检查和复现实验
