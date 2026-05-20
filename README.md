# Tiny PoetryGPT

A tiny, readable, end-to-end Chinese poetry language model training demo. Built with nanoGPT-style decoder-only Transformer code.

> 把"训练一个语言模型"的完整链路缩小到 MacBook / Colab / CPU 都能理解和复现的尺寸。

## Architecture

```mermaid
graph LR
    A[Raw Data<br>.txt / .jsonl] -->|build_char_dataset.py| B[train.bin + val.bin<br>+ meta.json]
    B -->|train_pretrain.py| C[Checkpoints<br>+ metrics.jsonl]
    C -->|sample.py| D[Generated Poetry]
    C -->|plot_loss.py| E[Loss Curves]
    C -->|compare_checkpoints.py| F[Checkpoint Comparison]
    C -->|evaluate_generation.py| H[Generation Evaluation]
    C -->|gradio_app.py| G[Web UI]
```

## Setup

```bash
make init
source .venv/bin/activate
```

## Quick Start

```bash
# 构建数据集
python scripts/build_char_dataset.py --raw-dir data/examples --out-dir data/processed

# 训练（CPU smoke test）
python train_pretrain.py --config configs/smoke_test.yaml

# 采样
python sample.py --ckpt outputs/runs/smoke/ckpt_final.pt --theme GPU --style 五言绝句 --mood 热血

# 可视化
python scripts/plot_loss.py --metrics outputs/runs/smoke/metrics.jsonl

# 生成质量体检
python scripts/evaluate_generation.py --ckpt outputs/runs/smoke/ckpt_final.pt --raw-dir data/examples
```

## Make Targets

```bash
make init             # 创建 .venv 并安装 requirements.txt
make data             # 构建样例数据集
make train-smoke      # CPU smoke test
make sample           # 采样
make plot             # 绘制 loss 曲线
make compare          # checkpoint 对比
make evaluate         # 生成格式、重复和近邻检查
make ui               # 启动 Gradio Web UI
make test             # 运行测试
make lint             # ruff 检查
```

## Download Classical Poems

```bash
python scripts/download_classical_poems.py --out data/raw/classical_poems.txt --shards 10 --limit 10000
python scripts/build_char_dataset.py --raw-dir data/raw --out-dir data/processed
python train_pretrain.py --config configs/classical_cpu_feasible.yaml
```

Source: `jackeygao/chinese-poetry` (MIT licensed).

## Project Layout

```text
model/        GPT config and decoder-only Transformer
scripts/      dataset building, plotting, checkpoint comparison
app/          Gradio Web UI
configs/      YAML experiment configs
data/         example, raw, and processed data
tests/        unit tests
outputs/      training runs, checkpoints, samples
doc/          design docs and guides
```

## Limitations

- Char-level tokenizer (no BPE)
- Small educational model, not a production poetry generator
- Generated outputs can repeat, drift, or memorize examples
- Large checkpoints and .bin datasets should not be committed

## License

MIT
