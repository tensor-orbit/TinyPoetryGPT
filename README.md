# Tiny PoetryGPT

A tiny, readable, end-to-end Chinese poetry language model training demo. Built with nanoGPT-style decoder-only Transformer code.

> 把"训练一个语言模型"的完整链路缩小到 MacBook / Colab / CPU 都能理解和复现的尺寸。

## Architecture

```mermaid
graph LR
    A[Raw Data<br>.txt / .jsonl] -->|build_char_dataset.py| B[train.bin + val.bin<br>+ meta.json]
    B -->|train_pretrain.py| C[Checkpoints<br>+ metrics.jsonl]
    C -->|sample.py| D[Generated Poetry]
    C -->|sample_regulated.py| I[Regulated Verse]
    C -->|plot_loss.py| E[Loss Curves]
    C -->|compare_checkpoints.py| F[Checkpoint Comparison]
    C -->|evaluate_generation.py| H[Generation Evaluation]
```

## Setup

```bash
make init
source .venv/bin/activate
```

## Quick Start

```bash
# 构建数据集
python src/scripts/build_char_dataset.py --raw-dir data/examples --out-dir data/processed

# 训练（CPU smoke test）
python src/train_pretrain.py --config configs/smoke_test.yaml

# 采样
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt --theme GPU --style 五言绝句 --mood 热血

# 可视化
python src/scripts/plot_loss.py --metrics outputs/runs/smoke/metrics.jsonl

# 生成质量体检
python src/scripts/evaluate_generation.py --ckpt outputs/runs/smoke/ckpt_final.pt --raw-dir data/examples
```

## Make Targets

```bash
make init             # 创建 .venv 并安装 requirements.txt
make data             # 构建样例数据集
make download-open-chinese # 下载 open-chinese/poetry-collection 分卷数据
make inspect-open-chinese  # 审计 open-chinese 数据分布
make data-qijue       # 构建唐/宋七言绝句专用数据集
make train            # 默认训练七言绝句专用模型
make train-qijue      # make train 的显式名称
make train-mac        # MacBook MPS 对比实验
make train-colab      # Colab CUDA 对比实验
make train-qijue-large # Colab 上更大参数量的七绝训练
make train-qijue-quick # 快速验证七绝训练流程
make train-smoke      # CPU smoke test
make sample           # 采样
make sample-qijue     # 使用结构约束采样七言绝句
make plot             # 绘制 loss 曲线
make compare          # checkpoint 对比
make compare-runs     # MacBook MPS vs Colab CUDA 训练对比
make evaluate         # 生成格式、重复和近邻检查
make test             # 运行测试
make lint             # ruff 检查
```

## Training Output

训练开始时会打印一次配置摘要；交互式终端会显示进度条。训练中有两类日志：

```text
[train] 100/2500 4% | loss 6.123 avg 6.432 ↓ | 2.4k tok/s | ETA 42m00s
[eval] step=500 epoch≈15.31 train=4.8123 val=4.9345 best=4.9345 tok/s=2300
[sample] step=500 "山月入秋声，风云照古城。"
```

- `[train]` 是轻量 mini-batch loss，频率由 `train.log_interval_optimizer_steps` 控制。
- `[eval]` 是完整 train/val 随机 batch 评估，频率由 `train.eval_interval_optimizer_steps` 控制。
- `[sample]` 是训练中生成的短预览，用于直观看模型是否已经能输出正文。
- 完整指标仍写入 `outputs/runs/<run_name>/metrics.jsonl`。
- 训练结束会打印 checkpoint、metrics、samples 和 demo report 路径。

`smoke_test.yaml` 的采样 prompt 使用普通古诗样例格式：

```text
主题：自然 / 风格：七言绝句 / 情绪：闲适 / 关键词：山，月，风
```

正式七绝训练配置使用体裁专用格式：

```text
体裁：七言绝句 / 朝代：唐 / 作者： / 题目：春雨
```

这样可以清楚区分两件事：smoke test 只验证训练链路能跑通；七绝训练用来验证
`open-chinese` 体裁专用数据格式和生成链路。科技主题诗不在当前 smoke 阶段验证，
会放到后续 SFT 阶段。

## Train A Qijue Model

混合古诗预训练适合展示语言模型训练流程，但不适合直接保证七言绝句格式。
更推荐先训练单一体裁模型：

```bash
make download-open-chinese OPEN_CHINESE_END=20 OPEN_CHINESE_WORKERS=8
make inspect-open-chinese
make data-qijue
make train
make sample-qijue

# 自定义内容：
python src/sample_regulated.py \
  --ckpt outputs/runs/qijue_char/ckpt_final.pt \
  --style 七言绝句 \
  --dynasty 唐 \
  --topic 春雨 \
  --first-line 春风一夜到江城，
```

完整数据可把 `OPEN_CHINESE_END` 设为 `370`。数据源：
[`open-chinese/poetry-collection`](https://github.com/open-chinese/poetry-collection)，MIT licensed。
如果网络不稳定，可以降低 `OPEN_CHINESE_WORKERS`；如果只是补下载缺失分卷，默认会跳过已有文件。

七绝训练会输出到：

```text
data/processed/char_qijue/
outputs/runs/qijue_char/
```

七绝模型目前主要通过 `题目` 和可选起句控制内容。`--topic` 会写入训练中存在的
`题目` 字段；`--first-line` 会直接作为正文第一句，让后续生成围绕起句展开。

## Compare MacBook And Colab

为了对比设备效率和生成质量，项目保留两份参数完全对齐的七绝训练配置：

```bash
# MacBook，本地 MPS
make train-mac

# Colab，CUDA GPU
make train-colab

# 两边都跑完后生成对比表
make compare-runs
```

对比默认使用相同数据集、相同模型规模、相同 optimizer steps 和相同 seed，只改变
`runtime.device` 与 `run_name`：

- MacBook: `configs/pretrain_char_qijue_mps.yaml` → `outputs/runs/qijue_mac_mps/`
- Colab: `configs/pretrain_char_qijue_cuda.yaml` → `outputs/runs/qijue_colab_cuda/`

训练结束会写出 `run_config.json` 和 `final_summary.json`，`compare-runs` 会汇总参数量、
tokens/sec、总耗时、best val loss，以及可选的生成评分。若要比较生成质量，先分别运行：

```bash
python src/scripts/evaluate_generation.py --ckpt outputs/runs/qijue_mac_mps/ckpt_final.pt --raw-dir data/raw/open_chinese --device mps
python src/scripts/evaluate_generation.py --ckpt outputs/runs/qijue_colab_cuda/ckpt_final.pt --raw-dir data/raw/open_chinese --device cuda
```

## Project Layout

```text
src/model/    GPT config and decoder-only Transformer
src/scripts/  dataset building, plotting, checkpoint comparison
src/training/ training helpers
src/*.py      training and sampling entrypoints
configs/      YAML experiment configs
data/         example, raw, and processed data
tests/        unit tests
outputs/      training runs, checkpoints, samples
doc/          flat project docs
```

## Limitations

- Char-level tokenizer (no BPE)
- Small educational model, not a production poetry generator
- Generated outputs can repeat, drift, or memorize examples
- Large checkpoints and .bin datasets should not be committed

## License

MIT
