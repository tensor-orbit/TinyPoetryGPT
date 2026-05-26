# TinyPoetryGPT Colab 训练指南

本文档说明如何在 Google Colab 上训练 TinyPoetryGPT 的七言绝句预训练模型。配套 Notebook：

```text
notebooks/TinyPoetryGPT_Colab_Training.ipynb
```

仓库也可以保留一份带输出的完整实验记录：

```text
notebooks/TinyPoetryGPT_Colab_Training_runfinish.ipynb
```

这份文件不是新的运行模板，而是一次 Colab T4 完整训练后的记录，用来展示真实下载、构建数据集、断点恢复、训练日志、采样、评估和报告生成过程。复现时优先使用干净模板 `TinyPoetryGPT_Colab_Training.ipynb`。

## 1. 推荐运行方式

Notebook 开头提供一个保存模式开关：

```python
USE_GOOGLE_DRIVE = True
```

推荐保持 `True`。此时 Notebook 会挂载 Google Drive，并把数据集、checkpoint、metrics、samples 和报告保存到：

```text
/content/drive/MyDrive/TinyPoetryGPT
```

如果只想快速试跑，也可以改成：

```python
USE_GOOGLE_DRIVE = False
```

此时不会挂载 Google Drive，所有数据和权重都会保存在 Colab 临时盘。Colab 运行时释放后，这些文件会丢失。

## 2. 两种保存模式

### 2.1 推荐：Google Drive 持久化模式

适合完整训练、长时间训练和断点恢复。

保存目录：

```text
/content/drive/MyDrive/TinyPoetryGPT/
  data/
    raw/open_chinese/              # 原始分卷数据
    processed/char_qijue/          # train.bin / val.bin / meta.json
  outputs/
    runs/qijue_colab_large/        # checkpoint、metrics、samples、report
  cache/
```

训练过程中，以下文件会自动写入 Drive：

```text
ckpt_step_*.pt
ckpt_best.pt
ckpt_final.pt
metrics.jsonl
samples/
demo_report.md
comprehensive_eval.md
generation_eval.md
```

不需要训练结束后再手动复制。

### 2.2 可选：Colab 临时盘模式

适合快速验证流程。

保存目录：

```text
/content/TinyPoetryGPT/
  data/raw/open_chinese/
  data/processed/char_qijue/
  outputs/runs/qijue_colab_large/
```

缺点是 Colab Runtime 被释放后文件会丢失，无法跨会话恢复训练。

## 3. Notebook 执行步骤

### 第 0 步：一键配置

设置：

```python
USE_GOOGLE_DRIVE = True
REPO_URL = "https://github.com/tensor-orbit/TinyPoetryGPT.git"
RUN_NAME = "qijue_colab_large"
```

一般只需要改 `USE_GOOGLE_DRIVE`。如果使用自己的 fork，再改 `REPO_URL`。

### 第 1 步：初始化存储目录

如果 `USE_GOOGLE_DRIVE=True`，Notebook 会执行：

```python
from google.colab import drive
drive.mount("/content/drive")
```

如果 `USE_GOOGLE_DRIVE=False`，则跳过 Drive 挂载，直接使用 Colab 本地路径。

### 第 2 步：拉取代码并安装依赖

代码目录固定为：

```text
/content/TinyPoetryGPT
```

依赖安装命令：

```bash
python -m pip install -q -r requirements.txt
```

Colab 不创建 `.venv`。不要在 Notebook 中直接运行默认 `make train-colab-large`，因为 Makefile 默认使用本地 `.venv/bin/python`。

Notebook 内部的 `run()` 会用流式方式转发子进程输出，避免 Colab 长时间只显示一条命令而看不到脚本进度。

### 第 3 步：应用存储配置

训练脚本始终使用这些项目内路径：

```text
data/raw/open_chinese
data/processed/char_qijue
outputs/runs/qijue_colab_large
```

Notebook 会根据 `USE_GOOGLE_DRIVE` 决定它们背后的实际存储位置：

| 模式 | 行为 |
| --- | --- |
| `USE_GOOGLE_DRIVE=True` | 建立符号链接，写入 Google Drive |
| `USE_GOOGLE_DRIVE=False` | 创建本地目录，写入 Colab 临时盘 |

如果在同一个 Colab Runtime 中切换模式，第 3 步会重新应用配置。临时盘模式会移除旧的 Drive 符号链接，再创建本地目录。

单元格输出会明确显示：

```text
OK Drive link: ...
```

或者：

```text
OK temporary local path: ...
```

### 第 4 步：检查 GPU

Notebook 会运行：

```bash
nvidia-smi
```

并检查：

```python
torch.cuda.is_available()
```

必须看到：

```text
CUDA available: True
```

否则说明没有切到 GPU Runtime。

### 第 5 步：下载语料

下载命令：

```bash
python src/scripts/download_open_chinese_poetry.py \
  --out-dir data/raw/open_chinese \
  --start-volume 1 \
  --end-volume 370 \
  --workers 16 \
  --skip-errors
```

保存位置由第 3 步的存储模式决定。Drive 模式下会直接写入 Drive；临时模式下写入 Colab 本地盘。

下载阶段应该看到类似输出：

```text
[ok  ]   1/370 volume_001.json items=...
[skip]   2/370 volume_002.json
[fail]   3/370 volume_003.json ...
```

如果文件已经存在，会显示 `[skip]`，这是正常现象。

### 第 6 步：构建数据集

构建命令：

```bash
python src/scripts/build_poetry_collection_dataset.py \
  --raw-dir data/raw/open_chinese \
  --out-dir data/processed/char_qijue \
  --style 七言绝句 \
  --dynasty 唐,宋
```

输出文件：

```text
train.bin
val.bin
meta.json
dataset_report.json
```

### 第 7 步：启动训练

训练命令：

```bash
python -u src/train_pretrain.py \
  --config configs/pretrain_colab_large.yaml \
  --progress plain
```

`--progress plain` 会禁用 `tqdm` 动态进度条，改成普通文本日志。Colab 对 `tqdm` 控制字符支持不稳定，普通文本更容易观察状态。

典型输出：

```text
[eval]   step=0      estimating loss (40 batches × train/val)...
[eval]   step=0      train=...  val=...  best=...  tok/s=...
[train]     50/6000    0.8%  loss=...  avg=...  tok/s=...  ETA ...
[sample] step=250    ...
```

如果保存模式是 Drive，checkpoint 会自动写入 Drive。如果保存模式是临时盘，checkpoint 只会保存在本次 Colab Runtime。

恢复训练时，`max_optimizer_steps` 表示总目标 step，而不是“从 checkpoint 之后再训练多少 step”。例如从 `ckpt_step_001001.pt` 恢复，目标仍然是 `6000`，日志会显示类似：

```text
[train]   1050/6000   17.5%  loss=...  avg=...  tok/s=...  ETA ...
```

为了更直观展示模型从随机字符到诗歌结构的变化，训练早期会更密集地保存 sample；1000 step 后回到常规采样间隔。

### 第 8 步：采样与评估

训练完成后运行采样和评估：

```bash
python src/sample_regulated.py ...
python src/scripts/evaluate_generation.py ...
python src/scripts/plot_loss.py ...
python src/scripts/make_comprehensive_report.py ...
```

输出包括：

```text
generation_eval.json
generation_eval.md
metrics.png
demo_report.md
comprehensive_eval.md
```

### 第 9 步：查看产物

Notebook 会检查关键文件是否存在：

```text
ckpt_final.pt
ckpt_best.pt
metrics.jsonl
metrics.png
samples/
demo_report.md
comprehensive_eval.md
generation_eval.md
```

## 4. 断点恢复

只有 Drive 模式适合跨会话恢复训练。

Colab 断开后重新打开 Notebook，依次运行：

1. 第 0 步：确认 `USE_GOOGLE_DRIVE=True`。
2. 第 1 步：挂载 Drive。
3. 第 2 步：拉取代码。
4. 第 3 步：应用存储配置。
5. 第 4 步：检查 GPU。
6. 第 7 步：启动训练。

第 7 步会自动扫描：

```text
outputs/runs/qijue_colab_large/ckpt_step_*.pt
```

并从最新 checkpoint 恢复。

也可以手动恢复：

```bash
python -u src/train_pretrain.py \
  --config configs/pretrain_colab_large.yaml \
  --resume outputs/runs/qijue_colab_large/ckpt_step_003000.pt \
  --progress plain
```

## 5. 快速试跑

如果只想验证流程：

1. 将 `USE_GOOGLE_DRIVE=False`。
2. 临时把 `configs/pretrain_colab_large.yaml` 中的训练步数调小：

```yaml
train:
  max_optimizer_steps: 200
```

这只适合验证流程，不适合作为正式训练结果。

## 6. 常见问题

### 6.1 必须使用 Google Drive 吗

不必须。Drive 是推荐模式，不是强制要求。完整训练建议使用 Drive；快速试跑可以使用 Colab 临时盘。

### 6.2 怎么确认当前写到哪里

看第 3 步输出：

```text
OK Drive link: ...
```

表示写到 Drive。

```text
OK temporary local path: ...
```

表示写到 Colab 临时盘。

第 7 步也会打印：

```text
Storage mode
Run directory
```

### 6.3 看不到 tqdm 进度条

这是预期行为。Colab 推荐使用：

```bash
--progress plain
```

训练会输出普通文本日志，而不是动态进度条。

### 6.4 step 0 等很久

step 0 会先跑一次 train/val loss 评估。Colab 大规格配置默认 `eval_batches=40`，需要计算训练集和验证集各 40 个 batch。等待结束后会打印 `[eval]` 结果。

### 6.5 Drive 空间不够

可以删除旧的中间 checkpoint，只保留：

```text
ckpt_best.pt
ckpt_final.pt
最近一个 ckpt_step_*.pt
```

不要删除：

```text
metrics.jsonl
run_config.json
samples/
```

这些文件用于复盘训练过程和生成报告。

### 6.6 下载语料失败

可以降低并行度：

```python
OPEN_CHINESE_WORKERS = 8
```

然后重新运行下载单元格。已有文件会复用，不需要从头开始。
