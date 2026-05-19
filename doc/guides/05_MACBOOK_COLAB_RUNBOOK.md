# MacBook 与 Colab 运行手册

## 1. 目标

同一套 Tiny PoetryGPT 代码需要支持：

- MacBook 本地训练：用于教学、调试、低成本演示
- Colab 云端训练：用于更大模型、更长训练、CUDA 对比

## 2. 环境矩阵

| 环境 | 设备 | 用途 |
|---|---|---|
| MacBook | MPS / CPU | MVP、调试、快速验证 |
| Colab Free/Pro | CUDA GPU | 放大训练、速度对比 |
| CPU | 无 GPU | 单元测试、smoke test |

## 3. MacBook 环境

### 3.1 创建环境

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2 检查 PyTorch MPS

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("mps available:", torch.backends.mps.is_available())
print("cuda available:", torch.cuda.is_available())
PY
```

### 3.3 构建数据

```bash
python scripts/build_char_dataset.py \
  --raw-dir data/raw \
  --out-dir data/processed \
  --val-ratio 0.05
```

### 3.4 启动训练

```bash
python train_pretrain.py --config configs/pretrain_char_tiny.yaml
```

### 3.5 采样

```bash
python sample.py \
  --ckpt outputs/runs/mac_tiny/ckpt_final.pt \
  --theme Transformer \
  --style 七言绝句 \
  --mood 星空感 \
  --keywords 注意力,查询,键值,向量
```

## 4. Colab 环境

### 4.1 推荐 Notebook 步骤

```python
!git clone <your-repo-url>
%cd tiny-poetry-gpt
!pip install -r requirements.txt
```

### 4.2 检查 CUDA

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
```

### 4.3 上传或挂载数据

方式一：上传到 repo 的 `data/raw/`

方式二：挂载 Google Drive：

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4.4 构建数据

```bash
python scripts/build_char_dataset.py \
  --raw-dir data/raw \
  --out-dir data/processed \
  --val-ratio 0.05
```

### 4.5 启动训练

```bash
python train_pretrain.py --config configs/poetry_char_colab.yaml
```

## 5. 建议训练配置

### 5.1 MacBook Tiny

```yaml
run_name: mac_tiny
model:
  n_layer: 4
  n_head: 4
  n_embd: 256
data:
  block_size: 256
train:
  token_block_batch_size: 32
  gradient_accumulation_steps: 4
  max_optimizer_steps: 10000
runtime:
  device: auto
  dtype: float32
```

### 5.2 Colab Small

```yaml
run_name: colab_small
model:
  n_layer: 6
  n_head: 6
  n_embd: 384
data:
  block_size: 256
train:
  token_block_batch_size: 64
  gradient_accumulation_steps: 4
  max_optimizer_steps: 30000
runtime:
  device: auto
  dtype: float16
```

## 6. 对比实验设计

同一段生成输入：

```text
<|poem|>
主题：Transformer
风格：七言绝句
情绪：星空感
关键词：注意力, 查询, 键值, 向量
正文：
```

对比：

- MacBook step 0 / 500 / 2000 / final
- Colab step 0 / 2000 / 10000 / final
- temperature 0.5 / 0.8 / 1.2
- top_k 20 / 50 / 100

## 7. 需要记录的数据

每次训练记录：

```text
环境：MacBook / Colab
芯片/GPU：
内存/显存：
模型参数量：
数据 token 数：
batch size：
gradient accumulation：
block size：
max steps：
总训练时间：
tokens/sec：
final train loss：
final val loss：
样例输出：
```

## 8. 常见问题

### 8.1 MPS 报错

处理策略：

- 先切 CPU 跑 smoke test
- 降低 batch size
- 关闭 mixed precision
- 检查 PyTorch 版本

### 8.2 CUDA OOM

处理策略：

- 降低 batch size
- 增加 gradient accumulation
- 降低 block_size
- 降低 n_embd / n_layer
- 减少 eval_batches

### 8.3 loss 不下降

排查：

- 数据是否为空
- vocab 是否异常
- x/y 是否错位
- learning rate 是否过高
- 是否忘记 `optimizer.step()`
- 是否没有 `model.train()`

### 8.4 生成全是重复

排查：

- 训练不足
- 数据重复过高
- temperature 过低
- top_k 过小
- 模型过拟合
