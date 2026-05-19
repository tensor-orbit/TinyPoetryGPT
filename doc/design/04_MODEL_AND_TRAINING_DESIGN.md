# 模型与训练设计：Tiny PoetryGPT

## 1. 模型目标

Tiny PoetryGPT 是一个 causal language model。

训练目标：

给定 token 序列：

```text
x_0, x_1, ..., x_t
```

预测下一个 token：

```text
x_{t+1}
```

损失函数：

```text
cross entropy loss
```

## 2. 模型结构

采用 nanoGPT 风格 decoder-only Transformer。

模块：

```text
token embedding
position embedding
N x Transformer Block
  LayerNorm
  Causal Self-Attention
  Residual
  LayerNorm
  MLP
  Residual
final LayerNorm
LM head
```

## 3. 模型配置

### 3.1 MacBook Tiny

```yaml
model:
  n_layer: 4
  n_head: 4
  n_embd: 256
  dropout: 0.1

data:
  block_size: 256

train:
  token_block_batch_size: 32
  gradient_accumulation_steps: 4
  max_optimizer_steps: 10000
```

目标：

- 快速跑通
- 适合讲解
- 适合 checkpoint evolution

### 3.2 Colab Small

```yaml
model:
  n_layer: 6
  n_head: 6
  n_embd: 384
  dropout: 0.1

data:
  block_size: 256

train:
  token_block_batch_size: 64
  gradient_accumulation_steps: 4
  max_optimizer_steps: 30000
```

目标：

- 更好生成质量
- 支持中等数据量
- 用于 MacBook vs Colab 对比

## 4. 训练循环

伪代码：

```python
for step in range(max_optimizer_steps):
    if step % eval_interval_optimizer_steps == 0:
        evaluate_train_val_loss()
        save_log()

    if step % checkpoint_interval_optimizer_steps == 0:
        save_checkpoint()

    if step % sample_interval_optimizer_steps == 0:
        generate_sample_outputs()

    for micro_step in range(gradient_accumulation_steps):
        x, y = get_batch("train")
        logits, loss = model(x, y)
        loss = loss / gradient_accumulation_steps
        loss.backward()

    clip_grad_norm()
    optimizer.step()
    optimizer.zero_grad()
    update_lr()
```

## 5. Batch 生成

从 `train.bin` / `val.bin` 中随机采样连续 token block。

```python
ix = torch.randint(len(data) - block_size, (token_block_batch_size,))
x = torch.stack([data[i:i+block_size] for i in ix])
y = torch.stack([data[i+1:i+1+block_size] for i in ix])
```

## 6. Optimizer

当前优化器：

```text
AdamW
learning_rate = 3e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
```

学习率 schedule：

- warmup
- cosine decay

当前实现使用固定 learning rate。

## 7. Device 策略

自动选择：

```python
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
```

默认：

- MacBook：`mps`
- Colab：`cuda`
- 测试：`cpu`

## 8. dtype 策略

当前建议：

```text
MacBook MPS: float32 first
Colab CUDA: float16 or bfloat16 optional
CPU: float32
```

当前不强制混合精度，避免增加调试成本。

## 9. Checkpoint 格式

每个 checkpoint 保存：

```python
{
  "model": model.state_dict(),
  "optimizer": optimizer.state_dict(),
  "model_config": asdict(config),
  "step": step,
  "best_val_loss": best_val_loss,
  "vocab": meta,
  "rng_state": ...,
}
```

命名：

```text
ckpt_step_000000.pt
ckpt_step_000500.pt
ckpt_step_002000.pt
ckpt_step_005000.pt
ckpt_final.pt
```

## 10. 日志格式

保存 `metrics.jsonl`：

```json
{"step":500,"epoch":0.42,"train_loss":2.31,"val_loss":2.45,"lr":0.0003,"time_sec":123,"tokens_per_sec":4567}
```

要求：

- 一行一个 JSON
- 便于绘制 loss 曲线
- 不依赖特定平台

## 11. 采样策略

支持：

- `temperature`
- `top_k`
- `max_new_tokens`
- `seed`

生成函数：

```python
model.generate(
    idx,
    max_new_tokens=200,
    temperature=0.8,
    top_k=50,
)
```

生成输入模板：

```text
<|poem|>
主题：{theme}
风格：{style}
情绪：{mood}
关键词：{keywords}
正文：
```

## 12. 采样输出保存

训练中自动保存：

```text
outputs/runs/{run_name}/samples/step_000500.md
```

格式：

```markdown
# Step 500

## Input

...

## Output

...
```

## 13. 评估指标

当前指标：

- train loss
- val loss
- tokens/sec
- samples

可选：

- perplexity = exp(loss)
- format success rate
- theme keyword hit rate

## 14. 格式成功率

简单规则：

```text
生成结果包含至少 4 行
至少 2 行以中文标点结尾
没有连续重复超过 6 个字符
包含主题或关键词之一
```

这不是严格诗歌评价，只用于 demo 辅助。

## 15. 常见失败模式

建议记录到训练日志或实验说明中：

- 重复字符
- 无限换行
- 技术词堆砌
- 诗歌格式崩坏
- 主题跑偏
- 训练集背诵
- val loss 上升

这些失败有助于定位数据、配置或采样策略问题。
