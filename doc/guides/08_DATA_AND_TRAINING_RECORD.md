# 数据下载与训练验证记录

本文档归档可复现的数据下载命令，以及 2026-05-19 这轮 CPU smoke 训练后的验证情况。

## 数据来源

- 来源仓库：`jackeygao/chinese-poetry`
- 默认 URL：`https://raw.githubusercontent.com/jackeygao/chinese-poetry/master/json/poet.tang.0.json`
- 数据文件：唐诗 JSON，字段包含 `author`、`title`、`paragraphs`、`id`
- 许可说明：来源仓库 README 标注 MIT license；本项目只将下载命令和转换脚本入库，不提交原始大数据文件。

## 下载与转换命令

推荐使用项目脚本：

```bash
python scripts/download_classical_poems.py \
  --out data/raw/classical_poems.txt \
  --shards 10 \
  --limit 10000
```

等价的手工命令记录如下：

```bash
curl -L --fail \
  -o /tmp/poet.tang.0.json \
  https://raw.githubusercontent.com/jackeygao/chinese-poetry/master/json/poet.tang.0.json

python -c "import json, pathlib; data=json.load(open('/tmp/poet.tang.0.json', encoding='utf-8')); poems=[]; [poems.append('\\n'.join([p.strip() for p in item.get('paragraphs', []) if p.strip()])) for item in data if item.get('paragraphs')]; pathlib.Path('data/raw/classical_poems.txt').write_text('\\n\\n'.join(poems)+'\\n', encoding='utf-8'); print(f'wrote {len(poems)} poems')"
```

## 数据构建命令与结果

命令：

```bash
python scripts/build_char_dataset.py \
  --raw-dir data/raw \
  --out-dir /tmp/poetry_processed \
  --val-ratio 0.05 \
  --seed 1337
```

结果：

```text
num_raw_samples: 1000
num_kept_samples: 980
num_dropped_too_short: 1
num_dropped_too_long: 0
num_dropped_invalid: 0
num_duplicates: 19
train_tokens: 92668
val_tokens: 5045
vocab_size: 3330
```

检查命令：

```bash
python scripts/inspect_dataset.py --processed-dir /tmp/poetry_processed
```

检查输出摘要：

```text
processed_dir: /tmp/poetry_processed
vocab_size: 3330
num_samples: 980
train_tokens: 92668
val_tokens: 5045
duplicates: 19
```

## 训练命令与结果

命令：

```bash
python train_pretrain.py --config configs/smoke_test.yaml
```

配置说明：

- 设备：CPU
- 模型：2 layers, 2 heads, 64 embedding dim
- block size：64
- max steps：20
- eval interval：5

训练日志摘要：

```text
step 0:  train_loss=8.1024  val_loss=8.1050
step 5:  train_loss=7.6799  val_loss=7.6488
step 10: train_loss=7.2861  val_loss=7.3403
step 15: train_loss=7.0239  val_loss=7.0968
```

输出目录：

```text
outputs/runs/smoke/
```

生成文件包括：

```text
ckpt_final.pt
ckpt_step_000000.pt
ckpt_step_000010.pt
metrics.jsonl
samples/
```

## 采样验证

命令：

```bash
python sample.py \
  --ckpt outputs/runs/smoke/ckpt_final.pt \
  --theme 自然 \
  --style 七言绝句 \
  --mood 闲适 \
  --max-new-tokens 80
```

观察：

- 命令可正常加载 checkpoint 并输出文本。
- 20 step smoke 模型只用于链路验证，生成质量仍然随机，存在重复字符、特殊标记混入和主题漂移。
- loss 有下降趋势，说明数据构建、模型 forward/backward、optimizer、checkpoint 和 sampling 链路可用。

## 版本控制策略

- `data/raw/classical_poems.txt` 是下载生成的原始数据，不建议提交。
- `/tmp/poetry_processed` 是临时处理产物，不提交。
- `outputs/runs/smoke/` 中 checkpoint、metrics、samples 和图片是训练产物，不提交。

## 2026-05-19 扩大数据后的可行训练记录

目标：把数据量从 1000 首扩大到 10000 首，并训练到输出能稳定形成中文诗行和 `<|end|>` 结束标记。

下载命令：

```bash
python scripts/download_classical_poems.py \
  --out data/raw/classical_poems.txt \
  --shards 10 \
  --limit 10000
```

数据构建命令：

```bash
python scripts/build_char_dataset.py \
  --raw-dir data/raw \
  --out-dir /tmp/poetry_classical_processed \
  --val-ratio 0.05 \
  --seed 1337
```

数据构建结果：

```text
num_raw_samples: 10000
num_kept_samples: 9792
num_dropped_too_short: 2
num_dropped_too_long: 18
num_dropped_invalid: 2
num_duplicates: 186
train_tokens: 1070044
val_tokens: 56445
vocab_size: 6000
```

训练命令：

```bash
python train_pretrain.py --config configs/classical_cpu_feasible.yaml
python train_pretrain.py --config configs/classical_cpu_feasible.yaml \
  --resume outputs/runs/classical_cpu_feasible/ckpt_final.pt
python train_pretrain.py --config configs/classical_cpu_feasible.yaml \
  --resume outputs/runs/classical_cpu_feasible/ckpt_final.pt
```

训练配置：

- 设备：CPU
- 模型：2 layers, 2 heads, 96 embedding dim
- block size：96
- token-block batch size：16，不代表一次输入 16 首诗
- 累计训练：约 2400 optimizer steps，约 3.45 estimated epochs
- 输出目录：`outputs/runs/classical_cpu_feasible/`

术语说明：

- `step`：一次 optimizer update。
- `token_block_batch_size`：每个 micro-batch 随机抽多少段 token block。
- `token_block_size`：每段 token block 的长度。
- `estimated_epoch`：按 `step * token_block_batch_size * token_block_size * gradient_accumulation_steps / train_tokens` 折算出的估计 epoch，不是严格遍历每首诗一遍。

loss 摘要：

```text
step 0:    train_loss=8.7175  val_loss=8.7180
step 800:  final checkpoint after first run
step 1600: train_loss=3.1979  val_loss=3.2404
step 2400: train_loss=2.9495  val_loss=3.1540
```

验证命令：

```bash
python sample.py \
  --ckpt outputs/runs/classical_cpu_feasible/ckpt_final.pt \
  --theme 自然 \
  --style 古风 \
  --mood 闲适 \
  --keywords "" \
  --temperature 0.75 \
  --top-k 80 \
  --max-new-tokens 120 \
  --seed 99
```

可行样例：

```text
<|poem|>
主题：自然
风格：古风
情绪：闲适
关键词：
正文：
少年年歲歲，故人去何時。
日夕多暮雪，春風猶在空。
空城猶欲語，江月出長煙。
<|end|>
```

验收判断：

- 可加载 checkpoint 并稳定采样。
- 输出已有中文诗行、换行、中文标点和 `<|end|>` 结束结构。
- 内容仍有重复和语义松散，适合作为 MVP demo，不适合作为高质量诗歌模型。
- 质量提升主要依赖更好的数据分布、更少重复样本、更合适的模型规模和更充分的训练步数。
