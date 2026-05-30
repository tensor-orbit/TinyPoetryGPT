# SFT Pipeline Guide

## Quick Start (Single Round)

```bash
# 1. Build SFT dataset
python src/scripts/build_sft_dataset.py \
  --out-dir data/processed/sft_myrun \
  --vocab-meta data/processed/meta.json \
  --block-size 128 \
  --raw-dir data/raw/open_chinese \
  --style 七言绝句

# 2. Train
python src/train_sft.py --config configs/sft_qijue_medium.yaml
```

## Full 6-Round Pipeline (as in blog article)

### Prerequisites
- Pretrained checkpoint at `outputs/runs/qijue_colab_large/ckpt_best.pt` (29M params, 8L×512E)
- SFT base data at `data/processed/sft_qijue/` (78k examples)

### Round 1: Weakness-Driven Oversampling
```bash
# Analyze model weaknesses
python src/scripts/analyze_sft_weakness.py

# Build augmented dataset (weak themes 3x oversampled)
python src/scripts/build_augmented_sft.py

# Train (2000 steps, LR 2e-5)
python src/train_sft.py --config configs/sft_round1_oversample.yaml
```

### Round 2: Continue Training
```bash
# From round 1 best checkpoint, same data, lower LR
python src/train_sft.py --config configs/sft_round2_continue.yaml
```

### Round 3: Targeted Classic Poems
```bash
# Build targeted dataset (classic poems for hardest themes)
python src/scripts/build_targeted_sft.py

# Train (1000 steps, LR 5e-6)
python src/train_sft.py --config configs/sft_round3_targeted.yaml
```

### Rounds 4-6: Tech Poetry
```bash
# Write tech poems in data/sft_examples/tech_poems.jsonl
# Build tech dataset (various ratios tried, final: 47% tech)
# See build_targeted_sft.py for dataset mixing pattern

# Final round: from step 199 of previous run, 55% tech, LR 2e-5
python src/train_sft.py --config configs/sft_round6_tech_final.yaml
```

### Evaluate
```bash
# Compare pretrain vs SFT across rich prompts
python src/scripts/eval_sft_quality.py \
  --pre outputs/runs/qijue_colab_large/ckpt_best.pt \
  --sft outputs/runs/qijue_sft_tech_r6/ckpt_final.pt
```

## Key Design Decisions

### Response-only Loss
SFT only computes loss on the response (poem body) tokens. Prompt positions are masked with `ignore_index=-1`:

```python
# In build_sft_dataset.py make_supervised_arrays()
target_start = max(0, len(prompt_ids) - 1)
masked_targets = [
    token_id if index >= target_start else -1
    for index, token_id in enumerate(y_ids)
]
```

### Prompt Format
ALL SFT data must use the same format as pretraining:
```
<|poem|>
体裁：七言绝句
朝代：唐/宋/今
作者：<author>
题目：<title>
正文：
```

### Dataset Construction
SFT data is stored as `.npz` arrays:
- `input_ids`: (n_samples, block_size) uint16 — model input
- `target_ids`: (n_samples, block_size) int32 — training target, -1 for masked positions

### Oversampling Strategy
For targeted augmentation, identify samples by keyword matching on 题目, then replicate:
```python
if theme in WEAK_THEMES:
    augmented_indices.extend(indices * OVERSAMPLE_FACTOR)
```
