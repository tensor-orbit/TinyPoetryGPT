# Tiny PoetryGPT

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-blue)](https://docs.pytest.org/)

</div>

A **8.7M-parameter** nanoGPT-style decoder-only Transformer trained from scratch to generate classical Chinese poetry (七言绝句). The entire pipeline — data preparation, pretraining, SFT fine-tuning — runs on a **single MacBook in 76 minutes**.

> [中文说明](README.zh-CN.md) | [Documentation](doc/00_INDEX.md) | [Contributing](CONTRIBUTING.md) | [Code of Conduct](CODE_OF_CONDUCT.md) | [Security](SECURITY.md)

## What This Is

Tiny PoetryGPT is a **minimal, inspectable language model training pipeline**. Every stage — from raw text to structured generation — is short enough to run on a laptop, examine, and iterate on.

It's designed for **learning and experimentation**, not production use. If you want to understand how a character-level GPT learns to write structured verse from scratch, this is the project for you.

## Key Results

Training a 8.7M-parameter model on 82,814 filtered Tang/Song dynasty seven-character quatrains:

| Step | Output (prompt: "题目：春雨") |
|------|--------|
| 0 | `皦闚侂绘滂坦旧脰滂滂…` |
| 500 | `小里不笑高，三年无人归看。` |
| 2000 | `三城柳树不知家，百丈烟泉万里门。` |
| 5000 | `雨起春衣又复新，故人摇落满江城。…` |
| 9750 | `风雨吹垂日日寒，日来无语自凄凄。…` (best val loss: 1.98) |

## Quick Start

```bash
git clone git@github.com:tensor-orbit/TinyPoetryGPT.git
cd TinyPoetryGPT
make init
source .venv/bin/activate

# CPU smoke test — verify the pipeline works end-to-end
make train-smoke
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt \
  --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风
```

## Pipeline Overview

```
Download Raw Data  →  Filter & Tokenize  →  Pretrain  →  Evaluate  →  SFT Fine-tune
make download-        make data-qijue       make train    make         make train-sft
open-chinese                                                 evaluate
```

| Stage | Command | Input | Output | Validation |
|-------|---------|-------|--------|------------|
| Download | `make download-open-chinese` | — | `data/raw/open_chinese/` | File count = expected volumes |
| Build dataset | `make data-qijue` | Raw JSON volumes | `data/processed/char_qijue/` | Vocab = 7,908 chars; ~7M train tokens |
| Pretrain | `make train` | Tokenized dataset | `outputs/runs/<run>/` | Val loss 9.0 → 1.98; coherent quatrains |
| Evaluate | `make evaluate` | Checkpoint | Evaluation report | Format accuracy, repetition rate, nearest-neighbor similarity |
| SFT | `make train-sft` | Pretrained checkpoint | `outputs/runs/<sft-run>/` | Response loss ↓; weak-theme / tech-keyword coverage ↑ |

## Training Configurations

| Configuration | Command | Parameters | Runtime | Device |
|--------------|---------|------------|---------|--------|
| Smoke test | `make train-smoke` | ~0.4M | < 2 min | CPU |
| MPS medium | `make train` | ~5M | ~30 min | MacBook MPS |
| MPS large | `make train-mps-large` | ~8.7M | ~76 min | MacBook MPS |
| Colab large | `make train-colab-large` | ~29M | ~2-3 hours | T4 GPU |

### Full Training

```bash
# Download data from open-chinese/poetry-collection (MIT license)
# OPEN_CHINESE_END=20 for a quick subset; END=370 for the full dataset
make download-open-chinese OPEN_CHINESE_END=20 OPEN_CHINESE_WORKERS=8

# Audit data distribution
make inspect-open-chinese

# Filter: 370k poems → 83k Tang/Song seven-character quatrains
make data-qijue

# Train
make train-mps-large

# Structured sampling
make sample-qijue

# Compare MacBook vs Colab results
make train-colab-large
make compare-runs
```

## Response-Only SFT

Pretraining learns next-token prediction — prompt text is not a reliable control signal. SFT uses **response-only loss**: the model sees the prompt as context, but gradient signals come exclusively from the response tokens.

```
input:  <|poem|> ... 题目：春雨 正文：春风...
target: -1 -1 -1 ...          春 风 ...
```

```bash
# Minimal SFT smoke test
make train-sft-smoke

# Full SFT pipeline
make data-sft-qijue
make train-sft
```

The repository preserves six rounds of SFT experiment configurations reproducing the accompanying blog series:

| Round | Config | Strategy | Key Action |
|-------|--------|----------|------------|
| 1 | `sft_round1_oversample.yaml` | Oversample weak themes | ×3 for 唱和/赠送/怀古/寺庙 |
| 2 | `sft_round2_continue.yaml` | Continue SFT | Lower LR, same data |
| 3 | `sft_round3_targeted.yaml` | Anchor reinforcement | ×5–10 for classic poems (赤壁/乌衣巷) |
| 6 | `sft_round6_tech_final.yaml` | Cross-domain injection | 90 tech-themed poems, 47% sample weight |

## Project Structure

```
configs/          YAML experiment configs (pretrain + SFT rounds)
data/             Built-in examples + (gitignored) raw & processed datasets
doc/              Design docs, dataset spec, SFT pipeline guide, debug logs
notebooks/        Colab training notebook
src/
  model/          GPT config & decoder-only Transformer
  scripts/        Data building, evaluation, plotting, comparison scripts
  training/       Training utilities (dataset, checkpoint, device)
tests/            Unit tests
outputs/          (gitignored) Training artifacts
```

## Related Articles

This repository is the code and experiment companion to a five-part technical blog series (in Chinese). All core data — loss curves, sampling comparisons, overfitting charts, SFT round records — comes from actual training runs in this repo:

1. From gibberish to poetry — character-level pretraining over 10,000 steps
2. Understanding training logs — gradient accumulation, loss signals, checkpoint strategy
3. Data shapes the model — filtering 370k poems to 83k quatrains; mixed-genre overfitting experiments
4. Fixing weak spots with SFT — per-sample diagnosis, oversampling, and anchor reinforcement
5. Cross-domain injection — six rounds from total failure to 8/8 tech keyword hits

## Development

```bash
PYTHONPYCACHEPREFIX=tmp/pycache .venv/bin/python -m compileall src tests
.venv/bin/ruff check .
.venv/bin/pytest
```

## Data & License

- `data/examples/` — Small built-in samples
- [`open-chinese/poetry-collection`](https://github.com/open-chinese/poetry-collection) — MIT licensed Tang/宋 poetry corpus
- Tech-themed poems — author-written, SFT-only

This project is [MIT licensed](./LICENSE).

## Boundaries

- Character-level tokenizer (no BPE)
- Single-device training (no distributed)
- Educational scope — not a production poetry generator
- Small models may repeat, drift from format, or memorize training samples
- Prompting is not a reliable control mechanism at this scale
- Checkpoints, `.bin` files, and training outputs are not committed

## Citation

```bibtex
@misc{tiny-poetry-gpt,
  author = {Tensor Orbit},
  title = {Tiny PoetryGPT},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/tensor-orbit/TinyPoetryGPT}
}
```
