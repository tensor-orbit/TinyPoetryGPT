"""模型 checkpoint 基础设施。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import GPT
from model.config import GPTConfig


def save_checkpoint(
    path: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    model_config: GPTConfig,
    train_config: dict[str, Any],
    step: int,
    best_val_loss: float,
    vocab: dict[str, Any],
) -> None:
    """保存可恢复训练的 checkpoint。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "train_config": train_config,
        "step": step,
        "best_val_loss": best_val_loss,
        "vocab": vocab,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    torch.save(ckpt, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """加载 checkpoint 文件。"""
    return torch.load(path, map_location=map_location, weights_only=False)
