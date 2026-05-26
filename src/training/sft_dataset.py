"""SFT 数据加载与 batch 采样。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.dataset import load_meta


def load_sft_arrays(
    processed_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取 SFT 数据集。

    SFT 数据与预训练不同：每条样本已经被 padding 到固定 block size。
    `input_ids` 是模型输入；`target_ids` 中 prompt 和 padding 位置会被置为
    `-1`，模型 loss 会通过 ignore_index 跳过这些位置，只学习答案部分。
    """
    directory = Path(processed_dir)
    meta = load_meta(directory)
    train_path = directory / "train.npz"
    val_path = directory / "val.npz"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing SFT files in {directory}; run src/scripts/build_sft_dataset.py first."
        )
    train = np.load(train_path)
    val = np.load(val_path)
    return (
        train["input_ids"],
        train["target_ids"],
        val["input_ids"],
        val["target_ids"],
        meta,
    )


def get_sft_batch(
    input_ids: np.ndarray,
    target_ids: np.ndarray,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机抽取一批 SFT 样本。

    返回：
    - `x` shape: `(batch_size, block_size)`
    - `y` shape: `(batch_size, block_size)`，prompt/pad 位置为 `-1`
    """
    if len(input_ids) == 0:
        raise ValueError("SFT dataset is empty")
    if len(input_ids) != len(target_ids):
        raise ValueError("input_ids and target_ids must have the same length")
    indices = torch.randint(len(input_ids), (batch_size,))
    batch_x = np.asarray(input_ids[indices.numpy()], dtype=np.int64)
    batch_y = np.asarray(target_ids[indices.numpy()], dtype=np.int64)
    return torch.from_numpy(batch_x).to(device), torch.from_numpy(batch_y).to(device)
