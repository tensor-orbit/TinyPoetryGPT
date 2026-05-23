"""数据加载基础设施。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_meta(processed_dir: str | Path) -> dict[str, Any]:
    """读取处理后数据集的元信息。"""
    meta_path = Path(processed_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src/scripts/build_char_dataset.py first.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_bin(path: Path, dtype_name: str) -> np.ndarray:
    """读取二进制 token id 文件。"""
    dtype = np.uint16 if dtype_name == "uint16" else np.uint32
    if not path.exists():
        raise FileNotFoundError(f"Missing token file: {path}")
    return np.memmap(path, dtype=dtype, mode="r")


def get_batch(
    data: np.ndarray,
    token_block_size: int,
    token_block_batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机采样 token block，用于下一个 token 预测。

    处理后的数据集是一条长的字符 id 数组。因此这里的 batch 不是诗歌列表，
    而是 `token_block_batch_size` 段随机切片，每段有 `token_block_size`
    个 id：

    - `x`：当前 token，shape 为 `(token_block_batch_size, token_block_size)`
    - `y`：右移一位后的下一个 token，shape 与 `x` 相同
    """
    high = len(data) - token_block_size - 1
    if high <= 0:
        raise ValueError(
            f"Dataset has {len(data)} tokens but block_size is {token_block_size}; build more data or reduce block_size"
        )
    starts = torch.randint(high, (token_block_batch_size,))
    x_np = np.stack(
        [np.asarray(data[int(i) : int(i) + token_block_size], dtype=np.int64) for i in starts]
    )
    y_np = np.stack(
        [
            np.asarray(data[int(i) + 1 : int(i) + 1 + token_block_size], dtype=np.int64)
            for i in starts
        ]
    )
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    return x, y
