"""设备选择相关的基础设施。"""

from __future__ import annotations

import torch


def select_device(requested: str) -> str:
    """当配置为 auto 时，按 cuda > mps > cpu 的优先级选择设备。"""
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but not available")
    return requested
