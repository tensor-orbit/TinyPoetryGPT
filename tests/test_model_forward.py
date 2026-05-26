"""模型 forward 相关测试。"""

from __future__ import annotations

import torch

from model import GPT, GPTConfig


def test_forward_shape_and_loss() -> None:
    """GPT 返回符合预期形状的 logits 和 loss。"""
    config = GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (2, config.block_size))
    y = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, loss = model(x, y)
    assert logits.shape == (2, config.block_size, config.vocab_size)
    assert loss is not None
    assert loss.item() > 0


def test_backward_cpu() -> None:
    """小模型可以在 CPU 上反向传播。"""
    config = GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (2, config.block_size))
    y = torch.randint(0, config.vocab_size, (2, config.block_size))
    _logits, loss = model(x, y)
    assert loss is not None
    loss.backward()
    assert any(param.grad is not None for param in model.parameters())


def test_forward_without_targets() -> None:
    """推理时 targets 是可选的。"""
    config = GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (1, 4))
    logits, loss = model(x)
    assert logits.shape == (1, 4, config.vocab_size)
    assert loss is None


def test_loss_ignores_masked_targets() -> None:
    """SFT 可以把 prompt 位置 target 置为 -1 跳过 loss。"""
    config = GPTConfig(vocab_size=12, block_size=6, n_layer=1, n_head=1, n_embd=12, dropout=0.0)
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (1, config.block_size))
    y = torch.randint(0, config.vocab_size, (1, config.block_size))
    y[:, :3] = -1
    _logits, loss = model(x, y)
    assert loss is not None
    assert loss.item() > 0
