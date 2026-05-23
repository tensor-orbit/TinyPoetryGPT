"""采样相关测试。"""

from __future__ import annotations

from pathlib import Path

import torch

from model import GPT, GPTConfig
from sample import build_prompt, decode_ids, encode_text, generate_text, truncate_after_end
from train_pretrain import write_sample


def test_generate_length() -> None:
    """generate 会追加指定数量的新 token。"""
    config = GPTConfig(vocab_size=16, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (1, 4))
    out = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=5)
    assert out.shape == (1, 9)


def test_prompt_encode_skips_unknowns() -> None:
    """prompt 编码会跳过未知字符，并保留 fallback。"""
    stoi = {"A": 0, "\n": 1}
    ids = encode_text("ABC", stoi)
    assert ids == [0]
    assert encode_text("中文", stoi) == [1]


def test_decode_ids() -> None:
    """解码文本使用字符串 key 的 itos 元信息。"""
    assert decode_ids([0, 1], {"0": "春", "1": "风"}) == "春风"


def test_truncate_after_end() -> None:
    """默认采样输出只保留第一首诗。"""
    prompt = "<|poem|>\n正文：\n"
    text = prompt + "春风。\n<|end|>\n<|poem|>\n正文：\n夏雨。"
    assert truncate_after_end(text, prompt) == prompt + "春风。\n<|end|>"


def test_checkpoint_generate_text(tmp_path: Path) -> None:
    """sample.py 可以加载小型 checkpoint 并生成文本。"""
    config = GPTConfig(vocab_size=4, block_size=8, n_layer=1, n_head=1, n_embd=8, dropout=0.0)
    model = GPT(config)
    vocab = {
        "vocab_size": 4,
        "stoi": {"\n": 0, "A": 1, "B": 2, "C": 3},
        "itos": {"0": "\n", "1": "A", "2": "B", "3": "C"},
        "special_tokens": [],
        "data_stats": {},
    }
    ckpt = {
        "model": model.state_dict(),
        "optimizer": {},
        "model_config": config.to_dict(),
        "train_config": {},
        "step": 0,
        "best_val_loss": 0.0,
        "vocab": vocab,
        "rng_state": {},
    }
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(ckpt, ckpt_path)
    text = generate_text(ckpt_path, build_prompt(prompt="ABC"), max_new_tokens=3, top_k=2)
    assert len(text) >= 3


def test_training_sample_uses_chinese_prompt_and_truncates(tmp_path: Path) -> None:
    """训练过程样例使用中文 prompt，并只保留第一首诗。"""
    chars = sorted(set("<|poem|><|end|>\n主题：自然风格七言绝句情绪闲适关键词山月正文春。夏"))
    stoi = {char: index for index, char in enumerate(chars)}
    vocab = {
        "stoi": stoi,
        "itos": {str(index): char for char, index in stoi.items()},
    }
    config = GPTConfig(vocab_size=len(chars), block_size=32, n_layer=1, n_head=1, n_embd=12, dropout=0.0)
    model = GPT(config)
    out = write_sample(
        tmp_path / "sample.md",
        model,
        vocab,
        "cpu",
        0,
        {"max_new_tokens": 8, "temperature": 1.0, "top_k": 5},
    )
    assert "Transformer" not in out
    assert out.count("<|poem|>") <= 1
