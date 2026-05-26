"""SFT 数据构建与 batch 采样测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_char_dataset import build_vocab
from scripts.build_sft_dataset import build_sft_dataset
from training.sft_dataset import get_sft_batch, load_sft_arrays


def write_vocab_meta(path: Path, text: str) -> None:
    """写入最小 vocab meta。"""
    stoi, itos = build_vocab(text)
    meta = {
        "vocab_size": len(stoi),
        "stoi": stoi,
        "itos": {str(index): char for index, char in itos.items()},
        "special_tokens": ["<|poem|>", "<|end|>"],
        "dtype": "uint16",
        "data_stats": {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def test_build_sft_jsonl_masks_prompt_tokens(tmp_path: Path) -> None:
    """SFT 数据只在答案部分保留 target，prompt 部分为 -1。"""
    record = {
        "theme": "GPU",
        "style": "五言绝句",
        "mood": "热血",
        "keywords": ["万核", "矩阵"],
        "body": "万核燃深夜，\n矩阵起长风。",
    }
    jsonl = tmp_path / "sft.jsonl"
    jsonl.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    vocab_text = (
        "<|poem|>\n主题：GPU\n风格：五言绝句\n情绪：热血\n关键词：万核，矩阵\n"
        "正文：\n万核燃深夜，\n矩阵起长风。\n<|end|>"
    )
    meta_path = tmp_path / "base" / "meta.json"
    write_vocab_meta(meta_path, vocab_text)
    out_dir = tmp_path / "sft"

    report = build_sft_dataset(
        out_dir=out_dir,
        vocab_meta=meta_path,
        block_size=64,
        jsonl_paths=[jsonl],
        val_ratio=0.5,
    )

    assert report["num_kept_examples"] == 1
    train_x, train_y, val_x, val_y, meta = load_sft_arrays(out_dir)
    assert train_x.shape == (1, 64)
    assert val_x.shape == (1, 64)
    assert np.any(train_y == -1)
    assert np.any(train_y >= 0)
    assert meta["data_stats"]["loss_mask"] == "response_only"

    xb, yb = get_sft_batch(train_x, train_y, batch_size=1, device="cpu")
    assert xb.shape == yb.shape == (1, 64)


def test_sft_builder_rejects_high_oov_ratio(tmp_path: Path) -> None:
    """SFT 数据包含太多词表外字符时给出明确错误。"""
    jsonl = tmp_path / "sft.jsonl"
    jsonl.write_text(
        json.dumps({"prompt": "<|poem|>\n正文：\n", "response": "春X"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    meta_path = tmp_path / "base" / "meta.json"
    write_vocab_meta(meta_path, "<|poem|>\n正文：\n春风。\n<|end|>")

    with pytest.raises(ValueError, match="out-of-vocabulary"):
        build_sft_dataset(
            out_dir=tmp_path / "sft",
            vocab_meta=meta_path,
            block_size=32,
            jsonl_paths=[jsonl],
            max_oov_ratio=0.0,
        )
