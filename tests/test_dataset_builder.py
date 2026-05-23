"""数据构建脚本测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.build_char_dataset import (
    build_dataset,
    build_vocab,
    clean_text,
    decode,
    encode,
    filter_samples,
    format_dataset_summary,
    format_dataset_summary_line,
    format_poem,
    read_raw_samples,
)


def test_clean_text_removes_html_and_urls() -> None:
    """基础清洗会移除 HTML 和 URL。"""
    text = clean_text("<p>春风</p>\nhttps://example.com\n明月")
    assert "<p>" not in text
    assert "http" not in text
    assert "春风" in text


def test_read_jsonl_and_txt(project_root: Path) -> None:
    """示例 JSONL 和 TXT 文件可以读成诗歌样本。"""
    samples = read_raw_samples(project_root / "data" / "examples")
    assert len(samples) >= 6
    assert any(sample.theme == "GPU" for sample in samples)
    assert any(sample.source.endswith(".txt") for sample in samples)


def test_filter_duplicates() -> None:
    """重复正文会被过滤。"""
    samples = read_raw_samples(Path("data/examples"))
    kept, report = filter_samples(samples + samples)
    assert report["num_duplicates"] >= len(samples)
    assert len(kept) >= 1


def test_format_and_vocab_roundtrip(project_root: Path) -> None:
    """格式化样本经过字符级编码/解码后保持不变。"""
    sample = read_raw_samples(project_root / "data" / "examples")[0]
    text = format_poem(sample)
    stoi, itos = build_vocab(text)
    ids = encode(text, stoi)
    assert decode(ids, itos) == text


def test_build_dataset_outputs(tmp_path: Path, project_root: Path) -> None:
    """数据构建器会写出 bin 文件和元信息。"""
    out_dir = tmp_path / "processed"
    report = build_dataset(project_root / "data" / "examples", out_dir, val_ratio=0.2, seed=7)
    assert report["num_kept_samples"] >= 3
    assert (out_dir / "train.bin").exists()
    assert (out_dir / "val.bin").exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert {"vocab_size", "itos", "stoi", "special_tokens", "data_stats"} <= set(meta)
    train = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(out_dir / "val.bin", dtype=np.uint16)
    assert train.size > 0
    assert val.size > 0


def test_format_dataset_summary() -> None:
    """数据构建摘要会隐藏 top chars 等冗长字段。"""
    report = {
        "num_raw_samples": 10,
        "num_kept_samples": 9,
        "num_duplicates": 1,
        "num_dropped_too_short": 0,
        "num_dropped_too_long": 0,
        "num_dropped_invalid": 0,
        "train_tokens": 100,
        "val_tokens": 20,
        "vocab_size": 30,
        "top_50_chars": [["风", 3]],
    }
    summary = format_dataset_summary(report, "data/processed")
    assert "Dataset Summary" in summary
    assert "top_50_chars" not in summary


def test_format_dataset_summary_line() -> None:
    """quiet 摘要会压缩成一行。"""
    report = {
        "num_raw_samples": 10,
        "num_kept_samples": 9,
        "train_tokens": 100,
        "val_tokens": 20,
        "vocab_size": 30,
    }
    summary = format_dataset_summary_line(report, "data/processed")
    assert summary.startswith("[data]")
    assert "\n" not in summary
    assert "report=data/processed/dataset_report.json" in summary
