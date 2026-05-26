"""构建只对答案部分计算 loss 的字符级 SFT 数据集。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_poetry_collection_dataset import (  # noqa: E402
    extract_clauses,
    format_regulated_body,
    iter_poems,
    parse_csv_filter,
    should_keep_poem,
)
from training.dataset import load_meta  # noqa: E402


@dataclass(frozen=True)
class SFTExample:
    """一条 SFT 训练样本。"""

    prompt: str
    response: str
    source: str


def build_structured_prompt(
    style: str,
    dynasty: str,
    author: str,
    title: str,
) -> str:
    """构造和七绝预训练一致的结构化 prompt。"""
    return (
        "<|poem|>\n"
        f"体裁：{style}\n"
        f"朝代：{dynasty}\n"
        f"作者：{author}\n"
        f"题目：{title}\n"
        "正文：\n"
    )


def build_theme_prompt(
    theme: str,
    style: str,
    mood: str,
    keywords: list[str] | str,
) -> str:
    """构造示例科技诗使用的主题 prompt。"""
    if isinstance(keywords, list):
        keyword_text = "，".join(str(item) for item in keywords)
    else:
        keyword_text = str(keywords)
    return (
        "<|poem|>\n"
        f"主题：{theme}\n"
        f"风格：{style}\n"
        f"情绪：{mood}\n"
        f"关键词：{keyword_text}\n"
        "正文：\n"
    )


def normalize_response(text: str) -> str:
    """确保答案以结束标记收尾。"""
    body = str(text).strip()
    if not body:
        return ""
    if "<|end|>" in body:
        return body[: body.index("<|end|>") + len("<|end|>")]
    return f"{body}\n<|end|>"


def examples_from_poetry_collection(
    raw_dir: str | Path,
    style: str,
    dynasty: str | None,
    collection: str | None,
    limit: int,
    exclude_noisy: bool,
) -> list[SFTExample]:
    """从 open-chinese 体裁过滤结果构造题目到正文的 SFT 样本。"""
    dynasty_filter = parse_csv_filter(dynasty)
    collection_filter = parse_csv_filter(collection)
    examples: list[SFTExample] = []
    seen_bodies: set[str] = set()
    for poem in iter_poems(raw_dir):
        keep, _reason = should_keep_poem(
            poem,
            style=style,
            dynasty_filter=dynasty_filter,
            collection_filter=collection_filter,
            exclude_noisy=exclude_noisy,
        )
        if not keep:
            continue
        clauses = extract_clauses(poem.content)
        body = format_regulated_body(clauses)
        normalized_body = "".join(clauses)
        if normalized_body in seen_bodies:
            continue
        seen_bodies.add(normalized_body)
        examples.append(
            SFTExample(
                prompt=build_structured_prompt(
                    style=style,
                    dynasty=poem.dynasty,
                    author=poem.author,
                    title=poem.title,
                ),
                response=normalize_response(body),
                source="open-chinese",
            )
        )
        if limit > 0 and len(examples) >= limit:
            break
    return examples


def example_from_json_record(record: dict[str, Any]) -> SFTExample:
    """把 JSONL 记录转换为 SFT 样本。

    支持两类格式：
    - `{"prompt": "...", "response": "..."}`
    - `{"theme": "...", "style": "...", "mood": "...", "keywords": [...], "body": "..."}`
    """
    if "prompt" in record and "response" in record:
        return SFTExample(
            prompt=str(record["prompt"]),
            response=normalize_response(str(record["response"])),
            source=str(record.get("source", "jsonl")),
        )
    if "body" not in record:
        raise ValueError("JSONL record must contain prompt/response or body")
    return SFTExample(
        prompt=build_theme_prompt(
            theme=str(record.get("theme", "自然")),
            style=str(record.get("style", "七言绝句")),
            mood=str(record.get("mood", "闲适")),
            keywords=record.get("keywords", ""),
        ),
        response=normalize_response(str(record["body"])),
        source=str(record.get("source", "jsonl")),
    )


def examples_from_jsonl(paths: list[Path]) -> list[SFTExample]:
    """读取一个或多个 JSONL SFT 数据文件。"""
    examples: list[SFTExample] = []
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            examples.append(example_from_json_record(record))
    return examples


def encode_known(text: str, stoi: dict[str, int]) -> tuple[list[int], int]:
    """按固定词表编码，返回 token ids 和 OOV 字符数量。"""
    ids: list[int] = []
    oov = 0
    for char in text:
        if char in stoi:
            ids.append(int(stoi[char]))
        else:
            oov += 1
    return ids, oov


def make_supervised_arrays(
    examples: list[SFTExample],
    stoi: dict[str, int],
    block_size: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """把 SFT 样本转换为固定长度 input/target 数组。"""
    input_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    dropped_too_long = 0
    dropped_too_short = 0
    total_chars = 0
    total_oov = 0
    source_counts: dict[str, int] = {}

    for example in examples:
        prompt_ids, prompt_oov = encode_known(example.prompt, stoi)
        response_ids, response_oov = encode_known(example.response, stoi)
        total_chars += len(example.prompt) + len(example.response)
        total_oov += prompt_oov + response_oov
        if len(prompt_ids) == 0 or len(response_ids) == 0:
            dropped_too_short += 1
            continue
        full_ids = prompt_ids + response_ids
        if len(full_ids) < 2:
            dropped_too_short += 1
            continue
        if len(full_ids) > block_size + 1:
            dropped_too_long += 1
            continue

        # x 预测 y。只有 y 对应 response 字符的位置参与 loss。
        x_ids = full_ids[:-1]
        y_ids = full_ids[1:]
        target_start = max(0, len(prompt_ids) - 1)
        masked_targets = [
            token_id if index >= target_start else -1 for index, token_id in enumerate(y_ids)
        ]

        x = np.full((block_size,), pad_id, dtype=np.uint16)
        y = np.full((block_size,), -1, dtype=np.int32)
        x[: len(x_ids)] = np.asarray(x_ids, dtype=np.uint16)
        y[: len(masked_targets)] = np.asarray(masked_targets, dtype=np.int32)
        input_rows.append(x)
        target_rows.append(y)
        source_counts[example.source] = source_counts.get(example.source, 0) + 1

    if not input_rows:
        raise ValueError("No SFT examples left after filtering")
    report = {
        "num_raw_examples": len(examples),
        "num_kept_examples": len(input_rows),
        "num_dropped_too_long": dropped_too_long,
        "num_dropped_too_short": dropped_too_short,
        "oov_chars": total_oov,
        "total_chars": total_chars,
        "oov_ratio": total_oov / max(1, total_chars),
        "source_counts": source_counts,
    }
    return np.stack(input_rows), np.stack(target_rows), report


def split_arrays(
    input_ids: np.ndarray,
    target_ids: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按样本维度切分 SFT train/val。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    indices = list(range(len(input_ids)))
    random.Random(seed).shuffle(indices)
    if len(indices) == 1:
        val_indices = train_indices = indices
    else:
        val_count = max(1, int(round(len(indices) * val_ratio)))
        val_count = min(val_count, len(indices) - 1)
        val_indices = indices[:val_count]
        train_indices = indices[val_count:]
    return (
        input_ids[train_indices],
        target_ids[train_indices],
        input_ids[val_indices],
        target_ids[val_indices],
    )


def build_sft_dataset(
    out_dir: str | Path,
    vocab_meta: str | Path,
    block_size: int,
    raw_dir: str | Path | None = None,
    jsonl_paths: list[Path] | None = None,
    style: str = "七言绝句",
    dynasty: str | None = "唐,宋",
    collection: str | None = None,
    limit: int = 0,
    val_ratio: float = 0.05,
    seed: int = 1337,
    exclude_noisy: bool = True,
    max_oov_ratio: float = 0.05,
) -> dict[str, Any]:
    """构建 SFT 数据集并写入 train.npz / val.npz / meta.json。"""
    vocab_meta_path = Path(vocab_meta)
    if vocab_meta_path.name == "meta.json":
        meta = load_meta(vocab_meta_path.parent)
    else:
        meta = json.loads(vocab_meta_path.read_text(encoding="utf-8"))
    stoi = {str(key): int(value) for key, value in meta["stoi"].items()}
    pad_char = "\n" if "\n" in stoi else next(iter(stoi))
    pad_id = stoi[pad_char]

    examples: list[SFTExample] = []
    if raw_dir is not None:
        examples.extend(
            examples_from_poetry_collection(
                raw_dir=raw_dir,
                style=style,
                dynasty=dynasty,
                collection=collection,
                limit=limit,
                exclude_noisy=exclude_noisy,
            )
        )
    if jsonl_paths:
        examples.extend(examples_from_jsonl(jsonl_paths))
    if not examples:
        raise ValueError("No SFT input source provided")

    inputs, targets, report = make_supervised_arrays(
        examples=examples,
        stoi=stoi,
        block_size=block_size,
        pad_id=pad_id,
    )
    if report["oov_ratio"] > max_oov_ratio:
        raise ValueError(
            "SFT data contains too many out-of-vocabulary characters: "
            f"{report['oov_ratio']:.2%}. Rebuild pretraining vocab with these characters "
            "or reduce the SFT dataset."
        )

    train_x, train_y, val_x, val_y = split_arrays(
        inputs,
        targets,
        val_ratio=val_ratio,
        seed=seed,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path / "train.npz", input_ids=train_x, target_ids=train_y)
    np.savez_compressed(out_path / "val.npz", input_ids=val_x, target_ids=val_y)

    sft_meta = dict(meta)
    sft_meta["data_stats"] = {
        **dict(meta.get("data_stats", {})),
        "task": "sft",
        "block_size": block_size,
        "train_examples": int(len(train_x)),
        "val_examples": int(len(val_x)),
        "loss_mask": "response_only",
    }
    sft_meta["sft"] = report | {
        "train_examples": int(len(train_x)),
        "val_examples": int(len(val_x)),
        "block_size": block_size,
        "pad_id": int(pad_id),
        "pad_char": pad_char,
    }
    (out_path / "meta.json").write_text(
        json.dumps(sft_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_path / "sft_report.json").write_text(
        json.dumps(sft_meta["sft"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sft_meta["sft"]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--vocab-meta", type=Path, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--jsonl", type=Path, action="append", default=[])
    parser.add_argument("--style", default="七言绝句")
    parser.add_argument("--dynasty", default="唐,宋")
    parser.add_argument("--collection", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--allow-noisy", action="store_true")
    parser.add_argument("--max-oov-ratio", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    report = build_sft_dataset(
        out_dir=args.out_dir,
        vocab_meta=args.vocab_meta,
        block_size=args.block_size,
        raw_dir=args.raw_dir,
        jsonl_paths=args.jsonl,
        style=args.style,
        dynasty=args.dynasty,
        collection=args.collection,
        limit=args.limit,
        val_ratio=args.val_ratio,
        seed=args.seed,
        exclude_noisy=not args.allow_noisy,
        max_oov_ratio=args.max_oov_ratio,
    )
    print(
        "[sft-data] "
        f"kept={report['num_kept_examples']:,}/{report['num_raw_examples']:,} "
        f"train={report['train_examples']:,} val={report['val_examples']:,} "
        f"oov={report['oov_ratio']:.2%} report={Path(args.out_dir) / 'sft_report.json'}"
    )


if __name__ == "__main__":
    main()
