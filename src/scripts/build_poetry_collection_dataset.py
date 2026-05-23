"""从 open-chinese/poetry-collection 构建体裁专用字符级数据集。"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_char_dataset import build_vocab, clean_text, encode  # noqa: E402

STYLE_TO_SHAPE = {
    "五言绝句": (4, 5),
    "七言绝句": (4, 7),
    "五言律诗": (8, 5),
    "七言律诗": (8, 7),
}
NOISY_PATTERN = re.compile(r"[□�\[\]（）(){}【】]")
CHINESE_PATTERN = re.compile(r"[\u3400-\u9fff]")
PUNCT_SPLIT_PATTERN = re.compile(r"[，。！？；、\n\r]+")


@dataclass(frozen=True)
class CollectionPoem:
    """open-chinese 诗歌记录的内部表示。"""

    uuid: str
    title: str
    author: str
    dynasty: str
    content: str
    collection: str = ""


def read_volume(path: str | Path) -> list[CollectionPoem]:
    """读取单个 volume JSON 文件。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list: {path}")
    poems: list[CollectionPoem] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        info = item.get("collection_info") or {}
        collection = info.get("collection", "") if isinstance(info, dict) else ""
        poems.append(
            CollectionPoem(
                uuid=str(item.get("uuid", "")).strip(),
                title=str(item.get("title", "")).strip(),
                author=str(item.get("author", "")).strip(),
                dynasty=str(item.get("dynasty", "")).strip(),
                content=str(item.get("content", "")).strip(),
                collection=str(collection).strip(),
            )
        )
    return poems


def read_collection(raw_dir: str | Path) -> list[CollectionPoem]:
    """读取目录下全部 open-chinese 分卷。"""
    directory = Path(raw_dir)
    paths = sorted(directory.glob("volume_*.json"))
    if not paths:
        raise FileNotFoundError(f"No volume_*.json files found in {directory}")
    poems: list[CollectionPoem] = []
    for path in paths:
        poems.extend(read_volume(path))
    return poems


def chinese_chars(text: str) -> list[str]:
    """提取文本中的中文字符。"""
    return CHINESE_PATTERN.findall(text)


def extract_clauses(content: str) -> list[str]:
    """按标点和换行切分诗句半句，只保留中文字符。"""
    cleaned = clean_text(content)
    clauses: list[str] = []
    for part in PUNCT_SPLIT_PATTERN.split(cleaned):
        chars = chinese_chars(part)
        if chars:
            clauses.append("".join(chars))
    return clauses


def classify_style(content: str) -> str:
    """根据半句数量和字数判断常见近体诗体裁。"""
    clauses = extract_clauses(content)
    for style, (line_count, line_chars) in STYLE_TO_SHAPE.items():
        if len(clauses) == line_count and all(len(clause) == line_chars for clause in clauses):
            return style
    return "古风"


def format_regulated_body(clauses: list[str]) -> str:
    """把半句格式化为每句一行的近体诗正文。"""
    lines = []
    for index, clause in enumerate(clauses):
        punct = "。" if index % 2 == 1 else "，"
        lines.append(f"{clause}{punct}")
    return "\n".join(lines)


def format_training_text(poem: CollectionPoem, style: str, body: str) -> str:
    """把诗歌记录转换为预训练文本。"""
    return (
        "<|poem|>\n"
        f"体裁：{style}\n"
        f"朝代：{poem.dynasty}\n"
        f"作者：{poem.author}\n"
        f"题目：{poem.title}\n"
        "正文：\n"
        f"{body}\n"
        "<|end|>"
    )


def parse_csv_filter(value: str | None) -> set[str]:
    """解析命令行中的逗号分隔过滤项。"""
    if not value:
        return set()
    return {part.strip() for part in value.split(",") if part.strip()}


def should_keep_poem(
    poem: CollectionPoem,
    style: str,
    dynasty_filter: set[str],
    collection_filter: set[str],
    exclude_noisy: bool,
) -> tuple[bool, str]:
    """判断诗歌是否进入目标数据集，并返回丢弃原因。"""
    if dynasty_filter and poem.dynasty not in dynasty_filter:
        return False, "dynasty"
    if collection_filter and poem.collection not in collection_filter:
        return False, "collection"
    if exclude_noisy and NOISY_PATTERN.search(poem.content):
        return False, "noisy"
    actual_style = classify_style(poem.content)
    if actual_style != style:
        return False, "style"
    return True, ""


def split_texts(
    texts: list[str],
    val_ratio: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """打乱文本样本并切分 train/val。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    shuffled = list(texts)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def build_poetry_collection_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    style: str = "七言绝句",
    dynasty: str | None = "唐,宋",
    collection: str | None = None,
    val_ratio: float = 0.05,
    seed: int = 1337,
    exclude_noisy: bool = True,
) -> dict[str, Any]:
    """构建体裁专用字符级数据集。"""
    if style not in STYLE_TO_SHAPE:
        raise ValueError(f"Unsupported style: {style}")
    poems = read_collection(raw_dir)
    dynasty_filter = parse_csv_filter(dynasty)
    collection_filter = parse_csv_filter(collection)
    kept_texts: list[str] = []
    seen_bodies: set[str] = set()
    drop_reasons: Counter[str] = Counter()
    style_counter: Counter[str] = Counter()
    dynasty_counter: Counter[str] = Counter()
    collection_counter: Counter[str] = Counter()

    for poem in poems:
        actual_style = classify_style(poem.content)
        style_counter[actual_style] += 1
        dynasty_counter[poem.dynasty or ""] += 1
        collection_counter[poem.collection or ""] += 1
        keep, reason = should_keep_poem(
            poem,
            style=style,
            dynasty_filter=dynasty_filter,
            collection_filter=collection_filter,
            exclude_noisy=exclude_noisy,
        )
        if not keep:
            drop_reasons[reason] += 1
            continue
        clauses = extract_clauses(poem.content)
        body = format_regulated_body(clauses)
        normalized_body = "".join(chinese_chars(body))
        if normalized_body in seen_bodies:
            drop_reasons["duplicate"] += 1
            continue
        seen_bodies.add(normalized_body)
        kept_texts.append(format_training_text(poem, style, body))

    if not kept_texts:
        raise ValueError("No poems left after filtering")

    train_texts, val_texts = split_texts(kept_texts, val_ratio=val_ratio, seed=seed)
    train_text = "\n".join(train_texts) + "\n"
    val_text = "\n".join(val_texts) + "\n"
    full_text = train_text + val_text
    stoi, itos = build_vocab(full_text)
    train_ids = np.array(encode(train_text, stoi), dtype=np.uint16)
    val_ids = np.array(encode(val_text, stoi), dtype=np.uint16)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(out_path / "train.bin")
    val_ids.tofile(out_path / "val.bin")

    report: dict[str, Any] = {
        "source": "open-chinese/poetry-collection",
        "num_raw_samples": len(poems),
        "num_kept_samples": len(kept_texts),
        "target_style": style,
        "dynasty_filter": sorted(dynasty_filter),
        "collection_filter": sorted(collection_filter),
        "drop_reasons": dict(drop_reasons),
        "style_distribution": dict(style_counter.most_common()),
        "dynasty_distribution": dict(dynasty_counter.most_common(30)),
        "collection_distribution": dict(collection_counter.most_common(30)),
        "train_tokens": int(train_ids.size),
        "val_tokens": int(val_ids.size),
        "vocab_size": len(stoi),
    }
    meta = {
        "vocab_size": len(stoi),
        "itos": {str(idx): ch for idx, ch in itos.items()},
        "stoi": stoi,
        "special_tokens": ["<|poem|>", "<|end|>"],
        "dtype": "uint16",
        "data_stats": {
            "num_samples": len(kept_texts),
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
            "target_style": style,
        },
    }
    (out_path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def format_report_line(report: dict[str, Any], out_dir: str | Path) -> str:
    """输出适合 Makefile 的单行摘要。"""
    return (
        "[poetry-collection] "
        f"style={report['target_style']} kept={report['num_kept_samples']:,}/{report['num_raw_samples']:,} "
        f"train={report['train_tokens']:,} val={report['val_tokens']:,} "
        f"vocab={report['vocab_size']:,} report={Path(out_dir) / 'dataset_report.json'}"
    )


def iter_poems(raw_dir: str | Path) -> Iterable[CollectionPoem]:
    """惰性返回目录下全部诗歌记录，供审计脚本复用。"""
    for path in sorted(Path(raw_dir).glob("volume_*.json")):
        yield from read_volume(path)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/open_chinese"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/char_qijue"))
    parser.add_argument("--style", default="七言绝句", choices=sorted(STYLE_TO_SHAPE))
    parser.add_argument("--dynasty", default="唐,宋", help="Comma separated dynasty filter; empty means all")
    parser.add_argument("--collection", default="", help="Comma separated collection filter")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--allow-noisy", action="store_true")
    parser.add_argument("--json-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    report = build_poetry_collection_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        style=args.style,
        dynasty=args.dynasty,
        collection=args.collection,
        val_ratio=args.val_ratio,
        seed=args.seed,
        exclude_noisy=not args.allow_noisy,
    )
    if args.json_report:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report_line(report, args.out_dir))


if __name__ == "__main__":
    main()
