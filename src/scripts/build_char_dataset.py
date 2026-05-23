"""从 TXT 和 JSONL 文件构建字符级 Tiny PoetryGPT 数据集。"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import opencc

_T2S = opencc.OpenCC("t2s")

SPECIAL_TOKENS = ["<|poem|>", "<|end|>"]
MIN_CHINESE_CHARS = 8
MAX_BODY_CHARS = 512


@dataclass(frozen=True)
class PoemSample:
    """转换为训练文本之前的标准化诗歌样本。"""

    theme: str
    style: str
    mood: str
    body: str
    keywords: tuple[str, ...] = ()
    source: str = ""


def clean_text(text: str) -> str:
    """对诗歌文本做最小、可读的清洗。包含繁→简转换。"""
    text = _T2S.convert(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    replacements = {
        ",": "，",
        ".": "。",
        "?": "？",
        "!": "！",
        ";": "；",
        ":": "：",
        "(": "（",
        ")": "）",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    noise_patterns = ["版权所有", "版权", "广告", "扫码", "公众号", "转载请"]
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if any(pattern in stripped for pattern in noise_patterns):
            continue
        lines.append(stripped)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chinese_char_count(text: str) -> int:
    """统计文本中的 CJK 中文字符数量。"""
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def invalid_char_ratio(text: str) -> float:
    """估算文本中不在 MVP 字符白名单内的字符比例。"""
    if not text:
        return 1.0
    allowed = re.compile(r"[\u4e00-\u9fffA-Za-z0-9\s，。！？；：、“”‘’（）《》<>|/\-_,.?!;:()\[\]]")
    invalid = sum(1 for ch in text if not allowed.match(ch))
    return invalid / max(1, len(text))


def infer_style(body: str) -> str:
    """根据行数和每行长度粗略推断古诗风格。"""
    lines = [line.strip("，。！？；： ") for line in body.splitlines() if line.strip()]
    lengths = [chinese_char_count(line) for line in lines]
    if len(lines) == 4 and lengths and all(4 <= n <= 6 for n in lengths):
        return "五言绝句"
    if len(lines) == 4 and lengths and all(6 <= n <= 8 for n in lengths):
        return "七言绝句"
    if len(lines) == 8 and lengths and all(4 <= n <= 6 for n in lengths):
        return "五言律诗"
    if len(lines) == 8 and lengths and all(6 <= n <= 8 for n in lengths):
        return "七言律诗"
    return "古风"


def infer_theme(body: str) -> str:
    """为没有标签的古诗粗略推断主题。"""
    rules = [
        ("自然", "山月风雨花鸟春秋水云"),
        ("离别", "别愁泪归梦乡思"),
        ("家国", "君国城关战马"),
        ("雅趣", "酒琴书茶梅竹"),
    ]
    for theme, chars in rules:
        if any(ch in body for ch in chars):
            return theme
    return "自然"


def normalize_for_dedupe(text: str) -> str:
    """移除标点和空白，用于去重判断。"""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def format_poem(sample: PoemSample) -> str:
    """把样本转换为统一训练 prompt 格式。"""
    keywords = "，".join(sample.keywords)
    return (
        "<|poem|>\n"
        f"主题：{sample.theme}\n"
        f"风格：{sample.style}\n"
        f"情绪：{sample.mood}\n"
        f"关键词：{keywords}\n"
        "正文：\n"
        f"{sample.body}\n"
        "<|end|>"
    )


def read_jsonl(path: Path) -> list[PoemSample]:
    """从一个 JSONL 文件读取带标签的技术诗样本。"""
    samples: list[PoemSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            missing = [key for key in ["theme", "style", "mood", "body"] if not item.get(key)]
            if missing:
                raise ValueError(f"Missing required keys {missing} in {path}:{line_number}")
            keywords = item.get("keywords") or []
            if isinstance(keywords, str):
                keywords = [part.strip() for part in keywords.split(",") if part.strip()]
            body = clean_text(str(item["body"]))
            samples.append(
                PoemSample(
                    theme=str(item["theme"]).strip(),
                    style=str(item["style"]).strip(),
                    mood=str(item["mood"]).strip(),
                    keywords=tuple(str(keyword).strip() for keyword in keywords if str(keyword).strip()),
                    body=body,
                    source=str(item.get("source", path.name)),
                )
            )
    return samples


def read_txt(path: Path) -> list[PoemSample]:
    """读取按空行分隔的无标签古诗文本。"""
    text = clean_text(path.read_text(encoding="utf-8"))
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    samples: list[PoemSample] = []
    for block in blocks:
        body = clean_text(block)
        samples.append(
            PoemSample(
                theme=infer_theme(body),
                style=infer_style(body),
                mood="闲适",
                keywords=(),
                body=body,
                source=path.name,
            )
        )
    return samples


def read_raw_samples(raw_dir: str | Path) -> list[PoemSample]:
    """读取目录中所有支持的原始数据文件。"""
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Raw directory not found: {directory}")
    samples: list[PoemSample] = []
    for path in sorted(directory.glob("*.jsonl")):
        samples.extend(read_jsonl(path))
    for path in sorted(directory.glob("*.txt")):
        samples.extend(read_txt(path))
    if not samples:
        raise ValueError(f"No .jsonl or .txt samples found in {directory}")
    return samples


def is_regulated(body: str) -> bool:
    """判断诗体是否规整：每半句必须恰好 5 或 7 个汉字。"""
    halves = re.split(r"[，。！？；、\n]", body)
    for half in halves:
        chars = re.findall(r"[一-鿿]", half)
        if chars and len(chars) not in (5, 7):
            return False
    return bool(halves)


def filter_samples(
    samples: Iterable[PoemSample],
    regulated_only: bool = False,
) -> tuple[list[PoemSample], dict[str, Any]]:
    """过滤非法和重复样本，同时收集数据报告统计。"""
    kept: list[PoemSample] = []
    seen_exact: set[str] = set()
    seen_normalized: set[str] = set()
    report: dict[str, Any] = {
        "num_raw_samples": 0,
        "num_kept_samples": 0,
        "num_dropped_too_short": 0,
        "num_dropped_too_long": 0,
        "num_dropped_invalid": 0,
        "num_dropped_irregular": 0,
        "num_duplicates": 0,
        "warnings": [],
    }
    for sample in samples:
        report["num_raw_samples"] += 1
        body = clean_text(sample.body)
        if chinese_char_count(body) < MIN_CHINESE_CHARS:
            report["num_dropped_too_short"] += 1
            continue
        if len(body) > MAX_BODY_CHARS:
            report["num_dropped_too_long"] += 1
            continue
        if invalid_char_ratio(body) > 0.2:
            report["num_dropped_invalid"] += 1
            continue
        if regulated_only and not is_regulated(body):
            report["num_dropped_irregular"] += 1
            continue
        normalized = normalize_for_dedupe(body)
        if body in seen_exact or normalized in seen_normalized:
            report["num_duplicates"] += 1
            continue
        for line in body.splitlines():
            if len(line) > 80:
                report["warnings"].append(f"Long line in {sample.source}: {line[:40]}...")
        seen_exact.add(body)
        seen_normalized.add(normalized)
        kept.append(
            PoemSample(
                theme=sample.theme,
                style=sample.style,
                mood=sample.mood,
                keywords=sample.keywords,
                body=body,
                source=sample.source,
            )
        )
    report["num_kept_samples"] = len(kept)
    if not kept:
        raise ValueError("No samples left after filtering")
    return kept, report


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    """构建确定性的字符级 stoi/itos 字典。"""
    chars = sorted(set(text))
    stoi = {ch: idx for idx, ch in enumerate(chars)}
    itos = {idx: ch for ch, idx in stoi.items()}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """把文本编码为字符 id。"""
    return [stoi[ch] for ch in text]


def decode(ids: Iterable[int], itos: dict[int | str, str]) -> str:
    """把字符 id 解码回文本。"""
    return "".join(itos[int(idx)] if int(idx) in itos else itos[str(int(idx))] for idx in ids)


def split_samples(
    samples: list[PoemSample],
    val_ratio: float,
    seed: int,
) -> tuple[list[PoemSample], list[PoemSample]]:
    """打乱并划分样本；样本足够时至少保留一个验证样本。"""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, shuffled
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def build_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.05,
    seed: int = 1337,
    regulated_only: bool = False,
) -> dict[str, Any]:
    """根据原始样本构建 train/val bin 文件和元信息。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_samples = read_raw_samples(raw_dir)
    samples, report = filter_samples(raw_samples, regulated_only=regulated_only)
    train_samples, val_samples = split_samples(samples, val_ratio=val_ratio, seed=seed)

    train_text = "\n".join(format_poem(sample) for sample in train_samples) + "\n"
    val_text = "\n".join(format_poem(sample) for sample in val_samples) + "\n"
    full_text = train_text + val_text
    stoi, itos = build_vocab(full_text)
    train_ids = np.array(encode(train_text, stoi), dtype=np.uint16)
    val_ids = np.array(encode(val_text, stoi), dtype=np.uint16)
    train_ids.tofile(out_path / "train.bin")
    val_ids.tofile(out_path / "val.bin")

    counter = Counter(full_text)
    report.update(
        {
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
            "vocab_size": len(stoi),
            "top_50_chars": counter.most_common(50),
        }
    )
    meta = {
        "vocab_size": len(stoi),
        "itos": {str(idx): ch for idx, ch in itos.items()},
        "stoi": stoi,
        "special_tokens": SPECIAL_TOKENS,
        "dtype": "uint16",
        "data_stats": {
            "num_samples": len(samples),
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
        },
    }
    (out_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_path / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with .jsonl/.txt files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for processed files")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=1337, help="Shuffle seed")
    parser.add_argument("--quiet", action="store_true", help="Print a single-line summary")
    parser.add_argument("--json-report", action="store_true", help="Print full dataset report JSON")
    parser.add_argument("--regulated-only", action="store_true", help="Keep only 五言/七言 regulated verse")
    return parser.parse_args()


def format_dataset_summary(report: dict[str, Any], out_dir: str | Path) -> str:
    """把数据构建报告压缩成适合终端阅读的摘要。"""
    out_path = Path(out_dir)
    return (
        "\n"
        "Dataset Summary\n"
        "───────────────\n"
        f"raw samples:      {report['num_raw_samples']:,}\n"
        f"kept samples:     {report['num_kept_samples']:,}\n"
        f"duplicates:       {report['num_duplicates']:,}\n"
        f"dropped:          short={report['num_dropped_too_short']:,}, long={report['num_dropped_too_long']:,}, invalid={report['num_dropped_invalid']:,}, irregular={report.get('num_dropped_irregular', 0):,}\n"
        f"train/val tokens: {report['train_tokens']:,} / {report['val_tokens']:,}\n"
        f"vocab size:       {report['vocab_size']:,}\n"
        f"output:           {out_path}\n"
        f"report:           {out_path / 'dataset_report.json'}\n"
    )


def format_dataset_summary_line(report: dict[str, Any], out_dir: str | Path) -> str:
    """把数据构建报告压缩成一行，适合 Makefile 默认输出。"""
    return (
        "[data] "
        f"kept={report['num_kept_samples']:,}/{report['num_raw_samples']:,} "
        f"train={report['train_tokens']:,} val={report['val_tokens']:,} "
        f"vocab={report['vocab_size']:,} "
        f"report={Path(out_dir) / 'dataset_report.json'}"
    )


def main() -> None:
    """命令行数据构建入口。"""
    args = parse_args()
    report = build_dataset(args.raw_dir, args.out_dir, args.val_ratio, args.seed, args.regulated_only)
    if args.json_report:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.quiet:
        print(format_dataset_summary_line(report, args.out_dir))
    else:
        print(format_dataset_summary(report, args.out_dir))


if __name__ == "__main__":
    main()
