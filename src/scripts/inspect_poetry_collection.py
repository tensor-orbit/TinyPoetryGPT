"""审计 open-chinese/poetry-collection 原始分卷数据。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_poetry_collection_dataset import classify_style, iter_poems  # noqa: E402


def inspect_collection(raw_dir: str | Path) -> dict[str, Any]:
    """统计诗歌数据集的基础分布。"""
    total = 0
    style_counter: Counter[str] = Counter()
    dynasty_counter: Counter[str] = Counter()
    author_counter: Counter[str] = Counter()
    collection_counter: Counter[str] = Counter()
    for poem in iter_poems(raw_dir):
        total += 1
        style_counter[classify_style(poem.content)] += 1
        dynasty_counter[poem.dynasty or ""] += 1
        author_counter[poem.author or ""] += 1
        collection_counter[poem.collection or ""] += 1
    if total == 0:
        raise ValueError(f"No poems found in {raw_dir}")
    return {
        "num_samples": total,
        "style_distribution": dict(style_counter.most_common()),
        "dynasty_distribution": dict(dynasty_counter.most_common(50)),
        "top_authors": dict(author_counter.most_common(50)),
        "top_collections": dict(collection_counter.most_common(50)),
    }


def format_summary(report: dict[str, Any]) -> str:
    """把审计报告压缩成终端摘要。"""
    lines = ["Poetry Collection Audit", "───────────────────────"]
    lines.append(f"samples: {report['num_samples']:,}")
    lines.append("styles:")
    for key, value in list(report["style_distribution"].items())[:8]:
        lines.append(f"  {key or '-'}: {value:,}")
    lines.append("dynasties:")
    for key, value in list(report["dynasty_distribution"].items())[:8]:
        lines.append(f"  {key or '-'}: {value:,}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/open_chinese"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    report = inspect_collection(args.raw_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_summary(report))


if __name__ == "__main__":
    main()
