"""检查处理后的 Tiny PoetryGPT 数据集目录。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect_dataset(processed_dir: str | Path) -> str:
    """返回适合人阅读的数据集摘要。"""
    path = Path(processed_dir)
    meta_path = path / "meta.json"
    report_path = path / "dataset_report.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    lines = [
        f"processed_dir: {path}",
        f"vocab_size: {meta['vocab_size']}",
        f"num_samples: {meta.get('data_stats', {}).get('num_samples', 'unknown')}",
        f"train_tokens: {meta.get('data_stats', {}).get('train_tokens', 'unknown')}",
        f"val_tokens: {meta.get('data_stats', {}).get('val_tokens', 'unknown')}",
    ]
    if report:
        lines.append(f"duplicates: {report.get('num_duplicates', 0)}")
        top_chars = report.get("top_50_chars", [])[:10]
        lines.append(f"top_chars: {top_chars}")
    return "\n".join(lines)


def main() -> None:
    """命令行数据集检查入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, required=True)
    args = parser.parse_args()
    print(inspect_dataset(args.processed_dir))


if __name__ == "__main__":
    main()
