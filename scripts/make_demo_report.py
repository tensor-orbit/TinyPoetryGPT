"""根据 Tiny PoetryGPT run 目录生成轻量 markdown 报告。"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path


def make_demo_report(run_dir: str | Path, out: str | Path | None = None) -> Path:
    """用 markdown 汇总 metrics、checkpoint 和 sample。"""
    path = Path(run_dir)
    if not path.exists():
        raise FileNotFoundError(f"Run directory not found: {path}")
    metrics_path = path / "metrics.jsonl"
    records = []
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    checkpoints = sorted(p.name for p in path.glob("*.pt"))
    samples = sorted((path / "samples").glob("*.md")) if (path / "samples").exists() else []
    sample_text = samples[-1].read_text(encoding="utf-8") if samples else "No samples found."
    generation_eval = path / "generation_eval.md"
    eval_text = generation_eval.read_text(encoding="utf-8") if generation_eval.exists() else ""
    output = Path(out) if out else path / "demo_report.md"
    parts = [
        "# Tiny PoetryGPT Demo Report",
        "",
        "## Environment",
        "",
        f"- Python: {platform.python_version()}",
        f"- Platform: {platform.platform()}",
        "",
        "## Metrics",
        "",
    ]
    if records:
        first = records[0]
        last = records[-1]
        parts.extend(
            [
                f"- First step: {first.get('step', first.get('iter'))} train={first.get('train_loss')} val={first.get('val_loss')}",
                f"- Last step: {last.get('step', last.get('iter'))} train={last.get('train_loss')} val={last.get('val_loss')}",
            ]
        )
    else:
        parts.append("- No metrics found.")
    parts.extend(["", "## Checkpoints", ""])
    if checkpoints:
        parts.extend(f"- {name}" for name in checkpoints)
    else:
        parts.append("- No checkpoints found.")
    if eval_text:
        parts.extend(["", "## Generation Evaluation", "", eval_text])
    parts.extend(["", "## Latest Sample", "", sample_text])
    output.write_text("\n".join(parts), encoding="utf-8")
    return output


def main() -> None:
    """命令行报告生成入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    print(make_demo_report(args.run_dir, args.out))


if __name__ == "__main__":
    main()
