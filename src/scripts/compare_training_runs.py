"""汇总多个训练 run，用于对比 MacBook MPS 和 Colab CUDA。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 指标文件。"""
    metrics_path = Path(path)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    records = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No metrics records in {metrics_path}")
    return records


def load_json(path: Path) -> dict[str, Any]:
    """读取 JSON 文件；不存在时返回空字典。"""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def format_seconds(seconds: float | int | None) -> str:
    """把秒数格式化为紧凑时间。"""
    if seconds is None:
        return "-"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def summarize_run(run_dir: str | Path, label: str | None = None) -> dict[str, Any]:
    """从 run 目录中提取训练速度、loss 和可选生成质量。"""
    path = Path(run_dir)
    records = read_jsonl(path / "metrics.jsonl")
    run_config = load_json(path / "run_config.json")
    final_summary = load_json(path / "final_summary.json")
    generation_eval = load_json(path / "generation_eval.json")
    first = records[0]
    last = records[-1]
    best_val = min(float(record["val_loss"]) for record in records)
    quality = generation_eval.get("aggregate", {})
    return {
        "label": label or path.name,
        "run_dir": str(path),
        "device": run_config.get("device", "-"),
        "params": run_config.get("params", "-"),
        "train_tokens": run_config.get("train_tokens", "-"),
        "val_tokens": run_config.get("val_tokens", "-"),
        "tokens_per_step": run_config.get("tokens_per_optimizer_step", "-"),
        "first_step": first.get("step"),
        "last_step": final_summary.get("final_step", last.get("step")),
        "estimated_epoch": final_summary.get("estimated_epoch", last.get("estimated_epoch", 0)),
        "first_val_loss": first.get("val_loss"),
        "final_val_loss": last.get("val_loss"),
        "best_val_loss": final_summary.get("best_val_loss", best_val),
        "tokens_per_sec": final_summary.get("avg_tokens_per_sec", last.get("tokens_per_sec", 0)),
        "total_time_sec": final_summary.get("total_time_sec", last.get("time_sec")),
        "quality_score": quality.get("avg_quality_score"),
        "keyword_hit_rate": quality.get("avg_keyword_hit_rate"),
        "format_valid_rate": quality.get("format_valid_rate"),
    }


def parse_run_spec(value: str) -> tuple[str | None, Path]:
    """解析 `label=path` 或单独 path。"""
    if "=" not in value:
        return None, Path(value)
    label, path = value.split("=", 1)
    return label.strip() or None, Path(path)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    """渲染训练对比 Markdown。"""
    parts = [
        "# Training Run Comparison",
        "",
        "| Run | Device | Params | Steps | Epoch | Best Val | Final Val | Tok/s | Time | Quality | Keyword | Format |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        quality = "-" if row["quality_score"] is None else f"{row['quality_score']:.2f}"
        keyword = "-" if row["keyword_hit_rate"] is None else f"{row['keyword_hit_rate']:.2f}"
        valid = "-" if row["format_valid_rate"] is None else f"{row['format_valid_rate']:.2f}"
        parts.append(
            "| "
            f"{row['label']} | {row['device']} | {row['params']} | {row['last_step']} | "
            f"{float(row['estimated_epoch']):.2f} | {float(row['best_val_loss']):.4f} | "
            f"{float(row['final_val_loss']):.4f} | {float(row['tokens_per_sec']):.0f} | "
            f"{format_seconds(row['total_time_sec'])} | {quality} | {keyword} | {valid} |"
        )
    parts.extend(
        [
            "",
            "## Notes",
            "",
            "- Tok/s is average training throughput when `final_summary.json` is available.",
            "- Quality columns appear after running `src/scripts/evaluate_generation.py` for each checkpoint.",
            "- For a fair device comparison, keep dataset, model config, optimizer steps, and seed aligned.",
        ]
    )
    return "\n".join(parts) + "\n"


def compare_runs(run_specs: list[str], out: str | Path | None = None) -> Path | None:
    """生成多个 run 的 Markdown 对比表。"""
    rows = []
    for spec in run_specs:
        label, path = parse_run_spec(spec)
        rows.append(summarize_run(path, label=label))
    markdown = render_markdown(rows)
    if out is None:
        print(markdown)
        return None
    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    return output


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="label=run_dir or run_dir")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = compare_runs(args.run, args.out)
    if result:
        print(result)


if __name__ == "__main__":
    main()
