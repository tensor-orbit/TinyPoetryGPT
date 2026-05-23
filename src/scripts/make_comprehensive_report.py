#!/usr/bin/env python3
"""生成训练 run 的综合评估报告。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    """读取 JSON 文件；不存在时返回空字典。"""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_metrics(path: Path) -> list[dict[str, Any]]:
    """读取 metrics.jsonl。"""
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def sample_poem(
    ckpt: Path,
    topic: str = "",
    first_line: str = "",
    seed: int = 42,
) -> list[str]:
    """调用结构约束采样脚本，生成一首七言绝句。"""
    cmd = [
        sys.executable,
        "src/sample_regulated.py",
        "--ckpt",
        str(ckpt),
        "--style",
        "七言绝句",
        "--dynasty",
        "唐",
        "--seed",
        str(seed),
    ]
    if topic:
        cmd.extend(["--topic", topic])
    if first_line:
        cmd.extend(["--first-line", first_line])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    return [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.startswith("OMP:")
    ]


def get_sample(run_dir: Path, step: int) -> list[str] | None:
    """从训练中的 sample markdown 提取正文行。"""
    path = run_dir / "samples" / f"step_{step:06d}.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    marker = "正文：\n"
    index = text.rfind(marker)
    if index == -1:
        return None
    segment = text[index + len(marker) :]
    end_index = segment.find("<|end|>")
    if end_index == -1:
        return None
    body = segment[:end_index].strip()
    return [line.strip() for line in body.splitlines() if line.strip()]


def available_sample_steps(run_dir: Path) -> list[int]:
    """返回 run 目录中已经落盘的 sample step。"""
    sample_dir = run_dir / "samples"
    if not sample_dir.exists():
        return []
    steps = []
    for path in sample_dir.glob("step_*.md"):
        try:
            steps.append(int(path.stem.removeprefix("step_")))
        except ValueError:
            continue
    return sorted(steps)


def format_value(value: Any, default: str = "-") -> str:
    """把报告表格中的值格式化为字符串。"""
    if value is None:
        return default
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def make_report(
    run_dir: str | Path,
    ckpt: str | Path | None = None,
    live_samples: bool = False,
) -> Path:
    """从 run 目录生成综合评估报告。"""
    path = Path(run_dir)
    if ckpt is None:
        best = path / "ckpt_best.pt"
        ckpt_path = best if best.exists() else path / "ckpt_final.pt"
    else:
        ckpt_path = Path(ckpt)

    out = path / "comprehensive_eval.md"
    metrics = read_metrics(path / "metrics.jsonl")
    if not metrics:
        out.write_text("# Error\nmetrics.jsonl not found or empty\n", encoding="utf-8")
        return out

    run_config = load_json(path / "run_config.json")
    final_summary = load_json(path / "final_summary.json")
    generation_eval = load_json(path / "generation_eval.json")
    eval_agg = generation_eval.get("aggregate", {}) if isinstance(generation_eval, dict) else {}

    best_record = min(metrics, key=lambda record: float(record.get("val_loss", float("inf"))))
    first_record = metrics[0]
    final_record = metrics[-1]
    final_step = final_summary.get("final_step", final_record.get("step"))
    train_tokens = run_config.get("train_tokens")
    tokens_per_step = run_config.get("tokens_per_optimizer_step")
    estimated_epoch = final_summary.get("estimated_epoch", final_record.get("estimated_epoch"))
    if estimated_epoch is None and isinstance(train_tokens, int) and isinstance(tokens_per_step, int):
        estimated_epoch = int(final_step or 0) * tokens_per_step / max(1, train_tokens)

    avg_tps = final_summary.get("avg_tokens_per_sec")
    if avg_tps is None:
        speed_records = [float(record["tokens_per_sec"]) for record in metrics[1:] if "tokens_per_sec" in record]
        avg_tps = sum(speed_records) / len(speed_records) if speed_records else None

    model_config = run_config.get("model_config", {})
    train_config = run_config.get("train_config", {})
    sample_config = run_config.get("sample_config", {})
    prompt = sample_config.get("prompt", "")

    sample_steps = available_sample_steps(path)
    if len(sample_steps) > 8:
        stride = max(1, len(sample_steps) // 8)
        sample_steps = sample_steps[::stride]
        if sample_steps[-1] != available_sample_steps(path)[-1]:
            sample_steps.append(available_sample_steps(path)[-1])

    topics = ["春雨", "秋夜", "离别", "梅花", "雪", "月夜"]
    first_lines = ["一片花飞减却春，", "烟笼寒水月笼沙，", "朝辞白帝彩云间，", "远上寒山石径斜，"]
    topic_results = {topic: sample_poem(ckpt_path, topic=topic) for topic in topics} if live_samples else {}
    first_line_results = {
        line: sample_poem(ckpt_path, first_line=line) for line in first_lines
    } if live_samples else {}

    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    add("# TinyPoetryGPT 训练综合报告")
    add("")
    add(
        f"> checkpoint: `{ckpt_path}` | step: **{format_value(final_step)}** | "
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    add("")
    add("## 1. 训练配置")
    add("")
    add("| 项目 | 值 |")
    add("|------|-----|")
    add(f"| run_name | {run_config.get('run_name', path.name)} |")
    add(f"| device | {run_config.get('device', '-')} |")
    add(f"| train/val tokens | {format_value(train_tokens)} / {format_value(run_config.get('val_tokens'))} |")
    add(f"| vocab_size | {format_value(run_config.get('vocab_size'))} |")
    add(f"| 模型参数 | {format_value(run_config.get('params'))} |")
    add(
        "| 模型结构 | "
        f"layers={model_config.get('n_layer', '-')} "
        f"heads={model_config.get('n_head', '-')} "
        f"embd={model_config.get('n_embd', '-')} "
        f"block={run_config.get('token_block_size', '-')} |"
    )
    add(
        "| token batch | "
        f"{run_config.get('token_block_batch_size', '-')} blocks x "
        f"{run_config.get('token_block_size', '-')} tokens x "
        f"grad_accum {run_config.get('gradient_accumulation_steps', '-')} |"
    )
    add(f"| tokens/step | {format_value(tokens_per_step)} |")
    add(f"| learning_rate | {format_value(train_config.get('learning_rate'))} |")
    add(f"| 训练步数 | {format_value(final_step)} |")
    add(f"| 估算 epoch | {format_value(estimated_epoch)} |")
    add(f"| 初始 val loss | {format_value(first_record.get('val_loss'))} |")
    add(f"| 最优 val loss | {format_value(final_summary.get('best_val_loss', best_record.get('val_loss')))} |")
    add(f"| 最优记录 step | {format_value(best_record.get('step'))} |")
    add(f"| 最终 val loss | {format_value(final_record.get('val_loss'))} |")
    add(f"| 平均吞吐 | {format_value(avg_tps)} tok/s |")
    add("")
    if prompt:
        add("### 训练监测 Prompt")
        add("")
        add("```text")
        add(prompt.strip())
        add("```")
        add("")

    add("## 2. Loss 收敛")
    add("")
    add("| step | train loss | val loss | best val | tok/s |")
    add("|------:|----------:|---------:|---------:|------:|")
    stride = max(1, len(metrics) // 10)
    for record in metrics[::stride]:
        add(
            f"| {record.get('step', '-')} | "
            f"{format_value(record.get('train_loss'))} | "
            f"{format_value(record.get('val_loss'))} | "
            f"{format_value(record.get('best_val_loss'))} | "
            f"{format_value(record.get('tokens_per_sec'))} |"
        )

    add("")
    add("## 3. 训练中采样质量递进")
    add("")
    add("| step | 诗句预览 |")
    add("|-----:|---|")
    for step in sample_steps:
        poem = get_sample(path, step)
        if poem:
            add(f"| {step} | {' '.join(poem[:2])[:60]} |")

    add("")
    add("## 4. 自动化质量指标")
    add("")
    if eval_agg:
        add("| 指标 | 值 |")
        add("|------|-----|")
        add(f"| avg_quality_score | {format_value(eval_agg.get('avg_quality_score'))} |")
        add(f"| format_valid_rate | {format_value(eval_agg.get('format_valid_rate'))} |")
        add(f"| end_token_rate | {format_value(eval_agg.get('end_token_rate'))} |")
        add(f"| avg_ngram_repeat_ratio | {format_value(eval_agg.get('avg_ngram_repeat_ratio'))} |")
        add(f"| avg_keyword_hit_rate | {format_value(eval_agg.get('avg_keyword_hit_rate'))} |")
        add(f"| max_nearest_reference_similarity | {format_value(eval_agg.get('max_nearest_reference_similarity'))} |")
    else:
        add("尚未找到 `generation_eval.json`。可先运行 `make evaluate CKPT=...`。")

    add("")
    add("## 5. 结构约束采样检查")
    add("")
    if live_samples:
        add("### 题目响应")
        add("")
        for topic, poem in topic_results.items():
            add(f"**题目：{topic}**")
            for line in poem:
                add(f"> {line}")
            add("")
        add("### 首句续写")
        add("")
        for first_line, poem in first_line_results.items():
            add(f"**起句** `{first_line}`")
            for line in poem[1:] if len(poem) >= 2 else poem:
                add(f"> {line}")
            add("")
    else:
        add("默认报告不额外调用采样脚本。需要现场采样时运行：")
        add("")
        add("```bash")
        add(f"python src/scripts/make_comprehensive_report.py --run-dir {path} --live-samples")
        add("```")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory")
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path")
    parser.add_argument("--live-samples", action="store_true", help="Run extra regulated sampling checks")
    args = parser.parse_args()
    out = make_report(args.run_dir, args.ckpt, live_samples=args.live_samples)
    print(f"Report: {out} ({out.stat().st_size:,} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
