"""训练 run 对比脚本测试。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.compare_training_runs import render_markdown, summarize_run


def write_jsonl(path: Path, records: list[dict]) -> None:
    """写入测试用 JSONL。"""
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def test_summarize_run_reads_metrics_and_summary(tmp_path: Path) -> None:
    """run 汇总会读取速度、loss、参数量和质量指标。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_jsonl(
        run_dir / "metrics.jsonl",
        [
            {"step": 0, "val_loss": 5.0, "train_loss": 5.1, "estimated_epoch": 0.0, "tokens_per_sec": 100},
            {"step": 10, "val_loss": 3.0, "train_loss": 2.9, "estimated_epoch": 1.0, "tokens_per_sec": 200},
        ],
    )
    (run_dir / "run_config.json").write_text(
        json.dumps({"device": "mps", "params": 1234, "tokens_per_optimizer_step": 256}),
        encoding="utf-8",
    )
    (run_dir / "final_summary.json").write_text(
        json.dumps({"final_step": 10, "best_val_loss": 2.8, "avg_tokens_per_sec": 180, "total_time_sec": 12}),
        encoding="utf-8",
    )
    (run_dir / "generation_eval.json").write_text(
        json.dumps({"aggregate": {"avg_quality_score": 4.0, "avg_keyword_hit_rate": 0.5, "format_valid_rate": 1.0}}),
        encoding="utf-8",
    )

    summary = summarize_run(run_dir, label="MacBook")

    assert summary["label"] == "MacBook"
    assert summary["device"] == "mps"
    assert summary["params"] == 1234
    assert summary["best_val_loss"] == 2.8
    assert summary["tokens_per_sec"] == 180
    assert summary["quality_score"] == 4.0


def test_render_markdown_contains_comparison_columns() -> None:
    """Markdown 表格包含训练效率和质量列。"""
    markdown = render_markdown(
        [
            {
                "label": "Colab",
                "device": "cuda",
                "params": 1234,
                "last_step": 10,
                "estimated_epoch": 1.0,
                "best_val_loss": 2.8,
                "final_val_loss": 3.0,
                "tokens_per_sec": 180,
                "total_time_sec": 12,
                "quality_score": None,
                "keyword_hit_rate": None,
                "format_valid_rate": None,
            }
        ]
    )

    assert "Tok/s" in markdown
    assert "Quality" in markdown
    assert "Colab" in markdown
