"""综合评估报告测试。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.make_comprehensive_report import make_report


def write_jsonl(path: Path, records: list[dict]) -> None:
    """写入测试用 JSONL。"""
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def test_comprehensive_report_uses_run_metadata(tmp_path: Path) -> None:
    """综合报告应使用 run 目录真实元数据，而不是硬编码训练配置。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "samples").mkdir()
    write_jsonl(
        run_dir / "metrics.jsonl",
        [
            {
                "step": 0,
                "train_loss": 5.0,
                "val_loss": 5.1,
                "best_val_loss": 5.1,
                "tokens_per_sec": 100.0,
            },
            {
                "step": 4,
                "train_loss": 3.0,
                "val_loss": 3.2,
                "best_val_loss": 3.2,
                "tokens_per_sec": 200.0,
            },
        ],
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "run_name": "unit_run",
                "device": "cpu",
                "params": 12345,
                "train_tokens": 1000,
                "val_tokens": 100,
                "vocab_size": 321,
                "model_config": {"n_layer": 2, "n_head": 2, "n_embd": 64},
                "train_config": {"learning_rate": 0.001},
                "sample_config": {"prompt": "<|poem|>\n题目：春雨\n正文：\n"},
                "token_block_size": 64,
                "token_block_batch_size": 4,
                "gradient_accumulation_steps": 1,
                "tokens_per_optimizer_step": 256,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_dir / "final_summary.json").write_text(
        json.dumps(
            {
                "final_step": 4,
                "estimated_epoch": 1.024,
                "best_val_loss": 3.2,
                "avg_tokens_per_sec": 180.0,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "generation_eval.json").write_text(
        json.dumps({"aggregate": {"avg_quality_score": 3.5, "format_valid_rate": 1.0}}),
        encoding="utf-8",
    )
    (run_dir / "samples" / "step_000004.md").write_text(
        "# Step 4\n正文：\n春风一夜到江城，\n花影千门入晓声。\n<|end|>\n",
        encoding="utf-8",
    )

    out = make_report(run_dir)
    text = out.read_text(encoding="utf-8")

    assert "unit_run" in text
    assert "12,345" in text
    assert "321" in text
    assert "1.0240" in text
    assert "82,814" not in text
    assert "8,736,960" not in text
