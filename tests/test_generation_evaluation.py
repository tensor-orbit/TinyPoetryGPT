"""生成质量评估脚本测试。"""

from __future__ import annotations

from pathlib import Path

from scripts.evaluate_generation import (
    ReferenceText,
    aggregate_scores,
    generated_body,
    ngram_repeat_ratio,
    score_generation,
    write_markdown,
)


def test_generated_body_removes_prompt_and_end() -> None:
    """正文截取会去掉 prompt 和结束标记。"""
    prompt = "<|poem|>\n正文：\n"
    text = prompt + "春风入夜，明月照山。\n<|end|>\n<|poem|>"
    assert generated_body(text, prompt) == "春风入夜，明月照山。"


def test_ngram_repeat_ratio_detects_repetition() -> None:
    """重复 n-gram 会得到更高的重复比例。"""
    repeated = ngram_repeat_ratio("春风春风春风春风", n=2)
    varied = ngram_repeat_ratio("春风入夜明月照山", n=2)
    assert repeated > varied


def test_score_generation_tracks_keywords_and_reference() -> None:
    """单条评分会记录关键词命中和近邻相似度。"""
    prompt = "<|poem|>\n主题：自然\n风格：五言绝句\n情绪：闲适\n关键词：山,月\n正文：\n"
    text = prompt + "山月照春风，清溪入夜空。\n<|end|>"
    references = [
        ReferenceText(
            source="sample.txt",
            body="山月照春风，清溪入夜空。",
            normalized="山月照春风清溪入夜空",
        )
    ]
    score = score_generation(
        text,
        prompt,
        {"theme": "自然", "mood": "闲适", "keywords": "山,月"},
        references,
    )
    assert score["format_valid"] is True
    assert score["has_end_token"] is True
    assert score["quality_score"] > 3.0
    assert score["keyword_hit_rate"] == 1.0
    assert score["nearest_reference"]["similarity"] > 0.8


def test_aggregate_scores_sets_flags() -> None:
    """汇总指标会给出可解释风险标记。"""
    records = [
        {
            "format_valid": True,
            "has_end_token": False,
            "quality_score": 2.5,
            "keyword_hit_rate": 0.0,
            "ngram_repeat_ratio": 0.5,
            "nearest_reference": {"similarity": 0.9},
        }
    ]
    aggregate = aggregate_scores(records)
    assert aggregate["avg_quality_score"] == 2.5
    assert aggregate["flags"]["high_repetition"] is True
    assert aggregate["flags"]["possible_memorization"] is True
    assert aggregate["flags"]["weak_prompt_control"] is True
    assert aggregate["flags"]["missing_end_tokens"] is True


def test_write_markdown(tmp_path: Path) -> None:
    """评估结果可以写成 markdown 报告。"""
    report = {
        "checkpoint": "ckpt.pt",
        "checkpoint_step": 1,
        "aggregate": {
            "num_samples": 1,
            "format_valid_rate": 1.0,
            "end_token_rate": 1.0,
            "avg_keyword_hit_rate": 0.5,
            "avg_quality_score": 3.5,
            "avg_ngram_repeat_ratio": 0.0,
            "max_nearest_reference_similarity": 0.1,
            "flags": {},
        },
        "records": [
            {
                "seed": 1337,
                "format_valid": True,
                "has_end_token": True,
                "quality_score": 3.5,
                "keyword_hit_rate": 0.5,
                "ngram_repeat_ratio": 0.0,
                "nearest_reference": {"similarity": 0.1},
                "prompt": "<|poem|>",
                "text": "春风。",
            }
        ],
    }
    out = write_markdown(report, tmp_path / "generation_eval.md")
    assert out.exists()
    assert "Generation Evaluation" in out.read_text(encoding="utf-8")
