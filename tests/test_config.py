"""配置加载相关测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from model.config import (
    GPTConfig,
    build_gpt_config,
    load_yaml_config,
    normalize_training_terms,
    validate_experiment_config,
)
from train_pretrain import (
    TrainingDataError,
    build_training_schedule,
    estimate_epoch_from_tokens,
    format_sample_record,
    format_train_record,
    sample_preview,
    should_use_tqdm,
    should_write_sample,
    validate_dataset_size,
)
from train_sft import estimate_sft_epoch, format_sft_train_record


def test_load_yaml_config(project_root: Path) -> None:
    """smoke 配置可以加载、合并默认值并通过校验。"""
    config = load_yaml_config(project_root / "configs" / "smoke_test.yaml")
    assert config["run_name"] == "smoke"
    assert config["runtime"]["device"] == "cpu"
    assert config["train"]["max_optimizer_steps"] == 20
    assert "主题：自然" in config["sample"]["prompt"]
    assert "关键词：山，月，风" in config["sample"]["prompt"]


def test_smoke_and_qijue_sample_prompts_show_two_training_formats(project_root: Path) -> None:
    """smoke 与正式七绝配置使用不同 prompt，用来对比两条数据格式路线。"""
    smoke = load_yaml_config(project_root / "configs" / "smoke_test.yaml")
    qijue = load_yaml_config(project_root / "configs" / "pretrain_mps_medium.yaml")

    assert "主题：自然" in smoke["sample"]["prompt"]
    assert "风格：七言绝句" in smoke["sample"]["prompt"]
    assert "关键词：山，月，风" in smoke["sample"]["prompt"]
    assert "体裁：七言绝句" in qijue["sample"]["prompt"]
    assert "题目：春雨" in qijue["sample"]["prompt"]
    assert "主题：" not in qijue["sample"]["prompt"]


def test_training_configs_are_converged(project_root: Path) -> None:
    """训练配置保留主训练入口和文章用 SFT 轮次配置。"""
    config_names = sorted(path.name for path in (project_root / "configs").glob("*.yaml"))
    assert config_names == [
        "pretrain_colab_large.yaml",
        "pretrain_mps_large.yaml",
        "pretrain_mps_medium.yaml",
        "sft_qijue_medium.yaml",
        "sft_round1_oversample.yaml",
        "sft_round2_continue.yaml",
        "sft_round3_targeted.yaml",
        "sft_round6_tech_final.yaml",
        "sft_smoke.yaml",
        "smoke_test.yaml",
    ]


def test_build_gpt_config(sample_config_dict: dict) -> None:
    """实验配置可以转换为模型配置。"""
    model_config = build_gpt_config(sample_config_dict, vocab_size=99)
    assert model_config.vocab_size == 99
    assert model_config.block_size == 16


def test_invalid_model_heads(sample_config_dict: dict) -> None:
    """非法的 embedding/head 组合会被拒绝。"""
    sample_config_dict["model"]["n_embd"] = 15
    sample_config_dict["model"]["n_head"] = 2
    with pytest.raises(ValueError):
        validate_experiment_config(sample_config_dict)


def test_gpt_config_validation() -> None:
    """GPTConfig 会校验关键形状参数。"""
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=10, block_size=8, n_head=3, n_embd=16)


def test_load_rejects_missing_sections(tmp_path: Path) -> None:
    """不完整 YAML 会通过默认值补齐。"""
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"run_name": "bad"}), encoding="utf-8")
    config = load_yaml_config(path)
    assert config["run_name"] == "bad"


def test_training_schedule_uses_token_block_terms(sample_config_dict: dict) -> None:
    """训练计划会把 batch size 解释为随机 token block 数。"""
    schedule = build_training_schedule(sample_config_dict)
    assert schedule.token_block_size == 16
    assert schedule.token_block_batch_size == 2
    assert schedule.log_interval_optimizer_steps == 1
    assert schedule.tokens_per_optimizer_step == 32
    assert estimate_epoch_from_tokens(10, schedule.tokens_per_optimizer_step, 64) == 5.0


def test_legacy_training_terms_are_normalized() -> None:
    """旧版配置字段会被兼容转换成新字段。"""
    config = {
        "train": {
            "batch_size": 4,
            "max_steps": 20,
            "eval_interval_steps": 5,
            "eval_iters": 3,
            "checkpoint_interval_steps": 10,
            "sample_interval_steps": 10,
        }
    }
    normalized = normalize_training_terms(config)
    train = normalized["train"]
    assert train["token_block_batch_size"] == 4
    assert train["max_optimizer_steps"] == 20
    assert train["eval_interval_optimizer_steps"] == 5
    assert train["eval_batches"] == 3
    assert "batch_size" not in train


def test_train_progress_format_is_compact() -> None:
    """轻量训练日志保持短小，而不是整段 JSON。"""
    record = {
        "step": 10,
        "end_step": 100,
        "progress_pct": 10.0,
        "estimated_epoch": 1.23,
        "train_step_loss": 4.2,
        "rolling_train_loss": 4.5,
        "tokens_per_sec": 1234.0,
        "eta": "1m00s",
    }
    text = format_train_record(record)
    assert text.startswith("[train]")
    assert "{" not in text
    assert " 10.0% " in text


def test_sft_progress_uses_example_epoch_terms() -> None:
    """SFT 进度按样本数估算 epoch，而不是按 token-block 预训练口径。"""
    assert estimate_sft_epoch(100, examples_per_step=32, train_examples=3200) == 1.0
    text = format_sft_train_record(
        {
            "step": 100,
            "end_step": 800,
            "progress_pct": 12.5,
            "estimated_epoch": 1.0,
            "train_step_loss": 2.1,
            "rolling_train_loss": 2.2,
            "examples_per_sec": 512.0,
            "eta": "1m00s",
        }
    )
    assert "epoch≈1.00" in text
    assert "ex/s=512" in text


def test_early_sample_schedule_is_dense_then_sparse(project_root: Path) -> None:
    """早期高频采样，后期回到常规采样间隔。"""
    config = load_yaml_config(project_root / "configs" / "pretrain_colab_large.yaml")
    schedule = build_training_schedule(config)

    assert should_write_sample(1, schedule)
    assert should_write_sample(50, schedule)
    assert should_write_sample(1000, schedule)
    assert should_write_sample(1250, schedule)
    assert not should_write_sample(1251, schedule)


def test_colab_progress_uses_plain_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Colab 环境默认禁用 tqdm 动态进度条，避免控制字符刷屏。"""
    monkeypatch.setenv("COLAB_GPU", "1")
    assert should_use_tqdm("auto") is False
    assert should_use_tqdm("plain") is False
    assert should_use_tqdm("tqdm") is True


def test_sample_preview_extracts_body() -> None:
    """采样预览会优先展示正文，并去掉特殊标记。"""
    text = "<|poem|>\n主题：自然\n正文：\n春风入夜，明月照山。\n<|end|>"
    assert sample_preview(text) == "春风入夜，明月照山。"


def test_sample_record_includes_quality_marker() -> None:
    """训练采样日志会展示格式标记和预览。"""
    text = "<|poem|>\n主题：自然\n正文：\n山月照春风，清溪入夜空。\n<|end|>"
    record = format_sample_record(10, text)
    assert "10 " in record
    assert "✓" in record


def test_sample_preview_stops_before_next_template() -> None:
    """采样预览只展示第一段正文，不展示后续 prompt 模板。"""
    text = (
        "<|poem|>\n"
        "主题：自然\n"
        "正文：\n"
        "朝见，人意与此人。\n"
        "南歌舞无人，岂与君。\n"
        "主题：自然\n"
        "风格：古风\n"
        "正文：\n"
        "君不复归。\n"
    )
    assert sample_preview(text) == "朝见，人意与此人。 南歌舞无人，岂与君。"


def test_validate_dataset_size_rejects_tiny_val() -> None:
    """正式训练配置遇到过小验证集时会给出明确提示。"""
    with pytest.raises(TrainingDataError, match="make data-qijue"):
        validate_dataset_size(
            train_tokens=625,
            val_tokens=104,
            token_block_size=192,
            processed_dir="data/processed",
        )
