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
from train_pretrain import build_training_schedule, estimate_epoch_from_tokens


def test_load_yaml_config(project_root: Path) -> None:
    """smoke 配置可以加载、合并默认值并通过校验。"""
    config = load_yaml_config(project_root / "configs" / "smoke_test.yaml")
    assert config["run_name"] == "smoke"
    assert config["runtime"]["device"] == "cpu"
    assert config["train"]["max_optimizer_steps"] == 20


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
