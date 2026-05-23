"""Tiny PoetryGPT 的 pytest 公共 fixture。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """返回仓库根目录。"""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """返回临时数据目录。"""
    path = tmp_path / "data"
    path.mkdir()
    return path


@pytest.fixture
def sample_config_dict() -> dict:
    """返回一个最小 smoke-test 形状的配置字典。"""
    return {
        "run_name": "test",
        "seed": 1337,
        "data": {"processed_dir": ".cache/test_processed", "block_size": 16},
        "model": {"n_layer": 1, "n_head": 1, "n_embd": 16, "dropout": 0.0},
        "train": {
            "token_block_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_optimizer_steps": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "log_interval_optimizer_steps": 1,
            "eval_interval_optimizer_steps": 1,
            "eval_batches": 1,
            "checkpoint_interval_optimizer_steps": 1,
            "sample_interval_optimizer_steps": 1,
        },
        "sample": {"temperature": 0.8, "top_k": 10, "max_new_tokens": 16},
        "runtime": {"device": "cpu", "dtype": "float32", "compile": False},
    }


@pytest.fixture
def sample_jsonl_path(project_root: Path) -> Path:
    """返回已提交的小型 JSONL 样例路径。"""
    return project_root / "data" / "examples" / "tech_poems_sample.jsonl"
