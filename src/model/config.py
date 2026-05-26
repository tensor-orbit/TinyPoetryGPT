"""Tiny PoetryGPT 的配置辅助函数。

项目刻意保持配置简单：每个 YAML 文件描述一次实验；本模块负责校验数据集
加载、模型构建、训练和采样所需的字段。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GPTConfig:
    """Decoder-only Transformer 的模型配置。"""

    vocab_size: int
    block_size: int
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = True

    def __post_init__(self) -> None:
        """校验会影响张量形状的关键模型参数。"""
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_embd <= 0:
            raise ValueError("n_layer, n_head, and n_embd must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")

    def to_dict(self) -> dict[str, Any]:
        """返回适合写入 JSON/checkpoint 的字典。"""
        return asdict(self)


DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "smoke",
    "seed": 1337,
    "data": {
        "processed_dir": "data/processed",
        "block_size": 128,
    },
    "model": {
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 128,
        "dropout": 0.0,
    },
    "train": {
        "token_block_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "max_optimizer_steps": 100,
        "learning_rate": 3e-4,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "log_interval_optimizer_steps": 50,
        "eval_interval_optimizer_steps": 25,
        "eval_batches": 10,
        "checkpoint_interval_optimizer_steps": 100,
        "sample_interval_optimizer_steps": 50,
        "early_sample_steps": [0, 1, 5, 10, 25, 50, 100],
        "early_sample_interval_until_step": 1000,
        "early_sample_interval_optimizer_steps": 100,
    },
    "sample": {
        "temperature": 0.8,
        "top_k": 50,
        "max_new_tokens": 120,
    },
    "runtime": {
        "device": "auto",
        "dtype": "float32",
        "compile": False,
    },
}


LEGACY_TRAIN_KEYS = {
    "batch_size": "token_block_batch_size",
    "max_steps": "max_optimizer_steps",
    "eval_interval_steps": "eval_interval_optimizer_steps",
    "eval_iters": "eval_batches",
    "checkpoint_interval_steps": "checkpoint_interval_optimizer_steps",
    "sample_interval_steps": "sample_interval_optimizer_steps",
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """合并嵌套字典，且不修改输入对象。"""
    merged: dict[str, Any] = {}
    for key, value in base.items():
        if isinstance(value, dict):
            merged[key] = deep_merge(value, {})
        else:
            merged[key] = value
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def normalize_training_terms(config: dict[str, Any]) -> dict[str, Any]:
    """把旧版训练字段转换为更明确的新字段。

    早期配置沿用了 nanoGPT 的短命名，例如 `batch_size` 和 `max_steps`。
    在本项目里 batch 实际表示随机 token block 的数量，step 实际表示一次
    optimizer 更新。对外推荐新字段，同时继续兼容旧配置。
    """
    normalized = deep_merge(config, {})
    train = normalized.get("train")
    if not isinstance(train, dict):
        return normalized
    for legacy_key, preferred_key in LEGACY_TRAIN_KEYS.items():
        if legacy_key not in train:
            continue
        if preferred_key in train and train[preferred_key] != train[legacy_key]:
            raise ValueError(
                f"train.{legacy_key} and train.{preferred_key} disagree; use only {preferred_key}"
            )
        train[preferred_key] = train.pop(legacy_key)
    return normalized


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """读取并校验实验 YAML 配置。"""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Config file must contain a YAML mapping")
    config = deep_merge(DEFAULT_CONFIG, normalize_training_terms(loaded))
    validate_experiment_config(config)
    return config


def validate_experiment_config(config: dict[str, Any]) -> None:
    """校验顶层配置段和常见数值约束。"""
    required = ["run_name", "seed", "data", "model", "train", "sample", "runtime"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    data = config["data"]
    model = config["model"]
    train = config["train"]
    sample = config["sample"]
    runtime = config["runtime"]

    if not data.get("processed_dir"):
        raise ValueError("data.processed_dir is required")
    positive_ints = [
        ("data.block_size", data.get("block_size")),
        ("model.n_layer", model.get("n_layer")),
        ("model.n_head", model.get("n_head")),
        ("model.n_embd", model.get("n_embd")),
        ("train.token_block_batch_size", train.get("token_block_batch_size")),
        ("train.gradient_accumulation_steps", train.get("gradient_accumulation_steps")),
        ("train.max_optimizer_steps", train.get("max_optimizer_steps")),
        ("train.log_interval_optimizer_steps", train.get("log_interval_optimizer_steps")),
        ("train.eval_interval_optimizer_steps", train.get("eval_interval_optimizer_steps")),
        ("train.eval_batches", train.get("eval_batches")),
        ("train.checkpoint_interval_optimizer_steps", train.get("checkpoint_interval_optimizer_steps")),
        ("train.sample_interval_optimizer_steps", train.get("sample_interval_optimizer_steps")),
        ("sample.max_new_tokens", sample.get("max_new_tokens")),
    ]
    for name, value in positive_ints:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    early_sample_steps = train.get("early_sample_steps", [])
    if not isinstance(early_sample_steps, list) or not all(
        isinstance(step, int) and step >= 0 for step in early_sample_steps
    ):
        raise ValueError("train.early_sample_steps must be a list of non-negative integers")
    for name in [
        "train.early_sample_interval_until_step",
        "train.early_sample_interval_optimizer_steps",
    ]:
        value = train.get(name.split(".", 1)[1], 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if model["n_embd"] % model["n_head"] != 0:
        raise ValueError("model.n_embd must be divisible by model.n_head")
    if train.get("learning_rate", 0) <= 0:
        raise ValueError("train.learning_rate must be positive")
    if sample.get("temperature", 0) <= 0:
        raise ValueError("sample.temperature must be positive")
    if runtime.get("device") not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("runtime.device must be one of auto/cpu/cuda/mps")


def build_gpt_config(config: dict[str, Any], vocab_size: int) -> GPTConfig:
    """根据实验配置和词表大小创建 GPTConfig。"""
    model = config["model"]
    data = config["data"]
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=int(data["block_size"]),
        n_layer=int(model["n_layer"]),
        n_head=int(model["n_head"]),
        n_embd=int(model["n_embd"]),
        dropout=float(model.get("dropout", 0.0)),
    )
