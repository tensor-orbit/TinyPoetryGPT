"""在处理后的字符级数据集上训练 Tiny PoetryGPT。"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model import GPT
from model.config import GPTConfig, build_gpt_config, load_yaml_config
from sample import build_prompt, decode_ids, encode_text, load_checkpoint


@dataclass(frozen=True)
class TrainingSchedule:
    """基于 step 的 token-block 语言模型训练计划。

    Tiny PoetryGPT 沿用 nanoGPT 风格：所有诗词会先编码成一条很长的 token
    序列；每个 micro-batch 会从这条序列中随机抽取
    `token_block_batch_size` 段固定长度窗口。累计
    `gradient_accumulation_steps` 个 micro-batch 后，执行一次 optimizer step。

    在这个设置里，`token_block_batch_size` 不是“一次喂多少首诗”，而是
    “每个 micro-batch 随机抽多少段 token block”。由于采样是随机的，
    `estimated_epoch` 只是按 token 数折算出的近似 epoch，不表示严格遍历了
    每一首诗。
    """

    token_block_size: int
    token_block_batch_size: int
    gradient_accumulation_steps: int
    max_optimizer_steps: int
    eval_interval_optimizer_steps: int
    eval_batches: int
    checkpoint_interval_optimizer_steps: int
    sample_interval_optimizer_steps: int
    grad_clip: float

    @property
    def tokens_per_optimizer_step(self) -> int:
        """估算每次 optimizer 更新前消耗的训练 token 数。"""
        return (
            self.token_block_batch_size
            * self.token_block_size
            * self.gradient_accumulation_steps
        )


def set_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> str:
    """当配置为 auto 时，按 cuda > mps > cpu 的优先级选择设备。"""
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but not available")
    return requested


def load_meta(processed_dir: str | Path) -> dict[str, Any]:
    """读取处理后数据集的元信息。"""
    meta_path = Path(processed_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run scripts/build_dataset.py first.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_bin(path: Path, dtype_name: str) -> np.ndarray:
    """读取二进制 token id 文件。"""
    dtype = np.uint16 if dtype_name == "uint16" else np.uint32
    if not path.exists():
        raise FileNotFoundError(f"Missing token file: {path}")
    return np.memmap(path, dtype=dtype, mode="r")


def get_batch(
    data: np.ndarray,
    token_block_size: int,
    token_block_batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机采样 token block，用于下一个 token 预测。

    处理后的数据集是一条长的字符 id 数组。因此这里的 batch 不是诗歌列表，
    而是 `token_block_batch_size` 段随机切片，每段有 `token_block_size`
    个 id：

    - `x`：当前 token，shape 为 `(token_block_batch_size, token_block_size)`
    - `y`：右移一位后的下一个 token，shape 与 `x` 相同
    """
    high = len(data) - token_block_size - 1
    if high <= 0:
        raise ValueError(
            f"Dataset has {len(data)} tokens but block_size is {token_block_size}; build more data or reduce block_size"
        )
    starts = torch.randint(high, (token_block_batch_size,))
    x_np = np.stack(
        [np.asarray(data[int(i) : int(i) + token_block_size], dtype=np.int64) for i in starts]
    )
    y_np = np.stack(
        [
            np.asarray(data[int(i) + 1 : int(i) + 1 + token_block_size], dtype=np.int64)
            for i in starts
        ]
    )
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: np.ndarray,
    val_data: np.ndarray,
    schedule: TrainingSchedule,
    device: str,
) -> dict[str, float]:
    """用随机 token-block batch 估算训练集和验证集 loss。"""
    out: dict[str, float] = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(schedule.eval_batches)
        for batch_index in range(schedule.eval_batches):
            xb, yb = get_batch(
                data,
                schedule.token_block_size,
                schedule.token_block_batch_size,
                device,
            )
            _logits, loss = model(xb, yb)
            assert loss is not None
            losses[batch_index] = loss.item()
        out[f"{split}_loss"] = float(losses.mean().item())
    model.train()
    return out


def save_checkpoint(
    path: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    model_config: GPTConfig,
    train_config: dict[str, Any],
    step: int,
    best_val_loss: float,
    vocab: dict[str, Any],
) -> None:
    """保存可恢复训练的 checkpoint。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "train_config": train_config,
        "step": step,
        "best_val_loss": best_val_loss,
        "vocab": vocab,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    torch.save(ckpt, path)


def write_sample(
    path: Path,
    model: GPT,
    vocab: dict[str, Any],
    device: str,
    step: int,
    sample_config: dict[str, Any],
) -> None:
    """训练过程中生成一份 markdown 样例。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt(theme="Transformer", style="七言绝句", mood="星空感", keywords="注意力,查询,键值,向量")
    ids = encode_text(prompt, vocab["stoi"])
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=int(sample_config["max_new_tokens"]),
            temperature=float(sample_config["temperature"]),
            top_k=int(sample_config["top_k"]),
        )
    if was_training:
        model.train()
    text = decode_ids(out[0], vocab["itos"])
    path.write_text(
        f"# Step {step}\n\n## Prompt\n\n```text\n{prompt}\n```\n\n## Output\n\n{text}\n",
        encoding="utf-8",
    )


def build_training_schedule(config: dict[str, Any]) -> TrainingSchedule:
    """从 YAML 配置构造术语更明确的训练计划。"""
    train_cfg = config["train"]
    return TrainingSchedule(
        token_block_size=int(config["data"]["block_size"]),
        token_block_batch_size=int(train_cfg["token_block_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        max_optimizer_steps=int(train_cfg["max_optimizer_steps"]),
        eval_interval_optimizer_steps=int(train_cfg["eval_interval_optimizer_steps"]),
        eval_batches=int(train_cfg["eval_batches"]),
        checkpoint_interval_optimizer_steps=int(
            train_cfg["checkpoint_interval_optimizer_steps"]
        ),
        sample_interval_optimizer_steps=int(train_cfg["sample_interval_optimizer_steps"]),
        grad_clip=float(train_cfg["grad_clip"]),
    )


def estimate_epoch_from_tokens(
    optimizer_step: int,
    tokens_per_optimizer_step: int,
    train_tokens: int,
) -> float:
    """按 token 数估算随机 token-block 采样对应的 epoch。

    这不是严格意义上的 epoch。训练循环会随机采样 token 窗口，所以某首诗
    可能在另一首诗被采到之前已经出现多次。这个数值主要用于比较模型“大约
    看过多少数据量”。
    """
    return round((optimizer_step * tokens_per_optimizer_step) / max(1, train_tokens), 6)


def train(config_path: str | Path, dry_run: bool = False, resume: str | Path | None = None) -> Path:
    """根据配置文件训练模型，并返回本次 run 的输出目录。"""
    config = load_yaml_config(config_path)
    set_seed(int(config["seed"]))
    device = select_device(config["runtime"]["device"])
    processed_dir = Path(config["data"]["processed_dir"])
    meta = load_meta(processed_dir)
    dtype_name = meta.get("dtype", "uint16")
    train_data = load_bin(processed_dir / "train.bin", dtype_name)
    val_data = load_bin(processed_dir / "val.bin", dtype_name)

    model_config = build_gpt_config(config, vocab_size=int(meta["vocab_size"]))
    if resume:
        ckpt = load_checkpoint(resume, map_location=device)
        model_config = GPTConfig(**ckpt["model_config"])
        model = GPT(model_config).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = model.configure_optimizers(
            weight_decay=float(config["train"]["weight_decay"]),
            learning_rate=float(config["train"]["learning_rate"]),
            betas=(float(config["train"]["beta1"]), float(config["train"]["beta2"])),
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        start_optimizer_step = int(ckpt["step"]) + 1
        end_optimizer_step = start_optimizer_step + build_training_schedule(config).max_optimizer_steps
        best_val_loss = float(ckpt.get("best_val_loss", math.inf))
    else:
        model = GPT(model_config).to(device)
        optimizer = model.configure_optimizers(
            weight_decay=float(config["train"]["weight_decay"]),
            learning_rate=float(config["train"]["learning_rate"]),
            betas=(float(config["train"]["beta1"]), float(config["train"]["beta2"])),
        )
        start_optimizer_step = 0
        end_optimizer_step = build_training_schedule(config).max_optimizer_steps
        best_val_loss = math.inf

    if config["runtime"].get("compile") and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]

    run_dir = Path("outputs") / "runs" / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(
            json.dumps(
                {
                    "config": str(config_path),
                    "device": device,
                    "params": model.estimate_num_params() if isinstance(model, GPT) else "compiled",
                    "train_tokens": int(len(train_data)),
                    "val_tokens": int(len(val_data)),
                    "run_dir": str(run_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return run_dir

    train_cfg = config["train"]
    schedule = build_training_schedule(config)
    metrics_path = run_dir / "metrics.jsonl"
    if not resume and metrics_path.exists():
        metrics_path.unlink()
    start_time = time.time()
    train_tokens = int(len(train_data))

    for optimizer_step in range(start_optimizer_step, end_optimizer_step):
        should_log_first_step = optimizer_step == start_optimizer_step
        if should_log_first_step or optimizer_step % schedule.eval_interval_optimizer_steps == 0:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                schedule,
                device,
            )
            best_val_loss = min(best_val_loss, losses["val_loss"])
            now = time.time()
            steps_since_start = max(1, optimizer_step - start_optimizer_step + 1)
            tokens_since_start = schedule.tokens_per_optimizer_step * steps_since_start
            record = {
                "step": optimizer_step,
                "estimated_epoch": estimate_epoch_from_tokens(
                    optimizer_step,
                    schedule.tokens_per_optimizer_step,
                    train_tokens,
                ),
                "token_block_batch_size": schedule.token_block_batch_size,
                "token_block_size": schedule.token_block_size,
                "gradient_accumulation_steps": schedule.gradient_accumulation_steps,
                "tokens_per_optimizer_step": schedule.tokens_per_optimizer_step,
                "train_loss": losses["train_loss"],
                "val_loss": losses["val_loss"],
                "lr": float(train_cfg["learning_rate"]),
                "time_sec": round(now - start_time, 4),
                "tokens_per_sec": round(tokens_since_start / max(1e-6, now - start_time), 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False))

        if (
            should_log_first_step
            or optimizer_step % schedule.checkpoint_interval_optimizer_steps == 0
        ):
            save_checkpoint(
                run_dir / f"ckpt_step_{optimizer_step:06d}.pt",
                model,
                optimizer,
                model_config,
                config,
                optimizer_step,
                best_val_loss,
                meta,
            )
        if (
            should_log_first_step
            or optimizer_step % schedule.sample_interval_optimizer_steps == 0
        ):
            write_sample(
                run_dir / "samples" / f"step_{optimizer_step:06d}.md",
                model,
                meta,
                device,
                optimizer_step,
                config["sample"],
            )

        for _micro_batch in range(schedule.gradient_accumulation_steps):
            xb, yb = get_batch(
                train_data,
                schedule.token_block_size,
                schedule.token_block_batch_size,
                device,
            )
            _logits, loss = model(xb, yb)
            assert loss is not None
            (loss / schedule.gradient_accumulation_steps).backward()
        if schedule.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), schedule.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    final_step = end_optimizer_step - 1
    save_checkpoint(
        run_dir / "ckpt_final.pt",
        model,
        optimizer,
        model_config,
        config,
        final_step,
        best_val_loss,
        meta,
    )
    write_sample(
        run_dir / "samples" / f"step_{final_step:06d}.md",
        model,
        meta,
        device,
        final_step,
        config["sample"],
    )

    # 训练摘要
    total_time = time.time() - start_time
    final_epoch = estimate_epoch_from_tokens(
        final_step, schedule.tokens_per_optimizer_step, train_tokens
    )
    avg_tps = schedule.tokens_per_optimizer_step * (end_optimizer_step - start_optimizer_step) / max(1e-6, total_time)
    print(
        f"\n{'═' * 40}\n"
        f"  Training Summary\n"
        f"{'═' * 40}\n"
        f"  Steps:           {start_optimizer_step} → {final_step}\n"
        f"  Estimated epochs: {final_epoch:.2f}\n"
        f"  Best val loss:   {best_val_loss:.4f}\n"
        f"  Tokens/sec:      {avg_tps:.0f}\n"
        f"  Total time:      {total_time:.1f}s\n"
        f"  Output:          {run_dir}/\n"
        f"{'═' * 40}"
    )
    return run_dir


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    run_dir = train(args.config, dry_run=args.dry_run, resume=args.resume)
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
