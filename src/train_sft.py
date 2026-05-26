"""在 response-only loss 的 SFT 数据集上微调 Tiny PoetryGPT。"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from model import GPT
from model.config import GPTConfig, load_yaml_config
from train_pretrain import (
    TrainingDataError,
    build_training_schedule,
    format_sample_record,
    format_seconds,
    set_seed,
    should_write_sample,
    write_sample,
)
from training.checkpoint import load_checkpoint, save_checkpoint
from training.device import select_device
from training.sft_dataset import get_sft_batch, load_sft_arrays


def examples_per_optimizer_step(schedule) -> int:
    """计算每次 optimizer 更新实际看到的 SFT 样本数。"""
    return schedule.token_block_batch_size * schedule.gradient_accumulation_steps


def estimate_sft_epoch(
    optimizer_step: int,
    examples_per_step: int,
    train_examples: int,
) -> float:
    """按样本数估算 SFT epoch。

    SFT 数据是一条条固定长度样本，不再是预训练里的连续 token 流。因此这里的
    epoch 更接近常规定义：约等于模型累计看过的样本数 / 训练样本总数。
    """
    return round((optimizer_step * examples_per_step) / max(1, train_examples), 6)


def print_sft_training_plan(
    config_path: str | Path,
    config: dict[str, Any],
    model_config: GPTConfig,
    schedule,
    device: str,
    run_dir: Path,
    train_examples: int,
    val_examples: int,
    parameter_count: int | str,
    start_optimizer_step: int,
    end_optimizer_step: int,
    init_from: str | Path | None,
    resume: str | Path | None,
) -> None:
    """训练开始前打印 SFT 专用超参摘要。"""
    total_steps = end_optimizer_step - start_optimizer_step
    examples_per_step = examples_per_optimizer_step(schedule)
    target_epochs = examples_per_step * end_optimizer_step / max(1, train_examples)
    remaining_epochs = examples_per_step * total_steps / max(1, train_examples)
    train_cfg = config["train"]
    param_str = f"{parameter_count:,}" if isinstance(parameter_count, int) else str(parameter_count)
    print(
        "\n"
        "SFT Training Plan\n"
        "─────────────────\n"
        f"  Data:     train={train_examples:,} examples  val={val_examples:,} examples  block={model_config.block_size}\n"
        f"  Model:    params={param_str}  layers={model_config.n_layer}  heads={model_config.n_head}  embd={model_config.n_embd}\n"
        f"  Train:    target={end_optimizer_step:,} steps  start={start_optimizer_step:,}  remaining={total_steps:,}  epoch≈{target_epochs:.2f} total / {remaining_epochs:.2f} left\n"
        f"  Batch:    {schedule.token_block_batch_size} examples × grad_accum {schedule.gradient_accumulation_steps} = {examples_per_step:,} examples/step\n"
        f"  Check-ins: eval/{schedule.eval_interval_optimizer_steps}  ckpt/{schedule.checkpoint_interval_optimizer_steps}  sample/{schedule.sample_interval_optimizer_steps}  log/{schedule.log_interval_optimizer_steps}\n"
        f"  LR:       {float(train_cfg['learning_rate']):g}  weight_decay={float(train_cfg['weight_decay']):g}  grad_clip={schedule.grad_clip:g}\n"
        f"  Init:     {resume or init_from}\n"
        f"  Device:   {device}  →  {run_dir}\n"
        f"  Config:   {config_path}\n"
    )


def format_sft_eval_record(record: dict[str, Any]) -> str:
    """把 SFT 评估记录压缩成一行终端日志。"""
    return (
        f"[eval]   step={record['step']:<5}  "
        f"epoch≈{record['estimated_epoch']:.2f}  "
        f"train={record['train_loss']:.4f}  "
        f"val={record['val_loss']:.4f}  "
        f"best={record['best_val_loss']:.4f}  "
        f"ex/s={record['examples_per_sec']:.0f}"
    )


def format_sft_train_record(record: dict[str, Any]) -> str:
    """把 SFT 训练进度压缩成一行。"""
    return (
        f"[train]  {record['step']:>5}/{record['end_step']:<5}  "
        f"{record['progress_pct']:>5.1f}%  "
        f"epoch≈{record['estimated_epoch']:.2f}  "
        f"loss={record['train_step_loss']:.3f}  "
        f"avg={record['rolling_train_loss']:.3f}  "
        f"ex/s={record['examples_per_sec']:.0f}  "
        f"ETA {record['eta']}"
    )


@torch.no_grad()
def estimate_sft_loss(
    model: GPT,
    train_x,
    train_y,
    val_x,
    val_y,
    batch_size: int,
    eval_batches: int,
    device: str,
) -> dict[str, float]:
    """估算 SFT 训练集和验证集 loss。"""
    model.eval()
    out: dict[str, float] = {}
    for split, inputs, targets in [
        ("train", train_x, train_y),
        ("val", val_x, val_y),
    ]:
        losses = torch.zeros(eval_batches)
        for index in range(eval_batches):
            xb, yb = get_sft_batch(inputs, targets, batch_size, device)
            _logits, loss = model(xb, yb)
            assert loss is not None
            losses[index] = loss.item()
        out[f"{split}_loss"] = float(losses.mean().item())
    model.train()
    return out


def load_model_for_sft(
    init_from: str | Path | None,
    resume: str | Path | None,
    device: str,
    config: dict[str, Any],
) -> tuple[GPT, torch.optim.Optimizer, GPTConfig, int, float, dict[str, Any]]:
    """加载 SFT 起点模型。

    - `resume`：恢复一次已经开始的 SFT run，会同时恢复 optimizer。
    - `init_from`：从预训练 checkpoint 开始新的 SFT，optimizer 重新初始化。
    """
    train_cfg = config["train"]
    if resume:
        ckpt = load_checkpoint(resume, map_location=device)
        model_config = GPTConfig(**ckpt["model_config"])
        model = GPT(model_config).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = model.configure_optimizers(
            weight_decay=float(train_cfg["weight_decay"]),
            learning_rate=float(train_cfg["learning_rate"]),
            betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        return (
            model,
            optimizer,
            model_config,
            int(ckpt["step"]) + 1,
            float(ckpt.get("best_val_loss", math.inf)),
            ckpt["vocab"],
        )
    if init_from is None:
        raise ValueError("SFT config requires init_from checkpoint unless --resume is used")
    ckpt = load_checkpoint(init_from, map_location=device)
    model_config = GPTConfig(**ckpt["model_config"])
    model = GPT(model_config).to(device)
    model.load_state_dict(ckpt["model"])
    optimizer = model.configure_optimizers(
        weight_decay=float(train_cfg["weight_decay"]),
        learning_rate=float(train_cfg["learning_rate"]),
        betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
    )
    return model, optimizer, model_config, 0, math.inf, ckpt["vocab"]


def validate_sft_shapes(
    model_config: GPTConfig,
    meta: dict[str, Any],
    train_x,
    val_x,
) -> None:
    """检查 SFT 数据集与 checkpoint 形状是否匹配。"""
    if int(meta["vocab_size"]) != model_config.vocab_size:
        raise TrainingDataError(
            f"SFT vocab_size={meta['vocab_size']} does not match checkpoint vocab_size={model_config.vocab_size}"
        )
    if train_x.shape[1] != model_config.block_size or val_x.shape[1] != model_config.block_size:
        raise TrainingDataError(
            f"SFT block_size={train_x.shape[1]} does not match checkpoint block_size={model_config.block_size}"
        )


def train_sft(
    config_path: str | Path,
    dry_run: bool = False,
    resume: str | Path | None = None,
    progress_mode: str = "auto",
    init_from_override: str | Path | None = None,
) -> Path:
    """运行一次 SFT 微调。"""
    config = load_yaml_config(config_path)
    set_seed(int(config["seed"]))
    device = select_device(config["runtime"]["device"])
    schedule = build_training_schedule(config)
    processed_dir = Path(config["data"]["processed_dir"])
    train_x, train_y, val_x, val_y, meta = load_sft_arrays(processed_dir)
    init_from = init_from_override or config.get("init_from")
    model, optimizer, model_config, start_step, best_val_loss, ckpt_vocab = load_model_for_sft(
        init_from=init_from,
        resume=resume,
        device=device,
        config=config,
    )
    validate_sft_shapes(model_config, meta, train_x, val_x)
    if int(ckpt_vocab.get("vocab_size", model_config.vocab_size)) != model_config.vocab_size:
        raise TrainingDataError("Checkpoint vocab metadata does not match model config")

    run_dir = Path("outputs") / "runs" / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    end_step = schedule.max_optimizer_steps
    if dry_run:
        print(
            json.dumps(
                {
                    "config": str(config_path),
                    "device": device,
                    "init_from": str(init_from),
                    "train_examples": int(len(train_x)),
                    "val_examples": int(len(val_x)),
                    "run_dir": str(run_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return run_dir
    if start_step >= end_step:
        print(
            f"Checkpoint already reached target steps: resume_step={start_step - 1}, target={end_step - 1}. Nothing to train."
        )
        return run_dir

    parameter_count = model.estimate_num_params()
    run_config = {
        "config_path": str(config_path),
        "run_name": str(config["run_name"]),
        "task": "sft",
        "init_from": str(init_from) if init_from else None,
        "device": device,
        "params": parameter_count,
        "train_examples": int(len(train_x)),
        "val_examples": int(len(val_x)),
        "vocab_size": int(meta["vocab_size"]),
        "model_config": model_config.to_dict(),
        "train_config": config["train"],
        "sample_config": config["sample"],
        "data_stats": meta.get("data_stats", {}),
        "sft": meta.get("sft", {}),
        "examples_per_optimizer_step": examples_per_optimizer_step(schedule),
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metrics_path = run_dir / "metrics.jsonl"
    if not resume and metrics_path.exists():
        metrics_path.unlink()

    train_examples = int(len(train_x))
    val_examples = int(len(val_x))
    examples_per_step = examples_per_optimizer_step(schedule)
    print_sft_training_plan(
        config_path=config_path,
        config=config,
        model_config=model_config,
        schedule=schedule,
        device=device,
        run_dir=run_dir,
        train_examples=train_examples,
        val_examples=val_examples,
        parameter_count=parameter_count,
        start_optimizer_step=start_step,
        end_optimizer_step=end_step,
        init_from=init_from,
        resume=resume,
    )
    print("SFT mode: response-only loss; prompt tokens are masked with target=-1\n")

    def log(message: str) -> None:
        if progress_mode != "none":
            print(message, flush=True)

    start_time = time.time()
    train_loss_history: list[float] = []
    for optimizer_step in range(start_step, end_step):
        first_step = optimizer_step == start_step
        if first_step or optimizer_step % schedule.eval_interval_optimizer_steps == 0:
            log(
                f"[eval]   step={optimizer_step:<5}  estimating SFT loss "
                f"({schedule.eval_batches} batches × train/val)..."
            )
            losses = estimate_sft_loss(
                model,
                train_x,
                train_y,
                val_x,
                val_y,
                schedule.token_block_batch_size,
                schedule.eval_batches,
                device,
            )
            prev_best = best_val_loss
            best_val_loss = min(best_val_loss, losses["val_loss"])
            if best_val_loss < prev_best:
                save_checkpoint(
                    run_dir / "ckpt_best.pt",
                    model,
                    optimizer,
                    model_config,
                    config,
                    optimizer_step,
                    best_val_loss,
                    meta,
                )
            elapsed = time.time() - start_time
            steps_since_start = max(1, optimizer_step - start_step + 1)
            record = {
                "step": optimizer_step,
                "estimated_epoch": estimate_sft_epoch(
                    optimizer_step,
                    examples_per_step,
                    train_examples,
                ),
                "train_loss": losses["train_loss"],
                "val_loss": losses["val_loss"],
                "best_val_loss": best_val_loss,
                "lr": float(config["train"]["learning_rate"]),
                "time_sec": round(elapsed, 4),
                "examples_per_sec": round(
                    (steps_since_start * examples_per_step) / max(1e-6, elapsed), 2
                ),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            log(format_sft_eval_record(record))

        if first_step or optimizer_step % schedule.checkpoint_interval_optimizer_steps == 0:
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
        if should_write_sample(optimizer_step, schedule):
            text = write_sample(
                run_dir / "samples" / f"step_{optimizer_step:06d}.md",
                model,
                meta,
                device,
                optimizer_step,
                config["sample"],
            )
            log(format_sample_record(optimizer_step, text))

        step_loss_total = 0.0
        for _ in range(schedule.gradient_accumulation_steps):
            xb, yb = get_sft_batch(
                train_x,
                train_y,
                schedule.token_block_batch_size,
                device,
            )
            _logits, loss = model(xb, yb)
            assert loss is not None
            step_loss_total += float(loss.item())
            (loss / schedule.gradient_accumulation_steps).backward()
        if schedule.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), schedule.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step_train_loss = step_loss_total / schedule.gradient_accumulation_steps
        train_loss_history.append(step_train_loss)
        completed_steps = optimizer_step - start_step + 1
        elapsed = time.time() - start_time
        if (
            first_step
            or (optimizer_step + 1) % schedule.log_interval_optimizer_steps == 0
            or optimizer_step == end_step - 1
        ):
            rolling = train_loss_history[-min(50, len(train_loss_history)) :]
            record = {
                "step": optimizer_step + 1,
                "end_step": end_step,
                "progress_pct": 100 * (optimizer_step + 1) / max(1, end_step),
                "estimated_epoch": estimate_sft_epoch(
                    optimizer_step + 1,
                    examples_per_step,
                    train_examples,
                ),
                "train_step_loss": step_train_loss,
                "rolling_train_loss": sum(rolling) / len(rolling),
                "examples_per_sec": (
                    completed_steps * examples_per_step / max(1e-6, elapsed)
                ),
                "eta": format_seconds(
                    max(0, end_step - optimizer_step - 1) * elapsed / max(1, completed_steps)
                ),
            }
            log(format_sft_train_record(record))

    final_step = end_step - 1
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
    final_text = write_sample(
        run_dir / "samples" / f"step_{final_step:06d}.md",
        model,
        meta,
        device,
        final_step,
        config["sample"],
    )
    log(format_sample_record(final_step, final_text))
    total_time = time.time() - start_time
    avg_examples_per_sec = examples_per_step * (end_step - start_step) / max(1e-6, total_time)
    summary = {
        "task": "sft",
        "start_step": start_step,
        "final_step": final_step,
        "completed_epochs": estimate_sft_epoch(end_step, examples_per_step, train_examples),
        "best_val_loss": round(best_val_loss, 6),
        "avg_examples_per_sec": round(avg_examples_per_sec, 2),
        "train_examples": train_examples,
        "val_examples": val_examples,
        "examples_per_optimizer_step": examples_per_step,
        "total_time_sec": round(total_time, 4),
        "metrics": str(metrics_path),
        "samples": str(run_dir / "samples"),
    }
    (run_dir / "final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"\n{'═' * 40}\n"
        f"  SFT Summary\n"
        f"{'═' * 40}\n"
        f"  Steps:           {start_step} → {final_step}\n"
        f"  Estimated epochs: {estimate_sft_epoch(end_step, examples_per_step, train_examples):.2f}\n"
        f"  Best val loss:   {best_val_loss:.4f}\n"
        f"  Examples/sec:    {avg_examples_per_sec:.0f}\n"
        f"  Total time:      {format_seconds(total_time)}\n"
        f"  Output:          {run_dir}/\n"
        f"  Metrics:         {metrics_path}\n"
        f"  Samples:         {run_dir / 'samples'}\n"
        f"{'═' * 40}"
    )
    return run_dir


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="覆盖 YAML 中的 init_from，便于本地用已有 checkpoint 调试 SFT。",
    )
    parser.add_argument(
        "--progress",
        choices=["auto", "tqdm", "plain", "none"],
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    train_sft(
        args.config,
        dry_run=args.dry_run,
        resume=args.resume,
        progress_mode=args.progress,
        init_from_override=args.init_from,
    )


if __name__ == "__main__":
    main()
