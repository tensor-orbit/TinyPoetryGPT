"""在处理后的字符级数据集上训练 Tiny PoetryGPT。"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from model import GPT
from model.config import GPTConfig, build_gpt_config, load_yaml_config
from sample import build_prompt, decode_ids, encode_text, truncate_after_end
from scripts.generation_quality import clean_preview_text, extract_first_body
from scripts.make_demo_report import make_demo_report
from training.checkpoint import load_checkpoint, save_checkpoint
from training.dataset import get_batch, load_bin, load_meta
from training.device import select_device


class TrainingDataError(ValueError):
    """训练数据与当前配置不匹配时抛出的用户可读错误。"""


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
    log_interval_optimizer_steps: int
    eval_interval_optimizer_steps: int
    eval_batches: int
    checkpoint_interval_optimizer_steps: int
    sample_interval_optimizer_steps: int
    early_sample_steps: tuple[int, ...]
    early_sample_interval_until_step: int
    early_sample_interval_optimizer_steps: int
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


def write_sample(
    path: Path,
    model: GPT,
    vocab: dict[str, Any],
    device: str,
    step: int,
    sample_config: dict[str, Any],
) -> str:
    """训练过程中生成一份 markdown 样例。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = build_sample_prompt(sample_config)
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
    text = truncate_after_end(decode_ids(out[0], vocab["itos"]), prompt)
    path.write_text(
        f"# Step {step}\n\n## Prompt\n\n```text\n{prompt}\n```\n\n## Output\n\n{text}\n",
        encoding="utf-8",
    )
    return text


def build_sample_prompt(sample_config: dict[str, Any]) -> str:
    """根据采样配置构造训练中使用的 prompt。

    普通混合古诗模型沿用 `主题/风格/情绪/关键词` 模板。体裁专用数据集可以
    在 YAML 的 `sample.prompt` 中提供完整原始 prompt，避免训练时用到数据中
    从未出现过的字段。
    """
    raw_prompt = sample_config.get("prompt")
    if raw_prompt:
        return str(raw_prompt)
    return build_prompt(
        theme=str(sample_config.get("theme", "自然")),
        style=str(sample_config.get("style", "七言绝句")),
        mood=str(sample_config.get("mood", "闲适")),
        keywords=str(sample_config.get("keywords", "山,月,风")),
    )


def build_training_schedule(config: dict[str, Any]) -> TrainingSchedule:
    """从 YAML 配置构造术语更明确的训练计划。"""
    train_cfg = config["train"]
    return TrainingSchedule(
        token_block_size=int(config["data"]["block_size"]),
        token_block_batch_size=int(train_cfg["token_block_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        max_optimizer_steps=int(train_cfg["max_optimizer_steps"]),
        log_interval_optimizer_steps=int(train_cfg["log_interval_optimizer_steps"]),
        eval_interval_optimizer_steps=int(train_cfg["eval_interval_optimizer_steps"]),
        eval_batches=int(train_cfg["eval_batches"]),
        checkpoint_interval_optimizer_steps=int(
            train_cfg["checkpoint_interval_optimizer_steps"]
        ),
        sample_interval_optimizer_steps=int(train_cfg["sample_interval_optimizer_steps"]),
        early_sample_steps=tuple(int(step) for step in train_cfg.get("early_sample_steps", [])),
        early_sample_interval_until_step=int(
            train_cfg.get("early_sample_interval_until_step", 0)
        ),
        early_sample_interval_optimizer_steps=int(
            train_cfg.get("early_sample_interval_optimizer_steps", 0)
        ),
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


def format_seconds(seconds: float) -> str:
    """把秒数格式化成适合终端阅读的短文本。"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{int(sec):02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes):02d}m"


def print_training_plan(
    config_path: str | Path,
    config: dict[str, Any],
    model_config: GPTConfig,
    schedule: TrainingSchedule,
    device: str,
    run_dir: Path,
    train_tokens: int,
    val_tokens: int,
    parameter_count: int | str,
    start_optimizer_step: int,
    end_optimizer_step: int,
    resume: str | Path | None,
) -> None:
    """训练开始前打印一次紧凑的超参摘要。"""
    total_steps = end_optimizer_step - start_optimizer_step
    remaining_epochs = (
        schedule.tokens_per_optimizer_step * total_steps / max(1, train_tokens)
    )
    target_epochs = (
        schedule.tokens_per_optimizer_step * end_optimizer_step / max(1, train_tokens)
    )
    train_cfg = config["train"]
    param_str = f"{parameter_count:,}" if isinstance(parameter_count, int) else str(parameter_count)
    print(
        "\n"
        "Training Plan\n"
        "─────────────\n"
        f"  Data:     vocab={model_config.vocab_size:,}  train={train_tokens:,}  val={val_tokens:,}  block={model_config.block_size}\n"
        f"  Model:    params={param_str}  layers={model_config.n_layer}  heads={model_config.n_head}  embd={model_config.n_embd}\n"
        f"  Train:    target={end_optimizer_step:,} steps  start={start_optimizer_step:,}  remaining={total_steps:,}  epoch≈{target_epochs:.2f} total / {remaining_epochs:.2f} left  {schedule.tokens_per_optimizer_step:,} tok/step  lr={float(train_cfg['learning_rate']):g}\n"
        f"  Check-ins: eval/{schedule.eval_interval_optimizer_steps}  ckpt/{schedule.checkpoint_interval_optimizer_steps}  sample/{schedule.sample_interval_optimizer_steps}  log/{schedule.log_interval_optimizer_steps}\n"
        f"  Device:   {device}  →  {run_dir}\n"
    )


def format_eval_record(record: dict[str, Any]) -> str:
    """把单条评估记录压缩成一行终端日志。"""
    return (
        f"[eval]   step={record['step']:<5}  "
        f"train={record['train_loss']:.4f}  "
        f"val={record['val_loss']:.4f}  "
        f"best={record['best_val_loss']:.4f}  "
        f"tok/s={record['tokens_per_sec']:.0f}"
    )


def format_train_record(record: dict[str, Any]) -> str:
    """把轻量训练进度压缩成一行。"""
    return (
        f"[train]  {record['step']:>5}/{record['end_step']:<5}  "
        f"{record['progress_pct']:>5.1f}%  "
        f"loss={record['train_step_loss']:.3f}  "
        f"avg={record['rolling_train_loss']:.3f}  "
        f"tok/s={record['tokens_per_sec'] / 1000:.1f}k  "
        f"ETA {record['eta']}"
    )


def sample_preview(text: str, max_chars: int = 72) -> str:
    """从采样文本中提取一段适合终端展示的短预览。"""
    return clean_preview_text(extract_first_body(text), max_chars=max_chars)


def format_sample_record(step: int, text: str) -> str:
    """把训练中生成样例压成一行预览。"""
    preview = sample_preview(text)
    chinese_chars = len(preview)
    has_end = "<|end|>" in text
    marker = "✓" if chinese_chars >= 8 and has_end else "…"
    return f"[sample] step={step:<5}  {marker} {preview}"


def should_use_tqdm(progress_mode: str) -> bool:
    """判断当前环境是否适合使用 tqdm 动态进度条。"""
    if progress_mode == "tqdm":
        return True
    if progress_mode in {"plain", "none"}:
        return False
    # Colab 对动态进度条的控制字符支持不稳定，普通文本日志更可靠。
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return False
    return sys.stderr.isatty()


def should_write_sample(optimizer_step: int, schedule: TrainingSchedule) -> bool:
    """判断当前 step 是否需要写训练样例。

    早期训练变化最快，适合高频采样展示“随机字符逐步变成诗”的过程；
    后期模型变化较慢，按常规间隔采样，避免生成过多重复样例。
    """
    if optimizer_step in schedule.early_sample_steps:
        return True
    if (
        schedule.early_sample_interval_until_step > 0
        and schedule.early_sample_interval_optimizer_steps > 0
        and optimizer_step <= schedule.early_sample_interval_until_step
        and optimizer_step % schedule.early_sample_interval_optimizer_steps == 0
    ):
        return True
    return optimizer_step % schedule.sample_interval_optimizer_steps == 0


def validate_dataset_size(
    train_tokens: int,
    val_tokens: int,
    token_block_size: int,
    processed_dir: str | Path,
) -> None:
    """训练前检查数据长度是否足够切出 token block。"""
    min_tokens = token_block_size + 2
    if train_tokens >= min_tokens and val_tokens >= min_tokens:
        return
    hint = (
        "当前 data/processed 看起来像 smoke/example 小数据集。"
        "正式训练请先运行 `make download-open-chinese` 和 `make data-qijue`，"
        "然后再运行 `make train`。"
    )
    raise TrainingDataError(
        "\n"
        "Processed dataset is too small for this training config.\n"
        f"processed_dir: {processed_dir}\n"
        f"block_size:    {token_block_size}\n"
        f"required:      train and val must each have at least {min_tokens} tokens\n"
        f"actual:        train={train_tokens}, val={val_tokens}\n"
        f"hint:          {hint}\n"
    )


def train(
    config_path: str | Path,
    dry_run: bool = False,
    resume: str | Path | None = None,
    json_logs: bool = False,
    progress_mode: str = "auto",
) -> Path:
    """根据配置文件训练模型，并返回本次 run 的输出目录。"""
    config = load_yaml_config(config_path)
    set_seed(int(config["seed"]))
    device = select_device(config["runtime"]["device"])
    processed_dir = Path(config["data"]["processed_dir"])
    meta = load_meta(processed_dir)
    dtype_name = meta.get("dtype", "uint16")
    train_data = load_bin(processed_dir / "train.bin", dtype_name)
    val_data = load_bin(processed_dir / "val.bin", dtype_name)
    schedule = build_training_schedule(config)
    validate_dataset_size(
        train_tokens=int(len(train_data)),
        val_tokens=int(len(val_data)),
        token_block_size=schedule.token_block_size,
        processed_dir=processed_dir,
    )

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
        end_optimizer_step = schedule.max_optimizer_steps
        best_val_loss = float(ckpt.get("best_val_loss", math.inf))
    else:
        model = GPT(model_config).to(device)
        optimizer = model.configure_optimizers(
            weight_decay=float(config["train"]["weight_decay"]),
            learning_rate=float(config["train"]["learning_rate"]),
            betas=(float(config["train"]["beta1"]), float(config["train"]["beta2"])),
        )
        start_optimizer_step = 0
        end_optimizer_step = schedule.max_optimizer_steps
        best_val_loss = math.inf

    parameter_count = model.estimate_num_params() if isinstance(model, GPT) else "compiled"

    if config["runtime"].get("compile") and hasattr(torch, "compile"):
        model = torch.compile(model)  # type: ignore[assignment]

    run_dir = Path("outputs") / "runs" / str(config["run_name"])
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "config_path": str(config_path),
        "run_name": str(config["run_name"]),
        "device": device,
        "params": parameter_count,
        "train_tokens": int(len(train_data)),
        "val_tokens": int(len(val_data)),
        "vocab_size": int(meta["vocab_size"]),
        "model_config": model_config.to_dict(),
        "train_config": config["train"],
        "sample_config": config["sample"],
        "runtime": config["runtime"],
        "token_block_size": schedule.token_block_size,
        "token_block_batch_size": schedule.token_block_batch_size,
        "gradient_accumulation_steps": schedule.gradient_accumulation_steps,
        "tokens_per_optimizer_step": schedule.tokens_per_optimizer_step,
    }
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
    if start_optimizer_step >= end_optimizer_step:
        print(
            f"Checkpoint already reached target steps: "
            f"resume_step={start_optimizer_step - 1}, target={end_optimizer_step - 1}. "
            "Nothing to train."
        )
        return run_dir
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_cfg = config["train"]
    metrics_path = run_dir / "metrics.jsonl"
    if not resume and metrics_path.exists():
        metrics_path.unlink()
    start_time = time.time()
    train_tokens = int(len(train_data))
    print_training_plan(
        config_path=config_path,
        config=config,
        model_config=model_config,
        schedule=schedule,
        device=device,
        run_dir=run_dir,
        train_tokens=train_tokens,
        val_tokens=int(len(val_data)),
        parameter_count=parameter_count,
        start_optimizer_step=start_optimizer_step,
        end_optimizer_step=end_optimizer_step,
        resume=resume,
    )

    sample_prompt = build_sample_prompt(config["sample"])
    short_prompt = " / ".join(
        line.strip() for line in sample_prompt.splitlines() if line.strip() and line.strip() != "<|poem|>"
    )
    print(f"Sample prompt: {short_prompt}\n")

    use_tqdm = should_use_tqdm(progress_mode)

    def log(message: str) -> None:
        if progress_mode == "none":
            return
        if use_tqdm:
            tqdm.write(message)
        else:
            print(message, flush=True)

    progress = tqdm(
        range(start_optimizer_step, end_optimizer_step),
        total=end_optimizer_step - start_optimizer_step,
        desc=f"training {config['run_name']}",
        unit="step",
        dynamic_ncols=True,
        mininterval=0.5,
        disable=not use_tqdm,
    )
    train_loss_history: list[float] = []
    for optimizer_step in progress:
        should_log_first_step = optimizer_step == start_optimizer_step
        if should_log_first_step or optimizer_step % schedule.eval_interval_optimizer_steps == 0:
            log(
                f"[eval]   step={optimizer_step:<5}  estimating loss "
                f"({schedule.eval_batches} batches × train/val)..."
            )
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                schedule,
                device,
            )
            prev_best = best_val_loss
            best_val_loss = min(best_val_loss, losses["val_loss"])
            if best_val_loss < prev_best:
                save_checkpoint(
                    run_dir / "ckpt_best.pt",
                    model, optimizer, model_config, config,
                    optimizer_step, best_val_loss, meta,
                )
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
                "best_val_loss": best_val_loss,
                "lr": float(train_cfg["learning_rate"]),
                "time_sec": round(now - start_time, 4),
                "tokens_per_sec": round(tokens_since_start / max(1e-6, now - start_time), 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if json_logs:
                log(json.dumps(record, ensure_ascii=False))
            else:
                log(format_eval_record(record))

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
        if should_write_sample(optimizer_step, schedule):
            sample_path = run_dir / "samples" / f"step_{optimizer_step:06d}.md"
            sample_text = write_sample(
                sample_path,
                model,
                meta,
                device,
                optimizer_step,
                config["sample"],
            )
            log(format_sample_record(optimizer_step, sample_text))

        step_loss_total = 0.0
        for _micro_batch in range(schedule.gradient_accumulation_steps):
            xb, yb = get_batch(
                train_data,
                schedule.token_block_size,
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
        completed_steps = optimizer_step - start_optimizer_step + 1
        elapsed = time.time() - start_time
        tokens_since_start = schedule.tokens_per_optimizer_step * completed_steps
        tokens_per_sec = tokens_since_start / max(1e-6, elapsed)
        remaining_steps = max(0, end_optimizer_step - optimizer_step - 1)
        rolling_window = train_loss_history[-min(50, len(train_loss_history)) :]
        should_log_train = (
            optimizer_step == start_optimizer_step
            or (optimizer_step + 1) % schedule.log_interval_optimizer_steps == 0
            or optimizer_step == end_optimizer_step - 1
        )
        if should_log_train:
            train_record = {
                "step": optimizer_step + 1,
                "end_step": end_optimizer_step,
                "progress_pct": 100 * (optimizer_step + 1) / max(1, end_optimizer_step),
                "estimated_epoch": estimate_epoch_from_tokens(
                    optimizer_step + 1,
                    schedule.tokens_per_optimizer_step,
                    train_tokens,
                ),
                "train_step_loss": step_train_loss,
                "rolling_train_loss": sum(rolling_window) / len(rolling_window),
                "tokens_per_sec": tokens_per_sec,
                "eta": format_seconds(remaining_steps * elapsed / max(1, completed_steps)),
            }
            if json_logs:
                log(json.dumps({"type": "train", **train_record}, ensure_ascii=False))
            else:
                log(format_train_record(train_record))
        postfix = {
            "epoch": f"{estimate_epoch_from_tokens(optimizer_step + 1, schedule.tokens_per_optimizer_step, train_tokens):.2f}",
            "loss": f"{step_train_loss:.3f}",
            "best_val": f"{best_val_loss:.3f}" if math.isfinite(best_val_loss) else "-",
        }
        if use_tqdm:
            progress.set_postfix(postfix)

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
    final_sample_path = run_dir / "samples" / f"step_{final_step:06d}.md"
    final_sample_text = write_sample(
        final_sample_path,
        model,
        meta,
        device,
        final_step,
        config["sample"],
    )
    log(format_sample_record(final_step, final_sample_text))
    report_path = make_demo_report(run_dir)

    # 训练摘要
    total_time = time.time() - start_time
    final_epoch = estimate_epoch_from_tokens(
        final_step, schedule.tokens_per_optimizer_step, train_tokens
    )
    avg_tps = schedule.tokens_per_optimizer_step * (end_optimizer_step - start_optimizer_step) / max(1e-6, total_time)
    final_summary = {
        "start_step": start_optimizer_step,
        "final_step": final_step,
        "estimated_epoch": round(final_epoch, 6),
        "best_val_loss": round(best_val_loss, 6),
        "avg_tokens_per_sec": round(avg_tps, 2),
        "total_time_sec": round(total_time, 4),
        "metrics": str(metrics_path),
        "samples": str(run_dir / "samples"),
        "report": str(report_path),
        "comprehensive_report": None,
    }
    (run_dir / "final_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 自动生成综合评估报告。必须放在 final_summary.json 之后，避免读到旧 summary。
    try:
        from scripts.make_comprehensive_report import make_report

        comprehensive_report_path = make_report(run_dir)
        final_summary["comprehensive_report"] = str(comprehensive_report_path)
        (run_dir / "final_summary.json").write_text(
            json.dumps(final_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        comprehensive_report_path = None
        log(f"[warn] comprehensive report failed: {exc}")

    print(
        f"\n{'═' * 40}\n"
        f"  Training Summary\n"
        f"{'═' * 40}\n"
        f"  Steps:           {start_optimizer_step} → {final_step}\n"
        f"  Estimated epochs: {final_epoch:.2f}\n"
        f"  Best val loss:   {best_val_loss:.4f}\n"
        f"  Tokens/sec:      {avg_tps:.0f}\n"
        f"  Total time:      {format_seconds(total_time)}\n"
        f"  Output:          {run_dir}/\n"
        f"  Metrics:         {metrics_path}\n"
        f"  Samples:         {run_dir / 'samples'}\n"
        f"  Report:          {report_path}\n"
        f"  Full report:     {comprehensive_report_path or '-'}\n"
        f"{'═' * 40}"
    )
    return run_dir


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--json-logs", action="store_true", help="Print full JSON metrics to stdout")
    parser.add_argument(
        "--progress",
        choices=["auto", "tqdm", "plain", "none"],
        default="auto",
        help="Progress output mode. Use plain for Colab notebooks.",
    )
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    try:
        train(
            args.config,
            dry_run=args.dry_run,
            resume=args.resume,
            json_logs=args.json_logs,
            progress_mode=args.progress,
        )
    except TrainingDataError as exc:
        print(f"Training data error:{exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
