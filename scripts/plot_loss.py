"""根据 metrics.jsonl 绘制 train/val loss 曲线。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def read_metrics(metrics_path: str | Path) -> list[dict[str, float]]:
    """读取 JSONL 格式的 metrics 记录。"""
    path = Path(metrics_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    records: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No metrics records in {path}")
    return records


def plot_loss(
    metrics_path: str | Path,
    out: str | Path | None = None,
    title: str = "Tiny PoetryGPT Training",
    dpi: int = 300,
) -> Path:
    """绘制带双 Y 轴、best val 标注和训练摘要的 loss 曲线。"""
    records = read_metrics(metrics_path)
    output = Path(out) if out else Path(metrics_path).with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)

    steps = [r.get("step", r.get("iter")) for r in records]
    train_loss = [r["train_loss"] for r in records]
    val_loss = [r["val_loss"] for r in records]
    epochs = [r.get("estimated_epoch", 0) for r in records]
    tps = [r.get("tokens_per_sec", 0) for r in records if "tokens_per_sec" in r]

    fig, ax1 = plt.subplots(figsize=(9, 5))

    # 左轴：loss
    color_train = "#3366cc"
    color_val = "#dc3912"
    ax1.plot(steps, train_loss, color=color_train, linewidth=1.5, label="train_loss", alpha=0.85)
    ax1.plot(steps, val_loss, color=color_val, linewidth=1.5, label="val_loss", alpha=0.85)
    ax1.fill_between(steps, train_loss, alpha=0.08, color=color_train)
    ax1.fill_between(steps, val_loss, alpha=0.08, color=color_val)
    ax1.set_xlabel("Step", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle="--")

    # best val loss 标注
    best_idx = val_loss.index(min(val_loss))
    ax1.annotate(
        f"best val: {val_loss[best_idx]:.4f}\n@ step {steps[best_idx]}",
        xy=(steps[best_idx], val_loss[best_idx]),
        xytext=(20, 20),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": color_val, "lw": 1.2},
        color=color_val,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": color_val, "alpha": 0.8},
    )

    # 右轴：tokens/sec
    if tps:
        ax2 = ax1.twinx()
        color_tps = "#109618"
        ax2.plot(steps[: len(tps)], tps, color=color_tps, linewidth=1.0, alpha=0.5, linestyle=":")
        ax2.set_ylabel("tokens/sec", fontsize=10, color=color_tps)
        ax2.tick_params(axis="y", labelcolor=color_tps, labelsize=9)

    # 上方副 X 轴：estimated epoch
    if epochs and max(epochs) > 0:
        ax_top = ax1.twiny()
        ax_top.set_xlim(ax1.get_xlim())
        epoch_ticks = [0, len(steps) // 4, len(steps) // 2, 3 * len(steps) // 4, len(steps) - 1]
        epoch_ticks = [i for i in epoch_ticks if i < len(steps)]
        ax_top.set_xticks([steps[i] for i in epoch_ticks])
        ax_top.set_xticklabels([f"{epochs[i]:.1f}" for i in epoch_ticks], fontsize=9)
        ax_top.set_xlabel("Estimated Epoch", fontsize=10)

    # 训练摘要注释框
    summary = (
        f"Steps: {steps[0]} → {steps[-1]}\n"
        f"Train: {train_loss[0]:.4f} → {train_loss[-1]:.4f}\n"
        f"Val:   {val_loss[0]:.4f} → {val_loss[-1]:.4f}\n"
        f"Best:  {val_loss[best_idx]:.4f} @ step {steps[best_idx]}"
    )
    ax1.text(
        0.98, 0.98, summary,
        transform=ax1.transAxes, fontsize=8, verticalalignment="top", horizontalalignment="right",
        fontfamily="monospace",
        bbox={"boxstyle": "round,pad=0.4", "fc": "#f8f8f8", "ec": "#cccccc", "alpha": 0.9},
    )

    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(title, fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    return output


def main() -> None:
    """命令行 loss 绘图入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--title", default="Tiny PoetryGPT Training")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    print(plot_loss(args.metrics, args.out, title=args.title, dpi=args.dpi))


if __name__ == "__main__":
    main()
