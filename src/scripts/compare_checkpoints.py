"""针对同一个 prompt 生成多个 checkpoint 的 markdown 对比。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sample import build_prompt, generate_text  # noqa: E402


def find_checkpoints(ckpt_dir: str | Path) -> list[Path]:
    """返回排序后的 checkpoint，step checkpoint 位于 final 之前。"""
    path = Path(ckpt_dir)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    checkpoints = sorted(path.glob("ckpt_step_*.pt"))
    final = path / "ckpt_final.pt"
    if final.exists():
        checkpoints.append(final)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {path}")
    return checkpoints


def compare_checkpoints(
    ckpt_dir: str | Path,
    theme: str,
    style: str,
    mood: str,
    keywords: str = "",
    out: str | Path | None = None,
    temperature: float = 0.8,
    top_k: int = 50,
    max_new_tokens: int = 160,
    seed: int = 1337,
) -> Path:
    """生成 markdown，比较各个 checkpoint 的输出。"""
    ckpt_paths = find_checkpoints(ckpt_dir)
    prompt = build_prompt(theme=theme, style=style, mood=mood, keywords=keywords)
    output_path = Path(out) if out else Path(ckpt_dir) / "checkpoint_comparison.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "# Checkpoint Comparison",
        "",
        "## Prompt",
        "",
        "```text",
        prompt,
        "```",
        "",
    ]
    for ckpt in ckpt_paths:
        text = generate_text(
            ckpt,
            prompt,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        parts.extend([f"## {ckpt.name}", "", "```text", text, "```", ""])
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def main() -> None:
    """命令行 checkpoint 对比入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--theme", default="Transformer")
    parser.add_argument("--style", default="七言绝句")
    parser.add_argument("--mood", default="星空感")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    out = compare_checkpoints(
        args.ckpt_dir,
        args.theme,
        args.style,
        args.mood,
        keywords=args.keywords,
        out=args.out,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    print(out)


if __name__ == "__main__":
    main()
