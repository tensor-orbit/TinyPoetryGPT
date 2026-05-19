"""Tiny PoetryGPT checkpoint 的命令行采样工具。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from model import GPT, GPTConfig


def build_prompt(
    theme: str = "Transformer",
    style: str = "七言绝句",
    mood: str = "星空感",
    keywords: str | None = None,
    prompt: str | None = None,
) -> str:
    """构造标准诗歌 prompt；如果传入原始 prompt，则直接使用它。"""
    if prompt:
        return prompt
    keywords = keywords or ""
    return (
        "<|poem|>\n"
        f"主题：{theme}\n"
        f"风格：{style}\n"
        f"情绪：{mood}\n"
        f"关键词：{keywords}\n"
        "正文：\n"
    )


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """加载 checkpoint 文件。"""
    return torch.load(path, map_location=map_location, weights_only=False)


def encode_text(text: str, stoi: dict[str, int]) -> list[int]:
    """编码已知字符，并跳过 prompt 中词表外的字符。"""
    ids = [stoi[ch] for ch in text if ch in stoi]
    if not ids:
        fallback = "\n" if "\n" in stoi else next(iter(stoi))
        ids = [stoi[fallback]]
    return ids


def decode_ids(ids: list[int] | torch.Tensor, itos: dict[str, str]) -> str:
    """使用 checkpoint 里的词表元信息解码 token id。"""
    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().tolist()
    return "".join(itos.get(str(int(idx)), "") for idx in ids)


def truncate_after_end(text: str, prompt: str, end_token: str = "<|end|>") -> str:
    """出现结束标记时，只保留生成出的第一首诗。"""
    start = len(prompt)
    index = text.find(end_token, start)
    if index == -1:
        return text
    return text[: index + len(end_token)]


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[GPT, dict[str, Any], dict[str, Any]]:
    """加载模型、词表元信息和 checkpoint 字典。"""
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model_config = GPTConfig(**ckpt["model_config"])
    model = GPT(model_config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["vocab"], ckpt


def generate_text(
    ckpt_path: str | Path,
    prompt: str,
    temperature: float = 0.8,
    top_k: int | None = 50,
    max_new_tokens: int = 200,
    seed: int = 1337,
    device: str = "cpu",
    stop_at_end: bool = True,
) -> str:
    """根据 checkpoint 和 prompt 生成文本。"""
    torch.manual_seed(seed)
    model, vocab, _ckpt = load_model_from_checkpoint(ckpt_path, device=device)
    ids = encode_text(prompt, vocab["stoi"])
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
    text = decode_ids(out[0], vocab["itos"])
    return truncate_after_end(text, prompt) if stop_at_end else text


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path")
    parser.add_argument("--theme", default="Transformer")
    parser.add_argument("--style", default="七言绝句")
    parser.add_argument("--mood", default="星空感")
    parser.add_argument("--keywords", default="")
    parser.add_argument("--prompt", default=None, help="Raw prompt. Overrides theme/style/mood.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--out", type=Path, default=None, help="Optional markdown output path")
    parser.add_argument("--no-stop-at-end", action="store_true", help="Do not truncate after <|end|>")
    return parser.parse_args()


def main() -> None:
    """命令行采样入口。"""
    args = parse_args()
    prompt = build_prompt(args.theme, args.style, args.mood, args.keywords, args.prompt)
    if args.device != "cpu":
        device_ok = args.device == "cuda" and torch.cuda.is_available()
        device_ok = device_ok or (
            args.device == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
        if not device_ok:
            raise RuntimeError(f"Requested device {args.device} is not available")

    text = generate_text(
        args.ckpt,
        prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        device=args.device,
        stop_at_end=not args.no_stop_at_end,
    )
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            f"# Tiny PoetryGPT Sample\n\n## Prompt\n\n```text\n{prompt}\n```\n\n## Output\n\n{text}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
