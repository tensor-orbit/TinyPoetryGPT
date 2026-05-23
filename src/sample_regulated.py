"""使用简单结构约束生成近体诗。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from sample import generate_text
from scripts.generation_quality import extract_first_body

STYLE_SHAPES = {
    "五言绝句": (4, 5),
    "七言绝句": (4, 7),
    "五言律诗": (8, 5),
    "七言律诗": (8, 7),
}
CHINESE_RE = re.compile(r"[\u3400-\u9fff]")


def build_regulated_prompt(
    style: str = "七言绝句",
    dynasty: str = "唐",
    author: str = "",
    title: str = "",
    topic: str = "",
    first_line: str = "",
) -> str:
    """构造和体裁专用预训练数据一致的 prompt。

    体裁专用数据目前没有单独的“主题/关键词”字段，最可靠的内容控制来自
    训练中真实存在的 `题目` 字段。`topic` 是命令行友好的别名；`first_line`
    会直接放进正文开头，用于强约束第一句。
    """
    title = title or topic
    body_prefix = f"{first_line.rstrip()}\n" if first_line else ""
    return (
        "<|poem|>\n"
        f"体裁：{style}\n"
        f"朝代：{dynasty}\n"
        f"作者：{author}\n"
        f"题目：{title}\n"
        "正文：\n"
        f"{body_prefix}"
    )


def constrain_body(text: str, style: str = "七言绝句") -> str:
    """把自由采样文本裁剪成固定句数和字数的近体诗正文。"""
    if style not in STYLE_SHAPES:
        raise ValueError(f"Unsupported style: {style}")
    line_count, line_chars = STYLE_SHAPES[style]
    body = extract_first_body(text)
    chars = CHINESE_RE.findall(body)
    lines: list[str] = []
    cursor = 0
    for line_index in range(line_count):
        line = "".join(chars[cursor : cursor + line_chars])
        if not line:
            break
        cursor += line_chars
        punct = "。" if line_index % 2 == 1 else "，"
        lines.append(f"{line}{punct}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--style", default="七言绝句", choices=sorted(STYLE_SHAPES))
    parser.add_argument("--dynasty", default="唐")
    parser.add_argument("--author", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--topic", default="", help="内容主题；未指定 title 时会写入题目字段")
    parser.add_argument("--first-line", default="", help="可选起句，会直接作为正文开头")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    prompt = build_regulated_prompt(
        style=args.style,
        dynasty=args.dynasty,
        author=args.author,
        title=args.title,
        topic=args.topic,
        first_line=args.first_line,
    )
    text = generate_text(
        args.ckpt,
        prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        device=args.device,
    )
    poem = constrain_body(text, args.style)
    print(poem)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            f"# Regulated Sample\n\n## Prompt\n\n```text\n{prompt}\n```\n\n## Output\n\n{poem}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
