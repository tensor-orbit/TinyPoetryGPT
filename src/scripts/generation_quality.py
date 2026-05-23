"""生成文本质量的轻量启发式评分。"""

from __future__ import annotations

import re
from typing import Any

TEMPLATE_MARKERS = [
    "<|poem|>",
    "<|end|>",
    "主题：",
    "风格：",
    "情绪：",
    "关键词：",
    "正文：",
]

POETIC_IMAGES = set("山月风云春秋花水江河夜雨雪霜天日星鸟松竹梅酒梦乡君")


def chinese_char_count(text: str) -> int:
    """统计 CJK 中文字符数量。"""
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def normalize_text(text: str) -> str:
    """移除标点和空白，用于重复度估算。"""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def extract_first_body(text: str, prompt: str | None = None) -> str:
    """提取第一首诗的正文片段。"""
    if prompt and text.startswith(prompt):
        text = text[len(prompt) :]
    elif "正文：" in text:
        text = text.split("正文：", 1)[1]

    stop_markers = [
        "<|end|>",
        "<|poem|>",
        "\n主题：",
        "\n风格：",
        "\n情绪：",
        "\n关键词：",
        "\n正文：",
        "主题：",
        "风格：",
        "情绪：",
        "关键词：",
        "正文：",
    ]
    stop_positions = [index for marker in stop_markers if (index := text.find(marker)) >= 0]
    if stop_positions:
        text = text[: min(stop_positions)]
    return text.strip()


def clean_preview_text(body: str, max_chars: int = 72) -> str:
    """把正文压成终端可读的中文预览。"""
    compact = " ".join(line.strip() for line in body.splitlines() if line.strip())
    compact = "".join(re.findall(r"[\u4e00-\u9fff，。！？；：、“”‘’《》（）\s]+", compact))
    compact = re.sub(r"\s+", " ", compact).strip()
    if not compact:
        return "(empty)"
    return compact[:max_chars] + ("..." if len(compact) > max_chars else "")


def ngram_repeat_ratio(text: str, n: int = 4) -> float:
    """返回重复 n-gram 占比；越高说明越容易打转。"""
    compact = normalize_text(text)
    if len(compact) < n:
        return 0.0
    ngrams = [compact[index : index + n] for index in range(len(compact) - n + 1)]
    if not ngrams:
        return 0.0
    return round(1.0 - len(set(ngrams)) / len(ngrams), 6)


def max_char_run(text: str) -> int:
    """返回同一字符连续重复的最大长度。"""
    longest = 0
    current_char = None
    current_len = 0
    for char in text:
        if char == current_char:
            current_len += 1
        else:
            current_char = char
            current_len = 1
        longest = max(longest, current_len)
    return longest


def score_poem_generation(
    text: str,
    prompt: str | None = None,
    keywords: list[str] | None = None,
) -> dict[str, Any]:
    """给生成结果打 0-5 分，并返回可解释指标。

    这个分数只用于训练时快速观察，不代表严格文学评价。
    """
    body = extract_first_body(text, prompt)
    line_count = len([line for line in body.splitlines() if line.strip()])
    chinese_chars = chinese_char_count(body)
    punctuation_count = len(re.findall(r"[，。！？；]", body))
    repeat_ratio = ngram_repeat_ratio(body)
    longest_run = max_char_run(body)
    has_end_token = "<|end|>" in text[len(prompt) :] if prompt and text.startswith(prompt) else "<|end|>" in text
    has_template_residue = any(marker in body for marker in TEMPLATE_MARKERS)
    keyword_hits = [keyword for keyword in keywords or [] if keyword and keyword in body]
    image_hits = sorted({char for char in body if char in POETIC_IMAGES})

    score = 0.0
    components: dict[str, float] = {}

    components["readable_chinese"] = 1.0 if chinese_chars >= 8 else min(1.0, chinese_chars / 8)
    components["poem_shape"] = 1.0 if (line_count >= 2 or punctuation_count >= 2) else 0.4 if punctuation_count else 0.0
    components["completion"] = 1.0 if has_end_token else 0.5 if chinese_chars >= 16 else 0.0
    components["low_repetition"] = 1.0 if repeat_ratio <= 0.2 and longest_run <= 3 else 0.5 if repeat_ratio <= 0.35 else 0.0
    if keywords:
        components["prompt_or_imagery"] = min(1.0, len(keyword_hits) / max(1, len(keywords)))
    else:
        components["prompt_or_imagery"] = 1.0 if len(image_hits) >= 2 else 0.5 if image_hits else 0.0

    score = sum(components.values())
    if has_template_residue:
        score -= 0.75
    if chinese_chars == 0:
        score = 0.0
    score = max(0.0, min(5.0, score))

    return {
        "score": round(score, 2),
        "body": body,
        "chinese_chars": chinese_chars,
        "line_count": line_count,
        "has_end_token": has_end_token,
        "has_template_residue": has_template_residue,
        "ngram_repeat_ratio": repeat_ratio,
        "max_char_run": longest_run,
        "keyword_hits": keyword_hits,
        "image_hits": image_hits,
        "components": {key: round(value, 2) for key, value in components.items()},
    }
