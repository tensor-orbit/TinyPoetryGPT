"""评估 checkpoint 的生成格式、重复、主题命中和近邻记忆风险。"""
# ruff: noqa: E402,I001

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sample import (
    build_prompt,
    decode_ids,
    encode_text,
    load_model_from_checkpoint,
    truncate_after_end,
)  # noqa: E402
from scripts.build_char_dataset import clean_text, normalize_for_dedupe, read_raw_samples  # noqa: E402
from scripts.generation_quality import (  # noqa: E402
    chinese_char_count,
    max_char_run,
    ngram_repeat_ratio,
    score_poem_generation,
)

DEFAULT_PROMPTS: list[dict[str, str]] = [
    # 路线 A：传统多标签匹配模板（用于 Smoke Test 或混合古诗训练）
    {
        "theme": "自然",
        "style": "五言绝句",
        "mood": "闲适",
        "keywords": "山,月,风",
    },
    # 路线 B：七绝预训练体裁专属模板（用于 qijue_char 模型评估）
    {
        "prompt": "<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：春雨\n正文：\n",
        "keywords": "春,雨,花,风",
    },
]


@dataclass(frozen=True)
class ReferenceText:
    """用于近邻检查的训练语料文本。"""

    source: str
    body: str
    normalized: str


def split_keywords(keywords: str | None) -> list[str]:
    """把逗号分隔的关键词拆成列表。"""
    if not keywords:
        return []
    return [part.strip() for part in re.split(r"[,，、\s]+", keywords) if part.strip()]


def generated_body(text: str, prompt: str) -> str:
    """从完整采样文本中截取 prompt 之后、结束标记之前的正文片段。"""
    generated = text[len(prompt) :] if text.startswith(prompt) else text
    end_index = generated.find("<|end|>")
    if end_index >= 0:
        generated = generated[:end_index]
    next_poem_index = generated.find("<|poem|>")
    if next_poem_index >= 0:
        generated = generated[:next_poem_index]
    return generated.strip()


def char_ngram_jaccard(left: str, right: str, n: int = 6) -> float:
    """用字符 n-gram Jaccard 估算生成文本和参考文本的相似度。"""
    left_norm = normalize_for_dedupe(left)
    right_norm = normalize_for_dedupe(right)
    if not left_norm or not right_norm:
        return 0.0
    if len(left_norm) < n or len(right_norm) < n:
        return 1.0 if left_norm == right_norm else 0.0
    left_ngrams = {left_norm[index : index + n] for index in range(len(left_norm) - n + 1)}
    right_ngrams = {right_norm[index : index + n] for index in range(len(right_norm) - n + 1)}
    if not left_ngrams or not right_ngrams:
        return 0.0
    return len(left_ngrams & right_ngrams) / len(left_ngrams | right_ngrams)


def nearest_reference(body: str, references: list[ReferenceText]) -> dict[str, Any]:
    """找出与生成正文最接近的原始样本。"""
    if not references:
        return {"similarity": 0.0, "source": "", "body_preview": ""}
    best = max(
        references,
        key=lambda reference: char_ngram_jaccard(body, reference.normalized),
    )
    similarity = char_ngram_jaccard(body, best.normalized)
    return {
        "similarity": round(similarity, 6),
        "source": best.source,
        "body_preview": best.body[:80],
    }


def load_references(raw_dir: str | Path | None) -> list[ReferenceText]:
    """读取原始语料，供近邻记忆风险检查使用。"""
    if raw_dir is None:
        return []
    path = Path(raw_dir)
    if not path.exists():
        return []

    # 优先检测并读取 open-chinese 格式 (volume_*.json)
    volume_paths = sorted(path.glob("volume_*.json"))
    if volume_paths:
        references = []
        max_per_volume = 100  # 限制每卷读取首数，防内存与比对性能问题
        for v_path in volume_paths:
            try:
                data = json.loads(v_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for item in data[:max_per_volume]:
                        content = item.get("content")
                        if content:
                            body = clean_text(str(content))
                            if body:
                                references.append(
                                    ReferenceText(
                                        source=v_path.name,
                                        body=body,
                                        normalized=normalize_for_dedupe(body),
                                    )
                                )
            except Exception:
                continue
        return references

    # 回退到传统的 .jsonl 和 .txt
    references = []
    try:
        samples = read_raw_samples(path)
    except ValueError:
        return []  # 既无 open-chinese 也无 .jsonl/.txt，优雅返回空不崩溃
        
    for sample in samples:
        body = clean_text(sample.body)
        if body:
            references.append(
                ReferenceText(
                    source=sample.source,
                    body=body,
                    normalized=normalize_for_dedupe(body),
                )
            )
    return references


def score_generation(
    text: str,
    prompt: str,
    prompt_spec: dict[str, str],
    references: list[ReferenceText] | None = None,
) -> dict[str, Any]:
    """计算单条生成结果的可解释质量指标。"""
    body = generated_body(text, prompt)
    keywords = split_keywords(prompt_spec.get("keywords"))
    keyword_hits = [keyword for keyword in keywords if keyword and keyword in body]
    cue_terms = [
        value
        for value in [
            prompt_spec.get("theme", ""),
            prompt_spec.get("mood", ""),
            *keywords,
        ]
        if value
    ]
    cue_hits = [term for term in cue_terms if term in body]
    lines = [line for line in body.splitlines() if line.strip()]
    reference = nearest_reference(body, references or [])
    has_end_token = "<|end|>" in text[len(prompt) :] if text.startswith(prompt) else "<|end|>" in text
    quality = score_poem_generation(text, prompt=prompt, keywords=keywords)
    return {
        "quality_score": quality["score"],
        "quality_components": quality["components"],
        "body": body,
        "format_valid": bool(body and chinese_char_count(body) >= 8 and len(lines) >= 1),
        "has_end_token": has_end_token,
        "line_count": len(lines),
        "chinese_chars": chinese_char_count(body),
        "keyword_hit_rate": round(len(keyword_hits) / max(1, len(keywords)), 6),
        "keyword_hits": keyword_hits,
        "cue_hit_rate": round(len(cue_hits) / max(1, len(cue_terms)), 6),
        "cue_hits": cue_hits,
        "ngram_repeat_ratio": ngram_repeat_ratio(body),
        "max_char_run": max_char_run(body),
        "nearest_reference": reference,
    }


def aggregate_scores(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总多条采样记录的平均指标和风险标记。"""
    if not records:
        return {}
    format_valid_rate = mean(1.0 if record["format_valid"] else 0.0 for record in records)
    end_token_rate = mean(1.0 if record["has_end_token"] else 0.0 for record in records)
    avg_repeat = mean(float(record["ngram_repeat_ratio"]) for record in records)
    avg_keyword = mean(float(record["keyword_hit_rate"]) for record in records)
    avg_quality = mean(float(record["quality_score"]) for record in records)
    max_similarity = max(float(record["nearest_reference"]["similarity"]) for record in records)
    return {
        "num_samples": len(records),
        "avg_quality_score": round(avg_quality, 6),
        "format_valid_rate": round(format_valid_rate, 6),
        "end_token_rate": round(end_token_rate, 6),
        "avg_keyword_hit_rate": round(avg_keyword, 6),
        "avg_ngram_repeat_ratio": round(avg_repeat, 6),
        "max_nearest_reference_similarity": round(max_similarity, 6),
        "flags": {
            "high_repetition": avg_repeat >= 0.35,
            "possible_memorization": max_similarity >= 0.85,
            "weak_prompt_control": avg_keyword < 0.15,
            "missing_end_tokens": end_token_rate < 0.5,
        },
    }


def load_prompt_specs(path: str | Path | None) -> list[dict[str, str]]:
    """读取自定义 prompt JSON；未提供时使用内置固定 prompt。"""
    if path is None:
        return DEFAULT_PROMPTS
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Prompt JSON must be a list")
    prompts = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each prompt spec must be an object")
        prompts.append({str(key): str(value) for key, value in item.items()})
    return prompts


def generate_with_loaded_model(
    ckpt_path: str | Path,
    prompt_specs: list[dict[str, str]],
    references: list[ReferenceText],
    temperature: float,
    top_k: int,
    max_new_tokens: int,
    seed: int,
    num_seeds: int,
    device: str,
) -> dict[str, Any]:
    """加载一次模型，对固定 prompt 和多个 seed 生成并评分。"""
    model, vocab, ckpt = load_model_from_checkpoint(ckpt_path, device=device)
    records = []
    for prompt_index, prompt_spec in enumerate(prompt_specs):
        prompt = build_prompt(
            theme=prompt_spec.get("theme", "自然"),
            style=prompt_spec.get("style", "七言绝句"),
            mood=prompt_spec.get("mood", "闲适"),
            keywords=prompt_spec.get("keywords", "山,月,风"),
            prompt=prompt_spec.get("prompt"),
        )
        ids = encode_text(prompt, vocab["stoi"])
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        for offset in range(num_seeds):
            sample_seed = seed + prompt_index * 1000 + offset
            torch.manual_seed(sample_seed)
            with torch.no_grad():
                out = model.generate(
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                )
            text = truncate_after_end(decode_ids(out[0], vocab["itos"]), prompt)
            score = score_generation(text, prompt, prompt_spec, references)
            records.append(
                {
                    "prompt_index": prompt_index,
                    "seed": sample_seed,
                    "prompt_spec": prompt_spec,
                    "prompt": prompt,
                    "text": text,
                    **score,
                }
            )
    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step", ckpt.get("iter_num")),
        "temperature": temperature,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "aggregate": aggregate_scores(records),
        "records": records,
    }


def write_markdown(report: dict[str, Any], out_path: str | Path) -> Path:
    """把评估结果写成便于阅读的 markdown。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    aggregate = report["aggregate"]
    parts = [
        "# Generation Evaluation",
        "",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Checkpoint step: `{report.get('checkpoint_step')}`",
        f"- Samples: {aggregate.get('num_samples', 0)}",
        f"- Avg quality score: {aggregate.get('avg_quality_score', 0):.2f}/5",
        f"- Format valid rate: {aggregate.get('format_valid_rate', 0):.2f}",
        f"- End token rate: {aggregate.get('end_token_rate', 0):.2f}",
        f"- Keyword hit rate: {aggregate.get('avg_keyword_hit_rate', 0):.2f}",
        f"- Repeat ratio: {aggregate.get('avg_ngram_repeat_ratio', 0):.2f}",
        f"- Max reference similarity: {aggregate.get('max_nearest_reference_similarity', 0):.2f}",
        "",
        "## Flags",
        "",
    ]
    parts.extend(f"- {key}: {value}" for key, value in aggregate.get("flags", {}).items())
    parts.extend(
        [
            "",
            "## Samples",
            "",
            "| # | seed | score | valid | end | keyword | repeat | nearest |",
            "|---|---:|---:|:---:|:---:|---:|---:|---:|",
        ]
    )
    for index, record in enumerate(report["records"], start=1):
        parts.append(
            "| "
            f"{index} | {record['seed']} | {record['quality_score']:.1f} | "
            f"{record['format_valid']} | {record['has_end_token']} | "
            f"{record['keyword_hit_rate']:.2f} | {record['ngram_repeat_ratio']:.2f} | "
            f"{record['nearest_reference']['similarity']:.2f} |"
        )
    for index, record in enumerate(report["records"], start=1):
        parts.extend(
            [
                "",
                f"### Sample {index}",
                "",
                "Prompt:",
                "",
                "```text",
                record["prompt"],
                "```",
                "",
                "Output:",
                "",
                "```text",
                record["text"],
                "```",
            ]
        )
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/examples"), help="Raw data directory")
    parser.add_argument("--prompts-json", type=Path, default=None, help="Optional prompt spec JSON")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--out-md", type=Path, default=None, help="Output markdown path")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num-seeds", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    return parser.parse_args()


def main() -> None:
    """命令行评估入口。"""
    args = parse_args()
    ckpt_dir = args.ckpt.parent
    out_json = args.out_json or ckpt_dir / "generation_eval.json"
    out_md = args.out_md or ckpt_dir / "generation_eval.md"
    references = load_references(args.raw_dir)
    report = generate_with_loaded_model(
        ckpt_path=args.ckpt,
        prompt_specs=load_prompt_specs(args.prompts_json),
        references=references,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        num_seeds=args.num_seeds,
        device=args.device,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, out_md)
    print(out_md)


if __name__ == "__main__":
    main()
