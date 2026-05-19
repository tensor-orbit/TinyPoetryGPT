"""下载并转换小型中国古典诗词 JSON 数据集。

默认来源是 `jackeygao/chinese-poetry` 镜像。下载得到的 JSON 会被转换成
`scripts/build_char_dataset.py` 期望的空行分隔 TXT 格式。
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/jackeygao/chinese-poetry/"
    "master/json/poet.tang.{offset}.json"
)
DEFAULT_URL = DEFAULT_URL_TEMPLATE.format(offset=0)


def download_json(url: str) -> list[dict[str, Any]]:
    """从 URL 下载 JSON 列表。"""
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read().decode("utf-8")
    data = json.loads(payload)
    if not isinstance(data, list):
        raise ValueError("Expected downloaded JSON to contain a list")
    return data


def convert_poems(data: list[dict[str, Any]], limit: int | None = None) -> list[str]:
    """把 chinese-poetry JSON 记录转换为纯文本诗歌块。"""
    poems: list[str] = []
    for item in data[:limit]:
        paragraphs = item.get("paragraphs", [])
        if not isinstance(paragraphs, list):
            continue
        lines = [str(line).strip() for line in paragraphs if str(line).strip()]
        if lines:
            poems.append("\n".join(lines))
    if not poems:
        raise ValueError("No poems found in downloaded JSON")
    return poems


def download_classical_poems(
    out_path: str | Path,
    url: str = DEFAULT_URL,
    limit: int | None = 1000,
) -> int:
    """下载、转换并把古诗写入 TXT 文件。"""
    data = download_json(url)
    poems = convert_poems(data, limit=limit)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(poems) + "\n", encoding="utf-8")
    return len(poems)


def download_classical_poem_shards(
    out_path: str | Path,
    url_template: str = DEFAULT_URL_TEMPLATE,
    start: int = 0,
    count: int = 10,
    step: int = 1000,
    limit: int | None = None,
) -> int:
    """下载多个 chinese-poetry 分片，并写成一个 TXT 文件。"""
    if count <= 0:
        raise ValueError("count must be positive")
    all_poems: list[str] = []
    for shard_index in range(count):
        offset = start + shard_index * step
        url = url_template.format(offset=offset)
        data = download_json(url)
        all_poems.extend(convert_poems(data, limit=None))
    if limit is not None:
        all_poems = all_poems[:limit]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(all_poems) + "\n", encoding="utf-8")
    return len(all_poems)


def main() -> None:
    """命令行下载入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/classical_poems.txt"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--url-template", default=DEFAULT_URL_TEMPLATE)
    parser.add_argument("--limit", type=int, default=1000, help="Maximum poems; use 0 for all")
    parser.add_argument("--shards", type=int, default=1, help="Number of 1000-poem shards")
    parser.add_argument("--start", type=int, default=0, help="Starting shard offset")
    parser.add_argument("--step", type=int, default=1000, help="Offset step between shards")
    args = parser.parse_args()
    limit = None if args.limit == 0 else args.limit
    if args.shards == 1:
        count = download_classical_poems(args.out, url=args.url, limit=limit)
    else:
        count = download_classical_poem_shards(
            args.out,
            url_template=args.url_template,
            start=args.start,
            count=args.shards,
            step=args.step,
            limit=limit,
        )
    print(f"wrote {count} poems to {args.out}")


if __name__ == "__main__":
    main()
