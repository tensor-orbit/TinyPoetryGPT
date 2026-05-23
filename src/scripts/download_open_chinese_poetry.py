"""下载 open-chinese/poetry-collection 的分卷 JSON 数据。"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from urllib.error import URLError

DEFAULT_REPO = "open-chinese/poetry-collection"
DEFAULT_REF = "main"
RAW_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/{repo}/{ref}/volumes/volume_{volume:03d}.json"
)


@dataclass(frozen=True)
class DownloadResult:
    """单个分卷的下载结果，用于并发任务回传状态。"""

    index: int
    total: int
    volume: int
    path: Path
    status: str
    item_count: int = 0
    size_bytes: int = 0
    elapsed_sec: float = 0.0
    error: str = ""


def download_text(url: str, timeout: int = 60, retries: int = 3, retry_delay: float = 3.0) -> str:
    """下载 URL 对应的 UTF-8 文本；网络抖动时重试。"""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except (OSError, URLError, IncompleteRead, RemoteDisconnected) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_delay)
    raise RuntimeError(f"Failed to download {url}: {last_error}") from last_error


def volume_url(volume: int, repo: str = DEFAULT_REPO, ref: str = DEFAULT_REF) -> str:
    """构造指定分卷的 raw GitHub URL。"""
    return RAW_URL_TEMPLATE.format(repo=repo, ref=ref, volume=volume)


def _download_one_volume(
    *,
    out_path: Path,
    index: int,
    total: int,
    volume: int,
    repo: str,
    ref: str,
    overwrite: bool,
) -> DownloadResult:
    """下载或确认一个分卷文件存在。"""
    target = out_path / f"volume_{volume:03d}.json"
    if target.exists() and not overwrite:
        return DownloadResult(index=index, total=total, volume=volume, path=target, status="skip")

    url = volume_url(volume, repo=repo, ref=ref)
    t0 = time.time()
    try:
        payload = download_text(url)
        data = json.loads(payload)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {url}")
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return DownloadResult(
            index=index,
            total=total,
            volume=volume,
            path=target,
            status="ok",
            item_count=len(data),
            size_bytes=len(payload),
            elapsed_sec=max(1e-6, time.time() - t0),
        )
    except Exception as exc:
        return DownloadResult(
            index=index,
            total=total,
            volume=volume,
            path=target,
            status="fail",
            elapsed_sec=max(1e-6, time.time() - t0),
            error=str(exc),
        )


def _format_result(result: DownloadResult) -> str:
    """把单个分卷结果格式化为紧凑日志行。"""
    prefix = f"[{result.status:<4}] {result.index:>3}/{result.total} {result.path.name}"
    if result.status == "ok":
        speed = result.size_bytes / result.elapsed_sec / 1024
        return (
            f"{prefix} items={result.item_count:,} "
            f"size={result.size_bytes / 1024:.1f}KB {speed:.1f}KB/s"
        )
    if result.status == "fail":
        return f"{prefix} {result.error}"
    return prefix


def download_volumes(
    out_dir: str | Path,
    start_volume: int = 1,
    end_volume: int = 370,
    repo: str = DEFAULT_REPO,
    ref: str = DEFAULT_REF,
    overwrite: bool = False,
    skip_errors: bool = False,
    workers: int = 8,
) -> list[Path]:
    """下载指定范围的分卷，并返回本次确认存在的文件路径。"""
    if start_volume <= 0 or end_volume < start_volume:
        raise ValueError("volume range must be positive and increasing")
    if workers <= 0:
        raise ValueError("workers must be positive")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    total = end_volume - start_volume + 1
    max_workers = min(workers, total)
    results: list[DownloadResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _download_one_volume,
                out_path=out_path,
                index=index,
                total=total,
                volume=volume,
                repo=repo,
                ref=ref,
                overwrite=overwrite,
            )
            for index, volume in enumerate(range(start_volume, end_volume + 1), start=1)
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(_format_result(result), flush=True)

    failures = [result for result in results if result.status == "fail"]
    if failures and not skip_errors:
        failed_names = ", ".join(result.path.name for result in sorted(failures, key=lambda item: item.volume))
        raise RuntimeError(f"failed to download {len(failures)} volume(s): {failed_names}")

    return [
        result.path
        for result in sorted(results, key=lambda item: item.volume)
        if result.status in {"ok", "skip"}
    ]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/open_chinese"))
    parser.add_argument("--start-volume", type=int, default=1)
    parser.add_argument("--end-volume", type=int, default=370)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--ref", default=DEFAULT_REF, help="Branch, tag, or commit hash")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-errors", action="store_true", help="Continue when a volume fails")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download workers")
    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    paths = download_volumes(
        out_dir=args.out_dir,
        start_volume=args.start_volume,
        end_volume=args.end_volume,
        repo=args.repo,
        ref=args.ref,
        overwrite=args.overwrite,
        skip_errors=args.skip_errors,
        workers=args.workers,
    )
    print(f"downloaded/available {len(paths):,} volume files in {args.out_dir}")


if __name__ == "__main__":
    main()
