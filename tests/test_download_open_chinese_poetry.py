"""open-chinese 分卷下载脚本测试。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts import download_open_chinese_poetry as downloader


def test_parallel_download_writes_files_in_volume_order(
    tmp_path: Path, monkeypatch
) -> None:
    """并发下载后返回路径仍按分卷号排序。"""

    def fake_download_text(url: str) -> str:
        volume = int(url.rsplit("_", maxsplit=1)[1].split(".", maxsplit=1)[0])
        return json.dumps([{"title": f"卷{volume}", "content": "春风又绿江南岸。"}])

    monkeypatch.setattr(downloader, "download_text", fake_download_text)

    paths = downloader.download_volumes(tmp_path, end_volume=3, workers=2)

    assert [path.name for path in paths] == [
        "volume_001.json",
        "volume_002.json",
        "volume_003.json",
    ]
    assert json.loads((tmp_path / "volume_002.json").read_text(encoding="utf-8"))[0][
        "title"
    ] == "卷2"


def test_parallel_download_skips_existing_files(tmp_path: Path, monkeypatch) -> None:
    """默认不覆盖已经存在的分卷文件。"""
    existing = tmp_path / "volume_001.json"
    existing.write_text('[{"title": "已有"}]', encoding="utf-8")

    def fake_download_text(url: str) -> str:
        return json.dumps([{"title": "新下载"}])

    monkeypatch.setattr(downloader, "download_text", fake_download_text)

    paths = downloader.download_volumes(tmp_path, end_volume=1, workers=4)

    assert paths == [existing]
    assert json.loads(existing.read_text(encoding="utf-8"))[0]["title"] == "已有"
