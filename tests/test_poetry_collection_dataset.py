"""open-chinese 诗歌总集接入测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sample_regulated import build_regulated_prompt, constrain_body
from scripts.build_poetry_collection_dataset import (
    build_poetry_collection_dataset,
    classify_style,
    extract_clauses,
    format_regulated_body,
    read_volume,
)


def write_volume(path: Path) -> None:
    """写入一个最小 open-chinese 分卷样本。"""
    data = [
        {
            "uuid": "qijue-1",
            "title": "早发白帝城",
            "author": "李白",
            "content": "朝辞白帝彩云间，千里江陵一日还。\n两岸猿声啼不住，轻舟已过万重山。",
            "dynasty": "唐",
            "collection_info": {"collection": "御定全唐诗"},
        },
        {
            "uuid": "wujue-1",
            "title": "静夜思",
            "author": "李白",
            "content": "床前明月光，疑是地上霜。\n举头望明月，低头思故乡。",
            "dynasty": "唐",
            "collection_info": {"collection": "御定全唐诗"},
        },
        {
            "uuid": "noisy",
            "title": "缺字",
            "author": "佚名",
            "content": "青山□□白云间，千里江陵一日还。\n两岸猿声啼不住，轻舟已过万重山。",
            "dynasty": "唐",
            "collection_info": {"collection": "御定全唐诗"},
        },
    ]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_classify_style_from_punctuated_content() -> None:
    """可以从逗号和句号切出七言绝句。"""
    content = "朝辞白帝彩云间，千里江陵一日还。\n两岸猿声啼不住，轻舟已过万重山。"
    assert extract_clauses(content) == [
        "朝辞白帝彩云间",
        "千里江陵一日还",
        "两岸猿声啼不住",
        "轻舟已过万重山",
    ]
    assert classify_style(content) == "七言绝句"


def test_build_qijue_dataset_outputs_bins(tmp_path: Path) -> None:
    """七绝数据构建会输出 bin、meta 和报告。"""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    write_volume(raw_dir / "volume_001.json")
    out_dir = tmp_path / "processed"

    report = build_poetry_collection_dataset(raw_dir, out_dir, style="七言绝句", dynasty="唐")

    assert report["num_raw_samples"] == 3
    assert report["num_kept_samples"] == 1
    assert report["drop_reasons"]["style"] >= 1
    assert report["drop_reasons"]["noisy"] == 1
    assert (out_dir / "train.bin").exists()
    assert (out_dir / "val.bin").exists()
    assert (out_dir / "meta.json").exists()
    assert np.fromfile(out_dir / "train.bin", dtype=np.uint16).size > 0


def test_read_volume_and_format_body(tmp_path: Path) -> None:
    """分卷读取和正文格式化保持七绝形状。"""
    raw = tmp_path / "volume_001.json"
    write_volume(raw)
    poems = read_volume(raw)
    body = format_regulated_body(extract_clauses(poems[0].content))
    assert poems[0].title == "早发白帝城"
    assert body.splitlines() == [
        "朝辞白帝彩云间，",
        "千里江陵一日还。",
        "两岸猿声啼不住，",
        "轻舟已过万重山。",
    ]


def test_regulated_prompt_and_constraint() -> None:
    """结构约束采样会裁成四句七字。"""
    prompt = build_regulated_prompt(style="七言绝句", dynasty="唐", topic="春雨", first_line="春风一夜到江城，")
    assert "体裁：七言绝句" in prompt
    assert "题目：春雨" in prompt
    assert "春风一夜到江城，" in prompt
    raw = "正文：\n青山不改旧时春明月随风照水滨一夜花开人未到江城归梦入星津<|end|>"
    poem = constrain_body(raw, "七言绝句")
    assert poem.splitlines() == [
        "青山不改旧时春，",
        "明月随风照水滨。",
        "一夜花开人未到，",
        "江城归梦入星津。",
    ]
