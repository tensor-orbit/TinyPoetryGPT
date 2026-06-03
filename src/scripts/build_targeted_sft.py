"""从 open-chinese 提取薄弱主题经典诗 + 手动补充名篇，构建针对性 SFT 样本。"""
# ruff: noqa: E402,I001

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'src')

from scripts.build_poetry_collection_dataset import (
    classify_style,
    extract_clauses,
    format_regulated_body,
    iter_poems,
)
from scripts.build_sft_dataset import build_structured_prompt, normalize_response

# ── 手动补充的经典名篇 (不在 open-chinese 中) ──
MANUAL_EXAMPLES = [
    # 赤壁相关
    ("<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：苏轼\n题目：前赤壁赋后\n正文：\n",
     "大江东去浪淘尽，千古风流人物空。故垒西边人道是，三国周郎赤壁红。\n<|end|>"),
    # 赠送经典
    ("<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：苏轼\n题目：赠刘景文\n正文：\n",
     "荷尽已无擎雨盖，菊残犹有傲霜枝。一年好景君须记，最是橙黄橘绿时。\n<|end|>"),
    # 唱和经典
    ("<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：苏轼\n题目：和子由渑池怀旧\n正文：\n",
     "人生到处知何似，应似飞鸿踏雪泥。泥上偶然留指爪，鸿飞那复计东西。\n<|end|>"),
    # 怀古经典
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：杜牧\n题目：泊秦淮\n正文：\n",
     "烟笼寒水月笼沙，夜泊秦淮近酒家。商女不知亡国恨，隔江犹唱后庭花。\n<|end|>"),
    ("<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：王安石\n题目：泊船瓜洲\n正文：\n",
     "京口瓜洲一水间，钟山只隔数重山。春风又绿江南岸，明月何时照我还。\n<|end|>"),
    # 唱和
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：杜牧\n题目：酬张祜处士见寄长句四韵\n正文：\n",
     "七子论诗谁似公，曹刘须在指挥中。荐衡昔日知文举，乞火无人作蒯通。\n<|end|>"),
    # 铜雀台
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：杜牧\n题目：赤壁\n正文：\n",
     "折戟沉沙铁未销，自将磨洗认前朝。东风不与周郎便，铜雀春深锁二乔。\n<|end|>"),
    # 乌衣巷
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：刘禹锡\n题目：乌衣巷\n正文：\n",
     "朱雀桥边野草花，乌衣巷口夕阳斜。旧时王谢堂前燕，飞入寻常百姓家。\n<|end|>"),
    # 更多怀古
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：李白\n题目：越中览古\n正文：\n",
     "越王勾践破吴归，义士还家尽锦衣。宫女如花满春殿，只今惟有鹧鸪飞。\n<|end|>"),
    ("<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：刘禹锡\n题目：石头城\n正文：\n",
     "山围故国周遭在，潮打空城寂寞回。淮水东边旧时月，夜深还过女墙来。\n<|end|>"),
    # 禅寺
    ("<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：苏轼\n题目：题西林壁\n正文：\n",
     "横看成岭侧成峰，远近高低各不同。不识庐山真面目，只缘身在此山中。\n<|end|>"),
]

def encode_example(prompt, response, stoi, block_size, pad_id):
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
    response_ids = [stoi[ch] for ch in response if ch in stoi]
    if len(prompt_ids) == 0 or len(response_ids) == 0:
        return None, None
    full = prompt_ids + response_ids
    if len(full) > block_size + 1:
        return None, None
    x_ids = full[:-1]
    y_ids = full[1:]
    target_start = max(0, len(prompt_ids) - 1)
    masked = [tid if idx >= target_start else -1 for idx, tid in enumerate(y_ids)]
    x = np.full((block_size,), pad_id, dtype=np.uint16)
    y = np.full((block_size,), -1, dtype=np.int32)
    x[:len(x_ids)] = np.asarray(x_ids, dtype=np.uint16)
    y[:len(masked)] = np.asarray(masked, dtype=np.int32)
    return x, y

# Load vocab
meta = json.load(open('data/processed/sft_augmented/meta.json'))
stoi = {str(k): int(v) for k, v in meta['stoi'].items()}
pad_id = int(meta['sft']['pad_id'])
block_size = int(meta['sft']['block_size'])

# ── 从 open-chinese 提取目标诗 ──
target_keywords = ['赤壁', '乌衣巷', '铜雀台', '金陵怀古', '渑池', '西林壁', '宫词']
poem_examples = []  # (prompt, response, keyword)

for p in iter_poems('data/raw/open_chinese'):
    style = classify_style(p.content)
    if style != '七言绝句':
        continue
    title = p.title or ''
    for kw in target_keywords:
        if kw in title:
            clauses = extract_clauses(p.content)
            body = format_regulated_body(clauses)
            if not body.strip():
                continue
            prompt = build_structured_prompt(
                style='七言绝句', dynasty=p.dynasty,
                author=p.author, title=p.title,
            )
            poem_examples.append((prompt, normalize_response(body), kw))
            break

print(f'From open-chinese: {len(poem_examples)} target poems')
for kw in target_keywords:
    count = sum(1 for _, _, k in poem_examples if k == kw)
    print(f'  {kw}: {count}')

# ── 编码所有目标样本 ──
all_targets = []

# Open-chinese poems (5x copies)
for prompt, response, _kw in poem_examples:
    x, y = encode_example(prompt, response, stoi, block_size, pad_id)
    if x is not None:
        for _ in range(5):
            all_targets.append((x, y))

# Manual examples (10x copies - more weight since they're hand-picked)
for prompt, response in MANUAL_EXAMPLES:
    x, y = encode_example(prompt, response, stoi, block_size, pad_id)
    if x is not None:
        for _ in range(10):
            all_targets.append((x, y))

print(f'\nTarget examples (5-10x): {len(all_targets)} total')

# ── Merge with existing augmented training data ──
print('Loading existing augmented train data...')
existing = np.load('data/processed/sft_augmented/train.npz')
existing_x, existing_y = existing['input_ids'], existing['target_ids']

# Combine
new_x = [existing_x] + [np.expand_dims(t[0], 0) for t in all_targets]
new_y = [existing_y] + [np.expand_dims(t[1], 0) for t in all_targets]
combined_x = np.concatenate(new_x)
combined_y = np.concatenate(new_y)

# Shuffle
rng = np.random.RandomState(42)
indices = rng.permutation(len(combined_x))
combined_x = combined_x[indices]
combined_y = combined_y[indices]

# Save
out_dir = Path('data/processed/sft_targeted')
out_dir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_dir / 'train.npz', input_ids=combined_x, target_ids=combined_y)

# Keep val unchanged
shutil.copy('data/processed/sft_augmented/val.npz', out_dir / 'val.npz')

# Meta
new_meta = dict(meta)
new_meta['data_stats'] = dict(meta.get('data_stats', {}))
new_meta['data_stats'].update({
    'task': 'sft_targeted',
    'train_examples': len(combined_x),
    'targeted_examples': len(all_targets),
    'target_keywords': target_keywords,
    'manual_examples': len(MANUAL_EXAMPLES),
})
json.dump(new_meta, open(out_dir / 'meta.json', 'w'), ensure_ascii=False, indent=2)

print(f'\nSaved to {out_dir}:')
print(f'  train: {len(combined_x):,} examples ({len(all_targets):,} targeted)')
print(f'  val:   {len(np.load(out_dir / "val.npz")["input_ids"]):,} examples')
