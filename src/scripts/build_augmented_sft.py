"""分析 SFT 训练数据的主题分布，构建弱主题过采样数据集。

目标：唱和、赠送、怀古、寺庙、冬、宫廷颂 等弱项过采样 3x。
"""
# ruff: noqa: E402,I001

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, 'src')

from training.sft_dataset import load_sft_arrays


def parse_prompt(text):
    result = {'朝代': '', '作者': '', '题目': ''}
    for field, next_fields in [
        ('朝代', r'(?:作者：|题目：|正文：|$)'),
        ('作者', r'(?:题目：|正文：|$)'),
        ('题目', r'(?:正文：|$)'),
    ]:
        pattern = field + r'：(.+?)' + next_fields
        m = re.search(pattern, text)
        if m:
            result[field] = m.group(1).strip()
    return result

def classify_theme(title):
    """细粒度主题分类"""
    title = title or ''
    # Weak themes we want to oversample
    if re.search(r'和|酬|答|次韵|依韵|用韵|步韵|奉和|见和|见寄|见示|见赠|见怀', title):
        return '唱和'
    if re.search(r'送|别|饯|留别|赠别|送归|送还', title):
        return '送别'
    if re.search(r'赠|寄|示|呈|上|献|投|遗|与', title):
        return '赠送'
    if re.search(r'怀古|咏史|读史|古|故都|故宫|故城|陵|墓|碑|祠|庙|遗迹|旧居|故宅', title):
        return '怀古'
    if re.search(r'寺|院|庵|观|庙|祠|宫|塔|经|偈|颂|禅|僧|道|仙|佛', title):
        return '寺庙'
    if re.search(r'宫词|宫|阙|殿|苑|御|驾|郊庙|乐章|享|祀|祭|封禅|明堂', title):
        return '宫廷颂'
    if re.search(r'冬|雪|寒|腊|岁暮|岁晚|除夜|元日|冬至|小寒|大寒', title):
        return '冬'
    if re.search(r'悼|哭|挽|哀|吊|伤|悲|叹|感怀|感旧|怀旧|忆', title):
        return '感伤'
    if re.search(r'酒|醉|饮|酌|宴|酣|觞|杯', title):
        return '饮酒'
    if re.search(r'梦|睡|眠|寤', title):
        return '梦'
    if re.search(r'闲|隐|居|归|退|休|田|村|野|幽|静|寂', title):
        return '闲适'
    # Default: nature/landscape
    return '自然风景'

# Load training data
print('Loading SFT training data...')
train_x, train_y, val_x, val_y, meta = load_sft_arrays('data/processed/sft_qijue')
itos = meta['itos']

# Classify each training sample
print(f'Classifying {len(train_x)} training samples...')
themes = []
for idx in range(len(train_x)):
    tokens = train_x[idx].tolist()
    text = ''.join(itos.get(str(t), '') for t in tokens if t > 0)
    prompt_part = text.split('正文：')[0] + '正文：' if '正文：' in text else text
    info = parse_prompt(prompt_part)
    theme = classify_theme(info.get('题目', ''))
    themes.append(theme)
    if (idx + 1) % 10000 == 0:
        print(f'  {idx+1}/{len(train_x)}...')

# Distribution
counter = Counter(themes)
print(f'\n### 训练数据主题分布 ({len(train_x):,} 条)')
print(f'{"主题":<10} {"数量":>8} {"占比":>8}')
print('-' * 26)
for theme, count in counter.most_common():
    print(f'{theme:<10} {count:>8} {100*count/len(train_x):>7.1f}%')

# ── Build augmented dataset ──
WEAK_THEMES = {'唱和', '送别', '赠送', '怀古', '寺庙', '宫廷颂', '冬', '感伤', '饮酒', '闲适'}
OVERSAMPLE = 3

print(f'\n### 构建增强数据集 (弱主题 {OVERSAMPLE}x 过采样)')
print(f'弱主题列表: {sorted(WEAK_THEMES)}')

# Collect indices by theme
indices_by_theme = defaultdict(list)
for idx, t in enumerate(themes):
    indices_by_theme[t].append(idx)

augmented_indices = []
for theme, indices in sorted(indices_by_theme.items()):
    if theme in WEAK_THEMES:
        # Oversample: repeat 3x
        repeated = indices * OVERSAMPLE
        augmented_indices.extend(repeated)
        print(f'  {theme:<10} {len(indices):>6} -> {len(repeated):>6} (x{OVERSAMPLE})')
    else:
        augmented_indices.extend(indices)
        print(f'  {theme:<10} {len(indices):>6} -> {len(indices):>6} (keep)')

random.Random(42).shuffle(augmented_indices)
print(f'\n  原始: {len(train_x):,} 条, 增强: {len(augmented_indices):,} 条')

# Save augmented dataset
out_dir = Path('data/processed/sft_augmented')
out_dir.mkdir(parents=True, exist_ok=True)

augmented_x = train_x[augmented_indices]
augmented_y = train_y[augmented_indices]
np.savez_compressed(out_dir / 'train.npz', input_ids=augmented_x, target_ids=augmented_y)
# Keep val unchanged
np.savez_compressed(out_dir / 'val.npz', input_ids=val_x, target_ids=val_y)

# Meta
aug_meta = dict(meta)
aug_meta['data_stats'] = dict(meta.get('data_stats', {}))
aug_meta['data_stats'].update({
    'task': 'sft_augmented',
    'train_examples': len(augmented_x),
    'val_examples': len(val_x),
    'original_train': len(train_x),
    'oversample_x': OVERSAMPLE,
    'weak_themes': sorted(WEAK_THEMES),
    'theme_distribution': dict(counter),
})
json.dump(aug_meta, open(out_dir / 'meta.json', 'w'), ensure_ascii=False, indent=2)

print(f'\n增强数据集已保存: {out_dir}')
print(f'  train.npz: {len(augmented_x):,} 条')
print(f'  val.npz:   {len(val_x):,} 条')
