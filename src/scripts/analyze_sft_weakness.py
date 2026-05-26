"""分析 SFT 数据上模型的薄弱维度——按朝代/作者/题目主题分组计算逐样本 loss。"""
import sys; sys.path.insert(0, 'src')
import json, re, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig
from training.checkpoint import load_checkpoint
from training.sft_dataset import load_sft_arrays

def parse_prompt(text):
    """从编码后文本中提取朝代、作者、题目。字段在同一行，需要非贪婪匹配。"""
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

def theme_keywords(title):
    """从题目中提取主题关键词。"""
    themes = {
        '春': '春', '夏': '夏', '秋': '秋', '冬': '冬',
        '月': '月', '夜': '夜', '雨': '雨', '雪': '雪', '风': '风', '云': '云',
        '山': '山', '水': '水', '江': '江', '湖': '湖', '海': '海',
        '花': '花柳', '梅': '花柳', '柳': '花柳', '竹': '竹松', '松': '竹松',
        '送': '送别', '别': '送别', '赠': '赠送', '寄': '寄赠', '和': '唱和',
        '怀': '怀古', '古': '怀古', '寺': '寺庙', '僧': '寺庙',
        '醉': '饮酒', '酒': '饮酒', '梦': '梦', '闲': '闲适',
        '哭': '哀悼', '悼': '哀悼', '悲': '感伤', '愁': '感伤',
    }
    for keyword, theme in themes.items():
        if keyword in title:
            return theme
    return '其他'

# Load model and data
def load_model(path):
    ckpt = load_checkpoint(path, map_location='cpu')
    cfg = GPTConfig(**ckpt['model_config'])
    model = GPT(cfg)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt

print('Loading pretrain model...')
model_pre, ckpt = load_model('outputs/runs/qijue_char/ckpt_final.pt')
itos = ckpt['vocab']['itos']

print('Loading SFT model...')
model_sft, _ = load_model('outputs/runs/qijue_sft_medium/ckpt_best.pt')

print('Loading SFT data...')
train_x, train_y, val_x, val_y, meta = load_sft_arrays('data/processed/sft_qijue')

# Per-example loss (逐个样本，准确计算)
print(f'Evaluating {len(val_x)} val examples (pretrain + SFT)...')
t0 = time.time()
results = []
for idx in range(len(val_x)):
    xb = torch.from_numpy(np.asarray(val_x[idx:idx+1], dtype=np.int64))
    yb = torch.from_numpy(np.asarray(val_y[idx:idx+1], dtype=np.int64))
    with torch.no_grad():
        _, loss_pre = model_pre(xb, yb)
        _, loss_sft = model_sft(xb, yb)

    # Only parse prompt text (before 正文：)
    tokens = val_x[idx].tolist()
    text = ''.join(itos.get(str(t), '') for t in tokens if t > 0)
    prompt_part = text.split('正文：')[0] + '正文：' if '正文：' in text else text
    meta_info = parse_prompt(prompt_part)

    results.append({
        'idx': idx,
        '朝代': meta_info.get('朝代', '未知'),
        '作者': meta_info.get('作者', '未知'),
        '题目': meta_info.get('题目', ''),
        '主题': theme_keywords(meta_info.get('题目', '')),
        'loss_pre': loss_pre.item(),
        'loss_sft': loss_sft.item(),
        'loss_delta': loss_pre.item() - loss_sft.item(),  # positive = SFT improved
    })

    if (idx + 1) % 500 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (idx + 1) * (len(val_x) - idx - 1)
        print(f'  {idx+1}/{len(val_x)}  ({elapsed:.0f}s elapsed, ETA {eta:.0f}s)')

# ── Report ──
print('\n' + '='*63)
print('  预训练 → SFT 验证集 Loss 对比分析')
print('='*63)

def print_group(title, items, key_loss='loss_pre', show_delta=True):
    print(f'\n## {title}')
    hdr = f'  {"":<12} {"预训练":>8} {"SFT后":>8} {"改善":>8}  {"数量":>6}'
    print(hdr)
    print('  ' + '-'*(len(hdr)-2))
    for row in items:
        pre, sft = row[key_loss], row.get('loss_sft', row.get(key_loss, 0))
        delta = pre - sft
        name = row.get('name', '')
        cnt = row.get('cnt', 0)
        sig = '↑' if delta > 0 else '↓' if delta < 0 else '·'
        print(f'  {name:<12} {pre:>7.3f}  {sft:>7.3f}  {delta:>+6.3f}{sig}  {cnt:>5}')

# By dynasty
by_dynasty = defaultdict(list)
for r in results:
    d = r['朝代'] if r['朝代'] else '未知'
    by_dynasty[d].append(r)
dynasty_stats = []
for d, items in by_dynasty.items():
    dynasty_stats.append({
        'name': d,
        'loss_pre': np.mean([it['loss_pre'] for it in items]),
        'loss_sft': np.mean([it['loss_sft'] for it in items]),
        'cnt': len(items),
    })
print_group('按朝代', sorted(dynasty_stats, key=lambda x: -x['loss_pre']))

# By theme
by_theme = defaultdict(list)
for r in results:
    by_theme[r['主题']].append(r)
theme_stats = []
for t, items in by_theme.items():
    if len(items) >= 3:  # min samples for meaningful comparison
        theme_stats.append({
            'name': t,
            'loss_pre': np.mean([it['loss_pre'] for it in items]),
            'loss_sft': np.mean([it['loss_sft'] for it in items]),
            'cnt': len(items),
        })
print_group('按题目主题 (≥3首)', sorted(theme_stats, key=lambda x: -x['loss_pre']))

# SFT improvement breakdown: where did SFT help most/least?
print(f'\n## SFT 改善最大的主题 (top 8)')
theme_sorted = sorted(theme_stats, key=lambda x: -(x['loss_pre'] - x['loss_sft']))
print_group('', theme_sorted[:8], key_loss='loss_pre')

print(f'\n## SFT 改善最小/退步的主题 (bottom 5)')
print_group('', theme_sorted[-5:], key_loss='loss_pre')

# Biggest individual improvements
results.sort(key=lambda r: -(r['loss_delta']))
print(f'\n## SFT 改善最大的 10 首')
for r in results[:10]:
    print(f'  pre={r["loss_pre"]:.3f} → sft={r["loss_sft"]:.3f}  Δ={r["loss_delta"]:+.3f}  [{r["朝代"]}] {r["作者"]}  {r["题目"]}')

results.sort(key=lambda r: r['loss_delta'])
print(f'\n## SFT 后反而变差的 10 首')
for r in results[:10]:
    print(f'  pre={r["loss_pre"]:.3f} → sft={r["loss_sft"]:.3f}  Δ={r["loss_delta"]:+.3f}  [{r["朝代"]}] {r["作者"]}  {r["题目"]}')

# Summary
avg_pre = np.mean([r['loss_pre'] for r in results])
avg_sft = np.mean([r['loss_sft'] for r in results])
improved = sum(1 for r in results if r['loss_delta'] > 0)
print(f'\n## 汇总')
print(f'  预训练 avg loss: {avg_pre:.4f}')
print(f'  SFT 后 avg loss: {avg_sft:.4f}')
print(f'  改善幅度:         {avg_pre - avg_sft:+.4f} ({100*(avg_pre-avg_sft)/avg_pre:.2f}%)')
print(f'  SFT 改善的样本:    {improved}/{len(results)} ({100*improved/len(results):.1f}%)')
