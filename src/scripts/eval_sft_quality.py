"""用典故丰富的 prompt 评估 SFT 前后大模型在弱主题上的生成质量。"""
# ruff: noqa: E402,I001

import sys

import torch

sys.path.insert(0, 'src')

from model import GPT, GPTConfig
from training.checkpoint import load_checkpoint

# ============================================================
# 典故丰富的测试 Prompts
# ============================================================
TEST_PROMPTS = {
    # ── 送别（含典故：折柳/阳关/灞桥/长亭/南浦/孤帆） ──
    "送别·折柳": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：送友人\n正文：\n',
    "送别·阳关": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：送元二使安西\n正文：\n',
    "送别·长亭": '<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：\n题目：长亭送别\n正文：\n',
    "送别·南浦": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：南浦别\n正文：\n',
    "送别·孤帆": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：黄鹤楼送孟浩然之广陵\n正文：\n',

    # ── 唱和（含典故：次韵/用韵/奉和） ──
    "唱和·次韵": '<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：\n题目：次韵王荆公题西太一宫壁\n正文：\n',
    "唱和·奉和": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：奉和圣制从蓬莱向兴庆阁道中留春雨中春望之作应制\n正文：\n',
    "唱和·和友": '<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：\n题目：和子由渑池怀旧\n正文：\n',

    # ── 怀古（含典故：赤壁/乌衣巷/金陵/铜雀台/姑苏） ──
    "怀古·赤壁": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：赤壁\n正文：\n',
    "怀古·乌衣巷": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：乌衣巷\n正文：\n',
    "怀古·金陵": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：金陵怀古\n正文：\n',
    "怀古·铜雀台": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：铜雀台\n正文：\n',

    # ── 赠送（含典故：赠别/寄远） ──
    "赠送·赠友": '<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：\n题目：赠刘景文\n正文：\n',
    "赠送·寄远": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：寄扬州韩绰判官\n正文：\n',

    # ── 禅寺 ──
    "禅寺·题壁": '<|poem|>\n体裁：七言绝句\n朝代：宋\n作者：\n题目：题西林壁\n正文：\n',
    "禅寺·山寺": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：题破山寺后禅院\n正文：\n',

    # ── 控制组（强项） ──
    "强项·春景": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：春景\n正文：\n',
    "强项·秋思": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：秋思\n正文：\n',
    "强项·月夜": '<|poem|>\n体裁：七言绝句\n朝代：唐\n作者：\n题目：静夜思\n正文：\n',
}

def evaluate_checkpoint(ckpt_path, label):
    print(f'\n{"="*60}')
    print(f'  {label}')
    print(f'{"="*60}')

    ckpt = load_checkpoint(ckpt_path, map_location='cpu')
    cfg = GPTConfig(**ckpt['model_config'])
    model = GPT(cfg)
    model.load_state_dict(ckpt['model'])
    model.eval()
    itos = ckpt['vocab']['itos']
    stoi = ckpt['vocab']['stoi']

    for name, prompt in TEST_PROMPTS.items():
        ids = [stoi[ch] for ch in prompt if ch in stoi]
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            out = model.generate(x, max_new_tokens=160, temperature=0.75, top_k=50)
        text = ''.join(itos.get(str(int(i)), '') for i in out[0].tolist())

        if '正文：' in text:
            body = text.split('正文：', 1)[1]
            if '<|end|>' in body:
                body = body.split('<|end|>')[0]
        else:
            body = text

        lines = [line.strip() for line in body.strip().split('\n') if line.strip()]
        # Quality check
        issues = []
        if len(lines) < 4:
            issues.append(f'ONLY {len(lines)} LINES')
        elif len(lines) > 4:
            issues.append(f'{len(lines)} LINES')
        if lines and any(len(line) < 5 or len(line) > 9 for line in lines[:4]):
            bad_lens = [len(line) for line in lines[:4]]
            issues.append(f'LENS: {bad_lens}')

        flag = ' [!{}]'.format(', '.join(issues)) if issues else ''
        print(f'\n  [{name}]{flag}')
        for line in lines[:6]:
            print(f'    {line}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--pre', required=True, help='预训练 checkpoint 路径')
    p.add_argument('--sft', default=None, help='SFT checkpoint 路径 (可选)')
    args = p.parse_args()

    evaluate_checkpoint(args.pre, '预训练模型')

    if args.sft:
        evaluate_checkpoint(args.sft, 'SFT 增强后')
