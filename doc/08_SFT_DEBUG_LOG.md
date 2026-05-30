# SFT 调试日志

六轮 SFT 过程中踩过的坑，按发现顺序记录。

## 1. Prompt 格式不匹配

**现象**：科技诗使用"主题/风格/情绪/关键词"格式生成，模型输出全是传统唐诗（如"不因风俗更相应，眼看天地生愁思"），完全没科技风味。

**根因**：模型预训练 + 前三轮 SFT 全用的是 `体裁/朝代/作者/题目` prompt 格式。突然换一个全新的 prompt 模板，模型不知道怎么回应。

**修复**：所有科技诗 prompt 改为标准格式：
```
<|poem|>
体裁：七言绝句
朝代：今
作者：科技诗人
题目：GPU
正文：
```

**教训**：SFT 数据必须用和预训练一致的 prompt 模板。如果要在新格式上做行为改变，需要大量对应格式的训练数据。

## 2. 英文缩写 OOV

**现象**：科技诗 prompt 中的"GPU"被丢弃，模型生成的诗歌中没有出现任何科技词汇。

**根因**：预训练词表包含 7908 个汉字，不包含英文字母。`encode_known()` 中 `if char in stoi` 会跳过所有英文字母，导致 prompt 中的 "GPU" 等关键词被悄悄删除。

测试发现以下字符全是 OOV：`G P U C D A K V Q F I O S B E T M R L N H`

**修复**：将所有 90 首科技诗中的英文缩写替换为中文等价词：
- GPU → （从关键词和正文中移除）
- CUDA → 核芯
- ReLU → 激活
- QKV → 查询键值
- BERT/GPT → 预训练模型/生成模型
- 等约 40 个替换

**教训**：SFT 前务必检查 prompt 中每个字符是否在词表中。英文缩写对中文模型是不可见的。

## 3. 诗句换行格式

**现象**：科技诗生成的诗歌行数不稳定（3 行或 2 行），或者所有文字挤在一行。

**根因**：
- 原因 A：科技诗 JSONL 中 `body` 字段使用 `，。` 标点分隔而非 `\n` 换行
- 原因 B：`\n` 字符在此项目中与 pad token 共享 id=0。当诗句末尾没有 `\n` 时，模型无法区分"换行"和"padding"

**修复**：将所有 90 首科技诗改为 `\n` 换行的四行格式：
```
万核齐鸣夜未央，
并行千路算微光。
浮点如星争闪烁，
一朝收敛出华章。
```

同时确认原始唐诗训练数据也是 `\n` 换行格式，确保一致性。

## 4. 科技诗比例失衡

**现象**：不同轮次出现完全不同的结果——
- 0.5% 科技诗（900 条混在 170k 中）：完全没效果
- 5% 科技诗（2700 条混在 52k 中）：偶有科技词但极不稳定
- 47% 科技诗（18k 条混在 38k 中）：稳定出现科技词，有轻度过拟合
- 55% 科技诗（18k 条混在 33k 中）：明显过拟合，大量背诵

**根因**：90 首科技诗太少。比例低时信号被淹没，比例高时模型只能靠背诵来降低 loss。

**修复**：最终选用 47% 比例 + 200 步短训练（0.17 epoch）来平衡信号强度和过拟合风险。

**教训**：少样本 SFT 中，比例和 epoch 数需要仔细调优。如果数据量够大（500+ 首科技诗），比例和 epoch 的选择会更宽容。

## 5. Val Loss 误导 checkpoint 选择

**现象**：`ckpt_best.pt` 总是 step 0（训练起点），即使后面的 step 在科技诗生成上表现更好。

**根因**：验证集全部是唐诗。科技诗训练数据对应的输入-输出对在验证集上完全不存在，导致模型在学科技诗时 val loss 上升。`ckpt_best.pt` 选择最小 val loss 的 checkpoint，所以永远选 step 0。

**修复**：手动指定 checkpoint step 或使用 `ckpt_final.pt`：
```bash
# 不用 ckpt_best.pt
python src/train_sft.py --init-from outputs/runs/qijue_sft_tech_final/ckpt_final.pt
```

**教训**：当 SFT 引入全新领域时，val loss 不应作为 checkpoint 选择的唯一标准。需要加入新领域的验证样本，或者人工判断生成质量选 checkpoint。

## 6. 逐样本 loss vs batch loss

**现象**：用 batch_size=32 计算 batch loss，然后把这个值赋予 batch 中 32 个样本，按主题排序时发现排序不准。

**根因**：batch loss 是一个 batch 的平均值，不能代表单个样本的 loss。特别是在响应长度差异大的 SFT 数据中，同一个 batch 里的样本 loss 可能差好几倍。

**修复**：弱点分析脚本改为 batch_size=1 逐样本计算：
```python
# 改动前：batch loss
xb = val_x[start:end]; yb = val_y[start:end]
_, loss = model(xb, yb)
for i in range(end-start):
    results.append({'loss': loss.item()})  # 所有样本用同一个 batch loss

# 改动后：per-example loss
for idx in range(len(val_x)):
    xb = val_x[idx:idx+1]; yb = val_y[idx:idx+1]
    _, loss = model(xb, yb)
    results.append({'loss': loss.item()})  # 每个样本独有 loss
```

## 7. 过拟合信号识别

**现象**：第六轮训练后，生成的科技诗中出现了"万亿浮点穿云过，一夜东风绿满城"——与训练数据"万亿浮点穿云过，一夜东风绿满川"几乎一字不差。

**判断标准**：
- train loss 持续下降但 val loss 上升 → 过拟合
- 生成文本与训练数据高相似度 → 背诵而非创作
- 同一 prompt 多次生成结果高度相似 → 失去了多样性

**教训**：少样本 SFT 中过拟合是常态而非异常。需要主动监控 train/val loss 的分化，以及生成文本的多样性。

## 8. 代码中的 `!=` 与 Bash heredoc 的冲突

**现象**：在 bash heredoc 中写 Python 代码时，`if x != y:` 总是报 `SyntaxError`。

**根因**：zsh/bash 在 heredoc 中仍然会对 `!` 进行历史扩展。即使使用单引号限定符 `<< 'EOF'` 也无法完全避免。

**修复**：用 `not (x == y)` 替代 `x != y`，或在运行前执行 `set +H` 禁用历史扩展。
