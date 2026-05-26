# 数据集设计规范：Tiny PoetryGPT

## 1. 数据目标

模型要学会两件事：

1. 中文诗歌的形式：短句、换行、标点、节奏
2. 技术主题表达：Transformer、GPU、RAG、芯片、张量等词汇和意象

## 2. 数据类型

### 2.1 传统诗歌文本

格式：`data/raw/classical_poems.txt`

每首诗之间用空行隔开。

示例：

```text
春眠不觉晓，
处处闻啼鸟。
夜来风雨声，
花落知多少。

白日依山尽，
黄河入海流。
欲穷千里目，
更上一层楼。
```

### 2.2 技术诗 JSONL

格式：`data/examples/tech_poems_sample.jsonl` 或自行放入 `data/raw/*.jsonl`

每行一个 JSON object。

字段：

```json
{
  "theme": "Transformer",
  "style": "七言绝句",
  "mood": "星空感",
  "keywords": ["注意力", "查询", "键值", "向量"],
  "body": "千层注意映星河，\n万语相连入矩罗。\n一念查询寻键值，\n浮光尽在向量波。"
}
```

必填字段：

- `theme`
- `style`
- `mood`
- `body`

可选字段：

- `keywords`
- `source`
- `notes`

## 3. 统一训练格式

所有样本最终转换为：

```text
<|poem|>
主题：Transformer
风格：七言绝句
情绪：星空感
关键词：注意力, 查询, 键值, 向量
正文：
千层注意映星河，
万语相连入矩罗。
一念查询寻键值，
浮光尽在向量波。
<|end|>
```

传统诗歌没有标签时，可以使用默认或规则推断：

```text
<|poem|>
主题：自然
风格：五言绝句
情绪：闲适
关键词：
正文：
春眠不觉晓，
处处闻啼鸟。
夜来风雨声，
花落知多少。
<|end|>
```

## 3.1 SFT 训练格式

SFT 数据不再把整段文本都作为 loss 目标，而是拆成 prompt 和 response：

```json
{
  "prompt": "<|poem|>\n主题：GPU\n正文：\n",
  "response": "万核燃深夜，\n矩阵起长风。\n<|end|>"
}
```

或者继续使用技术诗 JSONL 的 `theme/style/mood/keywords/body` 字段，由
`build_sft_dataset.py` 自动转换为 prompt/response。

构建后的 SFT 数据保存为：

```text
train.npz
val.npz
meta.json
sft_report.json
```

其中：

- `input_ids` 是固定长度模型输入。
- `target_ids` 是监督目标。
- prompt 和 padding 位置的 `target_ids` 为 `-1`，训练时不参与 loss。
- response 部分保留真实 token id，只训练模型“如何回答/生成正文”。

这对应 instruction tuning 中常见的 assistant-only loss。它避免模型把用户问题或
prompt 模板也当作需要复述的答案。

## 4. 数据清洗规则

### 4.1 基础清洗

必须执行：

- 去除首尾空白
- 统一换行符为 `\n`
- 统一中文标点
- 移除 HTML 标签
- 移除 URL
- 移除明显广告、版权水印
- 合并连续空行
- 去重

### 4.2 长度过滤

建议规则：

- 正文少于 8 个中文字符：丢弃
- 正文超过 512 个字符：MVP 阶段丢弃
- 单行超过 80 字符：可疑，记录 warning
- 非法字符比例超过 20%：丢弃

### 4.3 字符白名单

允许：

- 中文字符
- 英文字母
- 数字
- 常用中文标点
- 常用英文标点
- 换行
- `<|poem|>`、`<|end|>` 等特殊标记字符

### 4.4 去重

去重级别：

1. 完全相同正文去重
2. 去标点后相同去重
3. 可选：simhash 近似去重

MVP 只要求前两项。

## 5. 标签规则

### 5.1 风格推断

```text
4 行，每行 5 字左右 → 五言绝句
4 行，每行 7 字左右 → 七言绝句
8 行，每行 5 字左右 → 五言律诗
8 行，每行 7 字左右 → 七言律诗
其他 → 古风/现代诗
```

### 5.2 主题推断

MVP 可以用关键词规则：

```text
山/月/风/雨/花/鸟 → 自然
别/愁/泪/归/梦 → 离别
君/国/城/关/战 → 家国
酒/琴/书/茶 → 雅趣
```

技术诗由 JSONL 明确给出主题。

## 6. 训练/验证划分

默认：

```text
train: 95%
val: 5%
```

要求：

- 使用固定 seed
- 同一首诗不可同时出现在 train 和 val
- 保存划分统计

## 7. 字符级 Vocabulary

MVP 使用 char-level tokenizer。

`meta.json` 必须包含：

```json
{
  "vocab_size": 1234,
  "itos": {"0": "\n", "1": "一"},
  "stoi": {"\n": 0, "一": 1},
  "special_tokens": ["<|poem|>", "<|end|>"],
  "data_stats": {
    "num_samples": 10000,
    "train_tokens": 1000000,
    "val_tokens": 50000
  }
}
```

注意：在当前 char-level 实现中，`<|poem|>` 和 `<|end|>` 按普通字符序列处理。

SFT 继续复用预训练阶段的词表，因此不能引入大量词表外字符。比如只用古诗数据预训练
出的词表，很可能不包含 `Transformer`、`GPU`、`token` 等英文技术词。遇到这种情况，
应先重建包含目标字符的预训练数据，或在后续版本切换到 BPE tokenizer。

## 8. 数据质量报告

`build_char_dataset.py` 应输出：

```text
num_raw_samples
num_kept_samples
num_dropped_too_short
num_dropped_too_long
num_dropped_invalid
num_duplicates
train_tokens
val_tokens
vocab_size
top_50_chars
```

并保存到：

```text
data/processed/dataset_report.json
```

## 9. 最小样例数据

仓库应提供 `data/examples/tech_poems_sample.jsonl`：

```json
{"theme":"Transformer","style":"七言绝句","mood":"星空感","keywords":["注意力","查询","键值","向量"],"body":"千层注意映星河，\n万语相连入矩罗。\n一念查询寻键值，\n浮光尽在向量波。"}
{"theme":"GPU","style":"五言绝句","mood":"热血","keywords":["万核","矩阵","算力","深夜"],"body":"万核燃深夜，\n矩阵起长风。\n一灯连算海，\n星火入苍穹。"}
{"theme":"RAG","style":"七言绝句","mood":"理性","keywords":["检索","知识库","生成","答案"],"body":"万卷归来入索端，\n一灯照破旧疑难。\n生成不作凭空语，\n先问群书第几栏。"}
```

## 10. 版权与合规

公开 demo 优先使用：

- 公版古典诗词
- 用户原创技术诗
- 用户自有短文本
- 明确授权数据集

避免：

- 大规模抓取现代诗
- 未授权书籍
- 未授权在线内容全文
- 受版权保护的长文本复制
