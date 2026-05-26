# 教程与训练方法重设计

## 背景

当前项目已经跑通了从下载古诗、构建字符级数据集、训练 GPT、采样和评估的完整链路。这个链路适合作为语言模型训练教学 demo，但如果目标是稳定生成“像样的七言绝句”，现有训练方法存在明显上限：

- 训练目标是普通 next-character language modeling，只能学习“古诗文本分布”，不能保证按指令写诗。
- 原始数据缺少真实主题、情绪、关键词标签，当前 prompt 标签多为规则推断或固定值。
- 采样阶段没有体裁约束，模型不会天然稳定输出 4 句、每句 7 字、固定标点或押韵。
- 数据集中诗体、朝代、题材混杂，直接混训会让小模型学到平均风格。

因此，教程和训练方法需要拆成两个目标：

1. 教程目标：清楚展示语言模型训练链路，让读者能复现。
2. 质量目标：通过数据筛选、阶段训练和约束采样，提高古诗生成质量。

## 教程主线

建议把教程从“六篇功能堆叠”改成“三层路线”。

### 第一层：可复现的最小训练闭环

目标是让读者理解语言模型训练发生了什么，而不是追求最强效果。

内容包括：

- 原始文本如何变成 token id。
- 为什么训练语言模型常用 token block 和 optimizer step，而不是严格按诗歌样本算 epoch。
- decoder-only Transformer 如何输入一段上下文并预测下一个 token。
- loss、backward、optimizer step、checkpoint、sampling 的关系。
- 训练过程如何读 loss 曲线、val loss、样例输出。

推荐命令：

```bash
make init
make train-smoke
make sample CKPT=outputs/runs/smoke/ckpt_final.pt
make plot RUN_DIR=outputs/runs/smoke
```

这一层只承诺“跑通”和“能看见模型从乱码到有中文结构”，不承诺写出好诗。

### 第二层：面向古诗质量的单任务训练

目标是让模型先把一个小任务做好，例如“七言绝句生成”。

核心变化：

- 不再直接混训所有诗体。
- 先从数据集中筛选四句、每句七字的诗。
- prompt 只保留稳定字段：体裁、朝代、作者可选、关键词可选。
- 采样阶段加结构约束：四句，每句七字，句尾标点固定。

推荐教程标题：

```text
从会续写到会成诗：训练一个七言绝句小模型
```

推荐训练数据格式：

```text
<|poem|>
体裁：七言绝句
朝代：唐
作者：李白
正文：
朝辞白帝彩云间，
千里江陵一日还。
两岸猿声啼不住，
轻舟已过万重山。
<|end|>
```

注意：预训练阶段不建议放伪造的主题、情绪和关键词。没有可靠标签就不要训练模型相信这些字段。

### 第三层：指令微调与偏好优化

目标是让模型能响应“请写一首关于 X 的七言绝句”。

这一层应该建立在第二层的 checkpoint 上，而不是直接从混合诗词预训练模型开始。

SFT 数据建议分两类：

- 真实元数据指令：根据标题、作者、朝代、体裁构造请求。
- 人工或半人工创作指令：少量高质量主题/关键词/情绪样本。

推荐 SFT 格式：

```text
<|poem|>
体裁：七言绝句
朝代：唐
作者：
题目：春夜
正文：
春风一夜入庭花，
月照疏帘影半斜。
...
<|end|>
```

当前代码已经支持 response-only loss mask。构建 SFT 数据时，prompt 部分会作为输入条件，
但对应 target 会被置为 `-1`，不参与 loss；只有正文和 `<|end|>` 参与训练。

最小验证命令：

```bash
make train-sft-smoke
```

七绝 SFT 路线：

```bash
make data-sft-qijue
make train-sft
```

注意：char-level SFT 复用预训练词表。科技主题如果包含预训练中没出现过的字符，
需要先把这些字符纳入预训练数据，或后续切换到 BPE。

## 训练方法

### 阶段 A：数据审计

每个数据源接入后先生成数据报告，而不是直接训练。

必须统计：

- 样本总数。
- 朝代分布。
- collection 分布。
- 作者分布。
- 行数分布。
- 每行中文字符数分布。
- 五绝、七绝、五律、七律、古风的可识别数量。
- 含缺字符、方框、异体字、明显 OCR 噪声的比例。
- 重复正文数量。

产物：

```text
data/processed/dataset_report.json
data/processed/poem_type_report.json
```

### 阶段 B：体裁专用数据集

先构建专用数据集，而不是一个大而杂的 `data/processed`。

建议目录：

```text
data/processed/
  char_mixed/
  char_qijue/
  char_wujue/
  char_lushi/
  sft_qijue/
```

其中 `char_qijue` 只保留：

- 4 行。
- 每行 7 个中文汉字。
- 不含 `□`、`[]`、明显校勘标记。
- 标点归一化为 `，。`。
- 正文去重。

### 阶段 C：七绝预训练

目的不是让模型懂指令，而是让模型熟悉七绝结构和语言分布。

推荐参数：

```yaml
data:
  processed_dir: data/processed/char_qijue
  block_size: 128

model:
  n_layer: 4
  n_head: 4
  n_embd: 256
  dropout: 0.15

train:
  token_block_batch_size: 32
  gradient_accumulation_steps: 2
  max_optimizer_steps: 3000
  learning_rate: 0.0003
  eval_interval_optimizer_steps: 250
  checkpoint_interval_optimizer_steps: 500
  sample_interval_optimizer_steps: 250
```

解释：

- 七绝样本比混合诗词更短，`block_size=128` 通常足够。
- 小模型更容易过拟合，dropout 可以略高。
- 重点看验证集 loss 和采样格式，不追求训练 loss 一路下降。

### 阶段 D：结构约束采样

采样质量不能只靠模型。七绝输出应使用约束解码：

1. 只生成正文部分。
2. 每句收集 7 个中文汉字。
3. 第 1、2、3、4 句分别补 `，`、`。`、`，`、`。`。
4. 跳过模板字符、换行、英文和异常符号。
5. 遇到重复片段或连续同字时降低候选概率，必要时重采样。

MVP 不需要一开始实现平仄和押韵，但应把接口留出来：

```text
generate_regulated_poem(style="七言绝句", rhyme=None, tonal_check=False)
```

### 阶段 E：SFT

SFT 不要用伪标签大规模合成。建议先做 200-1000 条高质量样本，目标是验证训练闭环和 prompt following。

可自动构造的低风险指令：

```text
请仿照唐代七言绝句的形式写一首诗。
请写一首七言绝句，包含“山”和“月”。
请写一首七言绝句，意境清冷。
```

对于“主题”“情绪”“关键词”，如果原始数据没有对应标签，应作为生成目标数据的一部分人工校验，而不是从原始诗中硬推。

### 阶段 F：评估

评估分为机器规则和人工阅读两层。

机器规则：

- 是否正好 4 句。
- 是否每句 7 个汉字。
- 是否包含异常字符。
- 是否重复。
- 是否命中关键词。
- 是否没有模板泄漏。
- 与训练集最近邻相似度。

人工阅读：

- 语义是否通顺。
- 意象是否协调。
- 是否像古诗而不是词语拼贴。
- 是否符合指定主题。

训练界面中的 `score` 只能作为早期健康指标，不能代表最终审美质量。

## open-chinese/poetry-collection 使用建议

该数据集适合使用，但不建议无筛选直接替换当前数据源。

### 可用性判断

优点：

- 仓库使用 MIT License，适合开源项目引用。
- README 声称收录约 37 万首诗词曲赋，规模大于当前 5 万首唐诗分片。
- 数据统一为 JSON，字段包括 `uuid`、`title`、`author`、`content`、`dynasty`、`collection_info`。
- 按 `volumes/volume_*.json` 组织，每卷约 1000 首，适合分片下载和增量处理。
- 数据已包含去重和统一建模工作，比散抓多个源更利于工程维护。

风险：

- 内容非常杂，包含诗经、楚辞、唐诗、宋诗、宋词、元曲、赋、部分散文。
- 早期卷中有大量《诗经》体、乐府、古风，不适合直接训练七绝。
- 存在异体字、缺字、校勘符号、方框和古文字问题，需要清洗。
- 元数据没有稳定的主题、情绪、关键词标签。
- 仓库仍在更新，训练复现需要固定 commit hash。

### 推荐接入方式

新增下载脚本：

```bash
python src/scripts/download_open_chinese_poetry.py \
  --out-dir data/raw/open_chinese \
  --start-volume 1 \
  --end-volume 370 \
  --workers 8 \
  --ref <固定 commit>
```

新增构建脚本：

```bash
python src/scripts/build_poetry_collection_dataset.py \
  --raw-dir data/raw/open_chinese \
  --out-dir data/processed/char_qijue \
  --style 七言绝句 \
  --dynasty 唐 \
  --exclude-noisy
```

构建逻辑：

1. 读取每个 `volume_*.json`。
2. 取 `content` 作为正文。
3. 清洗标点、空格、校勘符号。
4. 根据行数和每行汉字数识别体裁。
5. 根据 `dynasty`、`collection_info.collection`、`author` 做过滤。
6. 输出正文预训练数据和元数据报告。

### 推荐优先数据子集

第一阶段只做：

```text
dynasty in ["唐", "宋"]
style == "七言绝句"
```

第二阶段再扩展：

```text
五言绝句
七言律诗
五言律诗
古风
```

第三阶段才考虑：

```text
宋词、元曲、诗经、楚辞、赋
```

原因是这些体裁差异很大，混在一起会让小模型输出风格漂移。

## 推荐后的教程目录

建议把公开教程改成下面结构：

```text
01_MINIMAL_LANGUAGE_MODEL.md
02_DATASET_AUDIT_AND_FILTERING.md
03_TRAIN_A_QIJUE_MODEL.md
04_CONSTRAINED_DECODING.md
05_INSTRUCTION_TUNING.md
06_EVALUATION_AND_LIMITATIONS.md
```

每篇教程都应该包含：

- 目标。
- 背景概念。
- 数据输入。
- 核心代码。
- 运行命令。
- 预期输出。
- 常见失败现象。
- 下一步改进。

## 下一步实现顺序

建议按以下顺序改代码：

1. 新增 `src/scripts/download_open_chinese_poetry.py`。
2. 新增 `src/scripts/inspect_poetry_collection.py`，只做统计，不训练。
3. 新增 `src/scripts/build_poetry_collection_dataset.py`，支持 `--style`、`--dynasty`、`--collection`。
4. 增加 `data.processed_dir` 多目录支持或 Makefile 目标：`make data-qijue`。
5. 新增 `src/sample_regulated.py`，先实现七绝硬格式采样。
6. 保留 3 个正式训练配置：`pretrain_mps_medium.yaml`、`pretrain_mps_large.yaml`、`pretrain_colab_large.yaml`。
7. 把 README 的正式训练路线收敛为 `make train`、`make train-mps-large`、`make train-colab-large`。

这样项目会从“能训练一个古诗字符模型”升级为“能解释训练链路，并且有一条更合理的古诗生成路线”。
