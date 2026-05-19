# 项目说明：Tiny PoetryGPT

## 1. 项目名称

Tiny PoetryGPT：一个用于训练中文诗歌字符级语言模型的小型代码库。

## 2. 项目定位

Tiny PoetryGPT 把语言模型训练流程压缩到一个可读、可运行的本地工程中。
代码覆盖从样例语料到数据构建、模型定义、训练、checkpoint、采样和 Web UI
的完整链路。

项目重点是代码结构清晰、命令可复现、训练流程可检查，而不是追求生成质量或
生产级性能。

## 3. 当前功能

- 读取 `.txt` 和 `.jsonl` 诗歌数据
- 清洗文本、过滤异常样本、去重
- 构建字符级 vocabulary
- 写出 `train.bin`、`val.bin`、`meta.json`、`dataset_report.json`
- 定义 nanoGPT 风格 decoder-only Transformer
- 执行单机训练和验证 loss 估计
- 保存 step checkpoint 和 final checkpoint
- 支持从 checkpoint 恢复训练
- 支持命令行采样生成
- 支持 checkpoint 生成结果对比
- 支持 loss 曲线绘制
- 支持 Gradio Web UI
- 提供 CPU smoke test、MacBook 本地配置和 Colab 配置

## 4. 非目标

当前代码不包含：

- 与大模型 API 竞争的生成质量
- 商业级诗歌生成能力
- RLHF / DPO
- 分布式训练
- 多卡并行
- BPE tokenizer
- 复杂服务化部署
- 生产级权限系统

## 5. 使用场景

### 5.1 本地训练链路验证

开发者可以使用样例数据在 CPU 上快速跑通数据构建、训练、checkpoint 和采样。

### 5.2 小模型训练实验

开发者可以下载古典诗词数据，使用 MacBook 或 Colab 训练更长步数的小模型，
并比较不同 checkpoint 的生成结果。

### 5.3 代码阅读和修改

项目模块边界较小，适合阅读数据处理、Transformer forward、训练循环和采样
逻辑之间的关系。

## 6. 验收标准

当前代码库满足以下基础验收条件：

- `pytest` 可以通过
- `ruff check .` 可以通过
- `python -m compileall .` 可以通过
- CPU smoke test 可以完成训练并保存 checkpoint
- `sample.py` 可以加载 checkpoint 并输出文本
- `scripts/plot_loss.py` 可以根据 `metrics.jsonl` 绘制 loss 曲线

## 7. 生成质量边界

Tiny PoetryGPT 是小型字符级模型。训练较少时可能输出随机字符、重复片段、
格式错误或主题漂移。训练步数和数据质量提升后，模型可以逐步学到诗歌换行、
中文标点、结束标记和部分主题词。
