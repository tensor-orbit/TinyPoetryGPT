# Tiny PoetryGPT 文档索引

本文档目录采用扁平结构，所有项目说明、设计记录和验收说明都直接放在 `doc/` 下。

## 文档列表

- `01_PRODUCT_REQUIREMENTS.md`：项目定位、功能边界和验收标准。
- `02_SYSTEM_ARCHITECTURE.md`：当前代码结构、模块职责和运行链路。
- `03_DATASET_SPEC.md`：样例数据、open-chinese 数据和字符级数据集格式。
- `04_MODEL_AND_TRAINING_DESIGN.md`：GPT 模型、训练循环、checkpoint 和采样设计。
- `05_TUTORIAL_AND_TRAINING_REDESIGN.md`：教程主线、七绝训练路线和后续科技诗微调方向。
- `06_TEST_AND_ACCEPTANCE.md`：测试命令、smoke test 和基础验收路径。
- `07_COLAB_TRAINING_GUIDE.md`：在 Google Colab 上训练大规格模型的完整指南。
- `08_SFT_DEBUG_LOG.md`：六轮 SFT 实验中的全部踩坑记录。
- `09_SFT_PIPELINE.md`：从预训练到科技诗微调的完整 SFT 管线操作指南。

## 当前主线

```text
下载 open-chinese 数据
  -> 构建唐/宋七言绝句数据集
  -> 训练字符级 GPT
  -> 结构约束采样
  -> 生成质量评估
  -> MacBook MPS / Colab CUDA 对比
  -> SFT 微调（同域增强 + 跨域注入）
```

## 配套博客

本项目配套五篇系列文章，源码在独立仓库：

1. 从乱码到诗意：我用 nanoGPT 预训练了一个七绝小模型
2. 训练日志里的黑话：Batch、Step、Epoch 到底在忙什么
3. 数据决定模型的性格：为什么七言绝句比大杂烩更听话
4. 让模型不再偏科：SFT 微调如何用梯度投票权补齐唐诗的短板
5. 训练一个会写科技绝句的小模型：跨域注入的六轮实战

## 代码入口

Python 源码统一放在 `src/` 下：

- `src/train_pretrain.py`：预训练入口
- `src/train_sft.py`：SFT 微调入口
- `src/sample.py`：自由采样入口
- `src/sample_regulated.py`：近体诗结构约束采样入口
- `src/model/`：模型代码
- `src/training/`：训练辅助模块
- `src/scripts/`：数据、评估、绘图和报告脚本
