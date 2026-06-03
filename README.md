# Tiny PoetryGPT

[中文说明](README.zh-CN.md)

一个 870 万参数的 nanoGPT 风格 Transformer，在 MacBook 上花 76 分钟，从 8 万首唐诗里学会了写七言绝句。

这不是一个严肃的诗歌生成器。它是语言模型训练这件事的**最小可观测版本**——从数据准备到 SFT 跨域注入，每一步都短到可以在一台笔记本上跑完、看清楚、反复改。

如果你读完代码顺便跑了实验，你就能回答这些问题：模型到底是怎么从乱码里学会写诗的？loss 下降不是在变聪明,那是在变什么？为什么喂纯七绝比大杂烩稳定? SFT 不是加数据,那它本质上是在干什么？以及——怎么让一个只见过唐诗的模型,开始写 GPU 和矩阵,这条路到底有多窄。

## 配套系列文章

这个仓库是五篇技术博客的"代码+实验数据"配套。每篇文章的核心数据（loss 曲线、采样对比、过拟合图表、SFT 轮次记录）都来自本仓库的实际训练 run:

1. **从乱码到诗意** — 角色级分词 → 预训练 10,000 步 → step 0 乱码到 step 9750 完整七绝
2. **训练日志里的黑话** — 梯度累积、三行日志、过拟合信号、checkpoint 存档策略
3. **数据决定模型的性格** — 37 万首 → 8.3 万首的过滤决策树，混合体裁的过拟合实验
4. **用 SFT 补齐唐诗的短板** — 逐样本诊断 → 过采样(拉票) + 锚点(提高每张票质量)的完整实验结果
5. **跨域注入:训练一个会写科技绝句的小模型** — 六轮实验:从三次完全失败的尝试到 8/8 命中科技词

> 五篇文章均已在微信公众号 / 知乎发布。

## 项目亮点

**把训练这件事做成了可检查的产物管线**——你可以一个阶段一个阶段地验证,不必"相信"任何一步:

| 阶段 | 入口 | 产物 | 怎么判断做对了 |
|---|---|---|---|
| 下载数据 | `make download-open-chinese` | `data/raw/open_chinese/` | 分卷文件数 = 预期值;审计脚本可运行 |
| 构建数据集 | `make data-qijue` | `data/processed/char_qijue/` | 词表 = 7,908 字符;训练 token ≈ 707 万 |
| 预训练 | `make train` | `outputs/runs/<run>/` | val loss 从 9.0 降到 1.98;采样从乱码到完整七绝 |
| 评估 | `make evaluate` | 评估报告 | 格式正确率/终止符率/重复率/近邻相似度 |
| MacBook vs Colab | `make compare-runs` | 对比报告 | 参数量/tok/s/耗时/val loss 并排对比 |
| SFT 微调 | `make train-sft` | `outputs/runs/<sft-run>/` | response loss 下降;采样中弱主题/科技词覆盖率提升 |

## 快速开始 (60 秒)

```bash
git clone git@github.com:tensor-orbit/TinyPoetryGPT.git
cd TinyPoetryGPT
make init
source .venv/bin/activate

# CPU 冒烟测试 (先确认链路能跑通,不等模型出效果)
make train-smoke
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt \
  --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风
```

## 训练一个七绝模型 (正式路线)

```bash
# 下载 open-chinese/poetry-collection 数据 (MIT licensed)
# OPEN_CHINESE_END=20 先试前 20 卷; END=370 下载完整数据集
make download-open-chinese OPEN_CHINESE_END=20 OPEN_CHINESE_WORKERS=8

# 审计数据分布 (体裁、朝代、分卷)
make inspect-open-chinese

# 过滤: 37 万首 → 8.3 万首纯七绝 (仅唐/宋,四行七字)
make data-qijue

# 训练 (MPS medium, ~5M 参数, 约 30 分钟)
make train

# 结构约束采样
make sample-qijue
```

## 训练档位

| 档位 | 命令 | 参数量 | 典型耗时 | 适用场景 |
|---|---|---|---|---|
| CPU smoke | `make train-smoke` | ~0.4M | < 2 min | 验证链路,不等效果 |
| MPS medium | `make train` | ~5M | ~30 min | 快速实验迭代 |
| MPS large | `make train-mps-large` | ~8.7M | ~76 min | 本地质量训练 |
| Colab large | `make train-colab-large` | ~29M | ~2-3 hours (T4) | 大模型,快验证 |

## 它到底学了什么——看一眼真实的采样

训练中间每 250 步用同一个 prompt (`题目：春雨`) 采样一次。下面是 MPS large (8.7M 参数, 82,814 首纯七绝) 的实际输出:

| Step | 输出 | 阶段 |
|---|---|---|
| 0 | `皦闚侂绘滂坦旧脰滂滂…` | 随机字符 |
| 500 | `小里不笑高,三年无人归看。` | 出现汉字 |
| 2000 | `三城柳树不知家,百丈烟泉万里门。` | 七字成句 |
| 5000 | `雨起春衣又复新,故人摇落满江城。不知自是闲田路,风雨来时却似归。` | 完整七绝 |
| 9750 | `风雨吹垂日日寒,日来无语自凄凄。不知桃李无人管,满路黄莺未见归。` | best val loss |

> 所有采样文件在 `outputs/runs/qijue_char_plus/samples/` 下,每一步都有记录。

## Response-Only SFT

预训练只教模型猜下一个字——Prompt 不是遥控器。SFT 使用 response-only loss: prompt 只作为上下文,梯度信号 100% 来自正文部分。

```text
input:  <|poem|> ... 题目：春雨 正文：春风...
target: -1 -1 -1 ...          春 风 ...
```

```bash
# 最小 SFT 验证
make train-sft-smoke

# 七绝 SFT 完整路线
make data-sft-qijue
make train-sft
```

仓库保留了博客文章对应的六轮 SFT 配置,可逐轮复现:

| 轮次 | 配置 | 策略 | 关键动作 |
|---|---|---|---|
| 1 | `sft_round1_oversample.yaml` | 弱主题过采样 | 唱和/赠送/怀古/寺庙 ×3 |
| 2 | `sft_round2_continue.yaml` | 继续 SFT | 降 LR,同数据继续 |
| 3 | `sft_round3_targeted.yaml` | 锚点强化 | 经典赤壁/乌衣巷诗 ×5-10 |
| 6 | `sft_round6_tech_final.yaml` | 跨域注入 | 90 首科技诗,47% 占比 |

## 仓库结构

```
configs/      YAML 实验配置 (pretrain + SFT 各轮)
data/         内置样例 + (gitignored) raw & processed
doc/          设计说明、数据规范、SFT 管线指南、踩坑日志
notebooks/    Colab 训练 notebook
src/model/    GPT 配置和 decoder-only Transformer
src/scripts/  数据构建、评估、绘图、对比脚本
src/training/ 训练辅助 (dataset, checkpoint, device)
tests/        单元测试
outputs/      (gitignored) 训练产物
```

## 开发检查

```bash
PYTHONPYCACHEPREFIX=tmp/pycache .venv/bin/python -m compileall src tests
.venv/bin/ruff check .
.venv/bin/pytest
```

## 数据与许可证

- `data/examples/` — 仓库内置小样例
- [`open-chinese/poetry-collection`](https://github.com/open-chinese/poetry-collection) — MIT licensed
- 科技主题诗 — 作者编写,SFT 专用

本项目 MIT License — 详见 [LICENSE](LICENSE)。

## 边界

- 字符级 tokenizer,无 BPE
- 单设备训练,无分布式
- 教学定位,非生产级诗歌生成器
- 小模型可能重复、跑题、破坏格式、或记忆训练样本
- Prompt 对这个小模型不是可靠的主题控制手段
- checkpoint、`.bin` 文件、训练 run 输出不提交到仓库

## 关于命名

"Tiny"指规模的刻意控制——8.7M 参数。这个规模对"把一个函数从完全不会变成会写古诗"这件事来说刚好够用。它是在"能跑动"和"能学会"的交点上,不是为了"写得最好"。

如果你觉得这个项目对你有帮助,给个 star ⭐ 就是最大的鼓励。

有问题欢迎提 [Issue](https://github.com/tensor-orbit/TinyPoetryGPT/issues)。
