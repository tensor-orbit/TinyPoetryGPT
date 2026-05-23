# 测试与验收标准

## 1. 测试目标

Tiny PoetryGPT 是训练 demo，不是生产系统，但必须保证：

- 项目骨架完整
- 数据构建可靠
- 模型 forward 正确
- 训练 loop 可运行
- checkpoint 可恢复
- sampling 可用
- 生成质量评估可输出可读报告
- CPU smoke test 稳定通过

## 1.5 测试公共设施

文件：

```text
tests/conftest.py
```

提供 fixtures：

- `project_root`：项目根目录 Path 对象
- `tmp_data_dir`：临时数据目录（`tmp_path` 基础上创建）
- `sample_config_dict`：最小配置字典（来自 smoke_test.yaml 结构）
- `sample_jsonl_path`：指向 `data/examples/tech_poems_sample.jsonl`

要求：

- 所有 fixture 不依赖 GPU
- 路径 fixture 使用 `pathlib.Path`
- 配置 fixture 返回 `dict`，不依赖具体配置加载实现

## 1.6 基础结构验证

基础结构检查分散在当前单元测试中，不再单独保留 skeleton 测试文件：

- `tests/test_config.py`：配置加载、默认值合并、训练术语归一化
- `tests/test_dataset_builder.py`：样例数据读取、数据输出文件、meta 字段
- `tests/test_sampling.py`：checkpoint 结构和采样入口
- `tests/test_generation_evaluation.py`：生成质量启发式指标
- `tests/test_model_forward.py`：模型 forward、loss、反向传播

## 2. 单元测试

### 2.1 数据测试

文件：

```text
tests/test_dataset_builder.py
```

测试项：

- TXT 读取
- JSONL 读取
- 空样本过滤
- 重复样本过滤
- 统一训练格式
- vocab 构建
- encode/decode roundtrip
- train/val 划分

### 2.2 模型测试

文件：

```text
tests/test_model_forward.py
```

测试项：

- GPTConfig 初始化
- forward shape
- loss 非空
- causal mask 不越界
- 小 batch 可反向传播

### 2.3 采样测试

文件：

```text
tests/test_sampling.py
```

测试项：

- generate 长度正确
- top_k 可用
- temperature 可用
- 不传 y 时只返回 logits

### 2.4 配置测试

文件：

```text
tests/test_config.py
```

测试项：

- YAML 加载
- 默认值合并
- 非法配置报错
- device auto 不报错

### 2.5 生成评估测试

文件：

```text
tests/test_generation_evaluation.py
```

测试项：

- 从完整采样文本中截取生成正文
- 计算重复 n-gram 比例
- 计算关键词命中率
- 检查近邻参考相似度
- 汇总多条生成结果的风险标记

## 3. 集成测试

### 3.1 CPU smoke test

要求：

```bash
python src/scripts/build_char_dataset.py --raw-dir data/examples --out-dir tmp/poetry_processed
python src/train_pretrain.py --config configs/smoke_test.yaml
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风
```

成功标准：

- 训练不报错
- 产生 checkpoint
- 产生 metrics.jsonl
- sample.py 输出文本

### 3.2 Resume 测试

```bash
python src/train_pretrain.py --config configs/smoke_test.yaml --resume outputs/runs/smoke/ckpt_final.pt
```

成功标准：

- 能加载模型
- 能继续训练
- step 正确递增

## 4. 质量门槛

### 4.1 代码质量

- 公共函数有 docstring
- 关键 tensor shape 有注释
- CLI 参数有 help
- 异常信息可读
- 不使用隐藏全局状态
- 不写死绝对路径

### 4.2 训练质量

MVP 可接受：

- train loss 明显下降
- val loss 不出现持续爆炸
- final sample 至少能生成中文句子或诗歌结构
- 终端训练输出包含进度条、轻量 `[train]` 趋势日志和低频 `[eval]` 验证日志

训练日志分两层：

- `train.log_interval_optimizer_steps`：控制轻量 train step 日志，只使用当前 mini-batch loss，适合每 50 或 100 step 打印。
- `train.eval_interval_optimizer_steps`：控制完整 train/val loss 评估，计算更重，不适合过于频繁。

MVP 不强求：

- 押韵准确
- 格律严格
- 语义总是合理

### 4.3 生成质量

必须能输出和记录：

- step 0 / early / middle / final 样例
- loss 曲线
- generation_eval.json / generation_eval.md
- MacBook 和 Colab 的运行差异
- 至少一个失败案例
- 至少一个较好案例

`evaluate_generation.py` 的指标是启发式体检，不代表文学评分。重点观察：

- `format_valid_rate`：是否能生成足够中文正文
- `end_token_rate`：是否能学会结束标记
- `avg_ngram_repeat_ratio`：是否出现明显重复打转
- `avg_keyword_hit_rate`：是否对关键词有响应
- `max_nearest_reference_similarity`：是否疑似贴近训练样本

## 5. 验收命令

完整验收：

```bash
python -m compileall src tests
pytest
python src/scripts/build_char_dataset.py --raw-dir data/examples --out-dir tmp/poetry_processed
python src/train_pretrain.py --config configs/smoke_test.yaml
python src/sample.py --ckpt outputs/runs/smoke/ckpt_final.pt --theme 自然 --style 七言绝句 --mood 闲适 --keywords 山,月,风
python src/scripts/plot_loss.py --metrics outputs/runs/smoke/metrics.jsonl
python src/scripts/evaluate_generation.py --ckpt outputs/runs/smoke/ckpt_final.pt --raw-dir data/examples
```

## 6. Git 忽略规则

`.gitignore` 应包含：

```text
.venv/
__pycache__/
*.pyc
data/processed/
outputs/
*.pt
*.pth
*.bin
.DS_Store
```

## 7. 大文件策略

不要提交：

- checkpoint
- train.bin
- val.bin
- 大型原始数据
- Colab 运行缓存

可以提交：

- 小型 example 数据
- 配置文件
- 文档
- 测试数据
