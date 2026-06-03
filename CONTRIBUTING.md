# Contributing to Tiny PoetryGPT

欢迎贡献！这是一个教学项目，代码优先考虑清晰和可复现。

## 环境准备

```bash
make init
source .venv/bin/activate
```

## 运行测试

```bash
.venv/bin/python -m compileall src tests
.venv/bin/ruff check .
.venv/bin/pytest

# 全链路 smoke test
PYTHONPYCACHEPREFIX=tmp/pycache make train-smoke
```

## 代码风格

- Python 3.10+，PyTorch
- 公共函数需要 docstring
- 模型代码中的关键 tensor 需要 shape 注释
- 配置优先使用 dataclass，实验配置使用 YAML
- 避免炫技式抽象，避免隐藏全局状态，避免硬编码绝对路径
- 解释训练概念时，注释尽量使用中文

## 提交指南

- 提交信息用中文，描述清楚改了什么和为什么
- 修改前先开 Issue 讨论（bug fix 除外）
- PR 使用 repo 内的模板（`.github/PULL_REQUEST_TEMPLATE.md`）
- 不要把大文件（`.bin`、`.pt`、`data/raw/`、`data/processed/`、`outputs/`）加入版本控制
- 新增配置文件需要同时更新 `README.md` 的配置表格

## 社区准则

本项目遵循 [Contributor Covenant 行为准则](./CODE_OF_CONDUCT.md)。安全漏洞请按 [SECURITY.md](./SECURITY.md) 私下报告。

## 数据

本项目只使用授权清晰的数据：
- `data/examples/`：仓库内的小型样例
- [open-chinese/poetry-collection](https://github.com/open-chinese/poetry-collection)：古诗数据源
- 科技诗数据：作者自行创作

## 暂不实现

除非明确沟通，以下方向暂不纳入：
- 分布式训练、RLHF/DPO、多节点执行
- 生产 API 服务、Web UI/Gradio
- BPE tokenizer、Hugging Face Trainer 重写

## License

MIT — 详见 [LICENSE](./LICENSE)
