# TinyPoetryGPT 云端 GPU 训练指南

本指南详细说明如何使用 Google Colab 的云端 GPU 算力资源训练 TinyPoetryGPT。

## 1. 为什么选择云端 GPU 训练
1. **硬件加速**：Colab 免费提供的 NVIDIA T4 GPU（约 15GB 显存）与 L4/A100，相比于本地 CPU 和低配 MPS，能提供 5~20 倍的 FP32/FP16 训练加速。
2. **支持更大参数量**：当模型规模提升至大参数量配置时（如 `configs/pretrain_char_qijue_large.yaml`，当前七绝词表下约 29M 参数），云端显卡能更轻松地承载大批次（Batch Size）的密集张量计算。
3. **环境隔离**：无需担心本地 PyTorch、MPS 驱动或依赖包冲突。

## 2. 核心训练路线

### 路线 A：相同规模对标实验 (MacBook MPS vs Colab CUDA)
为了展示异构设备在相同种子、相同步数下的训练效率，项目预设了两个完全对称的配置文件：
*   **MacBook 端**：`configs/pretrain_char_qijue_mps.yaml`
*   **Colab 端**：`configs/pretrain_char_qijue_cuda.yaml`

运行后可使用以下指令生成对比分析：
```bash
make compare-runs
```
该命令会自动比对二者的 Loss 收敛曲线和单位步数耗时（Tokens/sec），并输出为 Markdown 报告。

### 路线 B：大模型大规模预训练
在 Colab GPU 显存富余的情况下，推荐直接运行大模型配置：
```bash
make train-qijue-large
```

---

## 3. 在 Colab 上的具体操作步骤

### 第一步：准备笔记本 (Jupyter Notebook)
在仓库根目录下，我们提供了一键运行的 `notebooks/TinyPoetryGPT_Colab_Training.ipynb`。
1. 打开 [Google Colab](https://colab.research.google.com/)。
2. 选择 **Upload** 选项卡，上传项目目录 `notebooks/TinyPoetryGPT_Colab_Training.ipynb`。

### 第二步：配置云端运行时环境
1. 点击右上角 **连接 (Connect)** -> **更改运行时类型 (Change runtime type)**。
2. 选择 **T4 GPU** 或其他可用 GPU。
3. 运行首个单元格，检测 CUDA 状态（输入 `nvidia-smi`），确保 `torch.cuda.is_available()` 返回 `True`。

### 第三步：挂载 Google Drive (持久化 Checkpoint)
为了防止 Colab 实例关闭后训练权重丢失，Notebook 中提供了 Google Drive 挂载和训练结束后的备份指令：
```python
from google.colab import drive
drive.mount('/content/drive')
```
默认训练会把 checkpoint 写入 Colab 本地 `outputs/runs/...`；训练结束后再运行备份单元格复制到 Google Drive。

### 第四步：拉取代码与安装依赖
在 Colab 单元格中依次运行：
```bash
REPO_URL="https://github.com/YOUR_GITHUB_USER/TinyPoetryGPT.git"
!git clone $REPO_URL
%cd TinyPoetryGPT
!pip install -r requirements.txt
```

### 第五步：下载语料与预处理
```bash
# 下载 open-chinese 原始分卷数据 (包含唐宋绝句)
!make download-open-chinese
# 审计并构建七言绝句专用字符数据集
!make data-qijue
```

### 第六步：启动训练
使用后台无缓冲模式运行以防 Colab 输出截断：
```bash
!python -u src/train_pretrain.py --config configs/pretrain_char_qijue_large.yaml
```

---

## 4. 常见问题与优化策略
*   **训练被断开**：Colab 免费版有连续运行限制，页面长时间无操作也可能断开。训练会定期保存 checkpoint 到 Colab 本地运行目录；如果需要跨会话保存，请在训练结束后复制 `outputs/runs/...` 到 Google Drive，或手动把工作目录放到 Drive 下运行。断开后可用 `--resume` 指定 checkpoint 继续训练。
*   **编译模式**：Colab 的 Linux 环境完全支持 `torch.compile(model)`（在配置的 `runtime.compile` 设为 `true`）。对于 `n_embd=512` 以上的配置，开启 compile 后可以在 T4/L4 上额外获得 15%~30% 的速度增益。
