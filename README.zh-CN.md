# Tiny PoetryGPT

[English](README.md)

Tiny PoetryGPT 是一个小型、可读、可复现的中文诗歌语言模型训练项目。它用 nanoGPT 风格的 decoder-only Transformer，把整条训练链路压缩到 MacBook / Colab / CPU 都能跑的规模。

完整文档、安装和使用说明请阅读 [README.md](README.md)。

## 配套系列文章

这个仓库是五篇技术博客的配套代码。文章用 Tiny PoetryGPT 的实验结果，逐层拆开：

1. 预训练——一个随机函数怎样从乱码里学会写七绝
2. 训练监控——batch/step/epoch/loss/checkpoint 各自在做什么
3. 数据筛选——为什么数据决定了模型的性格
4. SFT 同域纠偏——用梯度信号投票权修复偏科
5. 跨域注入——怎么让唐诗模型写出 GPU 和矩阵

## 许可证

MIT — 详见 [LICENSE](LICENSE)
