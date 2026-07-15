# CIFAR-10 CNN:训练与性能观察

在 RTX 5080 Laptop 上训练一个小型 CNN 完成 CIFAR-10 图像分类，
并观察 batch size / DataLoader workers / 混合精度对训练速度的影响。

这是 2026 暑假的第一个 ML∩Infra 项目闭环。目标不是刷高准确率，
而是走通「数据加载 → 模型定义 → 训练 → 验证 → 可复现结果」的完整流程。

## 硬件环境

- GPU：RTX 5080 Laptop (16GB VRAM，Blackwell / sm_120)
- CPU：AMD 9955HX，32GB RAM
- 系统：Windows（CUDA 训练在此机器上跑，MacBook 无法用 CUDA）

## 安装

> ⚠️ **RTX 5080 是 Blackwell 架构（sm_120），必须装较新版本的 PyTorch。**
> 旧版本（用 CUDA 12.1/12.4 构建的）会报 `no kernel image is available` 或
> `sm_120 not supported`。到 [pytorch.org/get-started](https://pytorch.org/get-started/locally/)
> 选 **Windows + CUDA 12.8 或更新**，复制官网给的命令安装。

示例（以官网最新为准，确认 wheel 支持 sm_120）：

```bash
# 用 pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 或用 uv（推荐，第 3 周学）
uv init
uv add torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## 运行

```bash
# 第 1 周：验证 GPU 环境（当前唯一目标）
python sanity_check.py

# 第 2 周起：正式训练入口（src/ 建好后可用）
python src/train.py
```

## 项目结构

```
cifar10-cnn/
├── README.md          # 本文件，每周往里填结果
├── .gitignore
├── sanity_check.py    # 第1周：验证 5080 能训练（一次性诊断脚本）
│
├── src/               # 第2周起逐步建
│   ├── data.py        #   CIFAR-10 下载 + DataLoader
│   ├── model.py       #   小型 CNN 定义
│   ├── train.py       #   训练循环（README 里能一行跑起来的入口）
│   └── config.py      #   第3周：超参、随机种子
│
├── experiments/
│   └── results.md     # 第5周：baseline vs 优化对比表
└── RETROSPECTIVE.md   # 第6周：项目复盘
```

> 结构跟着闭环长，别一开始就建空文件。本周只有 README + .gitignore + sanity_check.py。

## 结果

（第 3 周起填：baseline 准确率、训练时间、GPU 显存占用）

## 已知限制

（诚实记录：训了几个 epoch、有没有做数据增强、结论的适用范围）

## 关于 CIFAR-10

- 60000 张 32×32 彩色图，10 类（飞机/汽车/鸟/猫/鹿/狗/青蛙/马/船/卡车）
- 50000 训练 + 10000 测试，`torchvision.datasets.CIFAR10` 自动下载（约 170MB）
- 喂给模型时一个 batch 形状为 `[batch_size, 3, 32, 32]`（3 = RGB 通道）
