# CIFAR-10 CNN

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/status-WIP-orange)

一个基于 PyTorch 的 CIFAR-10 单卡训练项目。

项目从数据加载和小型卷积神经网络开始，逐步建立完整的训练、验证与测试流程，
并测量 batch size、DataLoader workers 和自动混合精度（AMP）对训练吞吐、
显存占用及模型效果的影响。

## 项目目标

- 从零实现一个可读、可复现的 CIFAR-10 CNN baseline。
- 建立数据加载、模型训练、验证、测试和 checkpoint 的完整流程。
- 记录准确率、epoch 时间、训练吞吐和显存占用。
- 通过控制变量实验分析单卡训练中的数据与计算瓶颈。

## 当前状态

项目仍在开发中，目前包含：

- GPU / CUDA 环境自检。
- CIFAR-10 与 FakeData 的 DataLoader smoke test。
- batch shape、标签 shape 和像素范围检查。

CNN、训练循环、评估流程和性能实验仍在实现中。

## 环境要求

- Python 3.10+
- PyTorch 2.x
- torchvision
- NVIDIA GPU 与兼容的 CUDA 构建

参考验证环境：

```text
OS          Windows
GPU         NVIDIA GeForce RTX 5080 Laptop GPU
VRAM        16 GB
PyTorch     2.10.0+cu128
CUDA build  12.8
```

RTX 50 系列使用 `sm_120` 计算架构，需要支持该架构的 PyTorch CUDA 构建。
如果出现 `no kernel image is available for execution` 或
`sm_120 not supported`，请检查 PyTorch wheel 的 CUDA 版本。

## 快速开始

克隆仓库：

```bash
git clone https://github.com/just1cez/cifar10-cnn.git
cd cifar10-cnn
```

安装 PyTorch 和 torchvision。下面是参考环境使用的 CUDA 12.8 wheel：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

其他系统或 GPU 请从 PyTorch 官方安装页面选择匹配的构建。

### 1. 验证 GPU 环境

```bash
python sanity_check.py
```

正常输出应包含：

```text
CUDA available  : True
Device          : NVIDIA ...
[OK] 100 training steps completed
```

这个脚本会使用随机数据执行 100 次前向传播、反向传播和参数更新，
用于确认 PyTorch 能够在当前 GPU 上完成训练计算。

### 2. 检查数据管道

```bash
python src/data.py
```

脚本会构造一个 DataLoader 并读取首个 batch。典型输出：

```text
Dataset size: 50000
Images shape: torch.Size([64, 3, 32, 32])
Labels shape: torch.Size([64])
Pixel range: 0.000 - 1.000
```

首次使用真实 CIFAR-10 时需要下载并解压数据集。

## 项目结构

```text
cifar10-cnn/
├── sanity_check.py       # GPU 与 CUDA 自检
├── src/
│   ├── data.py           # Dataset、transform 与 DataLoader
│   ├── model.py          # CNN 模型（planned）
│   ├── train.py          # 训练、验证与测试入口（planned）
│   └── config.py         # 超参数与随机种子（planned）
├── experiments/          # 性能实验记录（planned）
└── README.md
```

## 实验计划

完成 baseline 后，将在保持其他条件不变的情况下比较：

| 变量 | 对比项 | 观察指标 |
|---|---|---|
| Batch size | 64 / 128 / 256 / 512 | images/s、显存、准确率 |
| DataLoader workers | 0 / 2 / 4 / 8 | 数据等待、epoch 时间 |
| AMP | FP32 / mixed precision | 吞吐、显存、准确率 |

实验结果计划记录：

- 测试准确率
- 单 epoch 训练时间
- 训练吞吐（images/s）
- 峰值显存占用
- PyTorch、CUDA 和 GPU 信息

## Roadmap

- [x] GPU 环境自检
- [x] Dataset 与 DataLoader smoke test
- [ ] 小型 CNN
- [ ] 训练循环
- [ ] 验证与测试流程
- [ ] checkpoint 与可复现 baseline
- [ ] batch size / workers / AMP 对比
- [ ] 实验结果与结论

## 数据集

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 包含 60,000 张
32 x 32 RGB 图片，共 10 个类别：

- 50,000 张训练图片
- 10,000 张测试图片

训练 batch 的 Tensor 形状为：

```text
[batch_size, 3, 32, 32]
```

其中 `3` 表示 RGB 通道，两个 `32` 分别表示图片高度和宽度。
